# Working on the ALCOR machines

Full lab rules: <https://alcor.dpdns.org/guides/>. What matters for this repository:

- **Machines** (VPN DIAG or Sapienza network, SSH only), each with its own folder `$BASE`:
  - Tower GTX `alcor-gtx`, 192.168.110.41: GPU 0 is a GTX 1080 (8 GB), GPUs 1 and 2 are GTX 1080 Ti (11 GB;
    GPU 1 reports `ERR!`, avoid it). 24 threads, 15 GB of RAM. Pascal: fp32. `BASE=/mnt/hdd2/<user>`, data on the SSD.
  - Tower Titan (since 2/12): 4x TITAN V (12 GB, Volta: fp16 autocast), 125 GB of RAM, hard disks only (`/mnt/hhd1`
    to `/mnt/hhd4`). `BASE=/mnt/hhd3/<user>`, the default of `run.sh` (since 3/12).
- **Files:** everything large under `$BASE`, never in the home (it gets deleted). On the GTX prefix the commands
  below with `BASE=/mnt/hdd2/$USER` (e.g. `BASE=/mnt/hdd2/$USER scripts/alcor/run.sh ...`).
- **Software:** nothing installed on the host; everything runs in our Podman image.
- **GPUs:** book them on the portal before using them (thesis students: 6 credits = 6 GPU-days).
  Unbooked jobs are killed. Release the GPUs you no longer use.
- **No debugging on the GPUs:** run `pytest` and `main.py check` on CPU (here or locally) first.
- **Restarts:** every 3 months from January. Every training run saves checkpoints and resumes.

## Folder layout on a lab machine
```
$BASE/                         /mnt/hdd2/<user> on the GTX, /mnt/hhd3/<user> on the Titan
├── Computer_Vision_Project/   this repository       -> /work/project in the container
├── data/                      datasets              -> /work/data  (GTX: symlink to /mnt/ssd2/<user>/data)
├── data_hdd/                  GTX only: full original data (HDD): archives, all raw files; backup
├── runs/                      checkpoints and logs  -> /work/runs
└── cache/                     pip, torch hub, matplotlib -> /work/cache
```

**Tower GTX: data on the SSD (1/12, `/mnt/ssd2`, freed for us by Claudio).** The full data folder is 1.5 TB, so only what the
runs read was copied, with the same relative paths: every file named in `splits/*.txt` (62,045 files, 48 GB),
the KITTI `calib_*.txt`, and the folders `splits/`, `nyu/labeled/`, `nyu/rect/`, `kitti/depth/`, `pseudo_depth/`
(42 GB); 88 GB in total, checked (no listed file missing). `data` is a symlink to it, so `run.sh` and the lists are
unchanged. Not on the SSD: `nyu/downloads/` (archives) and the raw NYU / KITTI files no list uses (other cameras,
LiDAR, raw depth). **A new list that names files outside the copy** (e.g. after re-running `nyu.py triplets`
or a different stride) needs them copied first:
```bash
cd /mnt/hdd2/$USER/data_hdd
tr ' \t' '\n\n' < splits/<new list>.txt | grep -E '^(nyu|kitti)/' | sort -u > /tmp/new_files.txt
rsync -a --files-from=/tmp/new_files.txt ./ /mnt/ssd2/$USER/data/
```
Back to the HDD: `rm /mnt/hdd2/$USER/data && mv /mnt/hdd2/$USER/data_hdd /mnt/hdd2/$USER/data`.

## First time
```bash
cd /mnt/hhd3/$USER                             # Titan; on the GTX: cd /mnt/hdd2/$USER
git clone --recurse-submodules https://github.com/MashaUP/Computer_Vision_Project.git
cd Computer_Vision_Project
podman login docker.io -u <dockerhub-user>     # once
PUSH=1 scripts/alcor/build.sh                  # builds docker.io/masciarelli/masciarelli_schiavella:latest (cu118)
scripts/alcor/run.sh cpu check python3 main.py check     # CPU: no booking needed
podman logs -f check
```

## Running a job
```bash
scripts/alcor/run.sh <gpu> <job-name> python3 main.py <command> ...   # GPU must be booked for today
podman logs -f <job-name>        # or: tail -f $BASE/runs/<job-name>/stdout.log
```
`run.sh` refuses a GPU that already runs processes, passes exactly one GPU (`--device nvidia.com/gpu=N`,
seen as `cuda:0` inside), uses `--ipc host` and `--cpus=6`, and mounts the four folders above.
Jobs run detached, so closing the SSH session does not stop them (tmux is still handy for watching).

## LeJEPA pre-training (the six protocol runs)
One config per encoder and variant, `configs/runs/pretrain_<flexdepth|zipdepth|bore>_joint_<classic|dense>.yaml`;
use the run name as job name. Re-running the same command resumes from `runs/<name>/last.ckpt`.
```bash
scripts/alcor/run.sh <gpu> pretrain_zipdepth_joint_classic python3 main.py pretrain --config configs/runs/pretrain_zipdepth_joint_classic.yaml
```
A run directory created before 9/12 with the classic recipe (gradient clipping, per-epoch schedule) cannot be
resumed with the corrected recipe: move it away (`mv runs/<name> runs/old_<name>`) and start again.

## ZipDepth pseudo-depth (before its step-3 runs)
`loss: zipdepth` needs the Depth Anything V2 Large targets of the training frames, written once per dataset
to `data/pseudo_depth/dav2_vitl/` (fp32, resumable: re-run the same command after an interruption).
```bash
# time it first on 200 frames, then launch the full list (GPU booked for today)
scripts/alcor/run.sh 2 dav2_nyu_time python3 scripts/make_pseudo_depth.py --dataset nyu --list splits/nyu_raw_triplets_train.txt --limit 200
scripts/alcor/run.sh 2 dav2_nyu python3 scripts/make_pseudo_depth.py --dataset nyu --list splits/nyu_raw_triplets_train.txt
scripts/alcor/run.sh 2 dav2_kitti python3 scripts/make_pseudo_depth.py --dataset kitti --list splits/kitti_raw_triplets_train.txt
```
The weights (1.34 GB) are downloaded on first use to `cache/dav2/depth_anything_v2_vitl.pth`. If Hugging Face
is not reachable from the lab, download them elsewhere and copy them there with `scp`.
`--list splits/...` is relative to the data root: the lists live in `$BASE/data/splits/`.

Measured on the Tower GTX (28/11, GPU 2 = 1080 Ti, fp32; Hugging Face reachable):

| Dataset | Frames | frames/s | GPU memory | Disk | Time |
|---|---|---|---|---|---|
| NYU | 24,863 | 2.1 | 2.8 GB | 5.6 GB | 3.2 h (measured) |
| KITTI | 27,154 | 0.58 | 6.0 GB | 11 GB | 13.1 h (measured) |

KITTI is ~3.7× slower: the model resizes the shorter side to 518 px keeping the aspect ratio, so a
375 × 1242 frame becomes ~518 × 1715 (~3.5× the pixels of NYU). Both fit in one GPU-day.

## KITTI split lists (CPU, no booking)
```bash
scripts/alcor/run.sh cpu kitti_splits python3 -m data.download.download_kitti --make_splits
```
Writes the seven `kitti_*` lists to `$BASE/data/splits/` (it overwrites existing ones). Run on 28/11: 109 train /
14 val / 28 Eigen test drives, 27,154 train triplets, 652 test pairs.

## Reference weights and CPU evaluation (step 2)
Released weights stay outside the repository, in `cache/public_weights/` (see `weights/README.md`); download
large files elsewhere and copy them with `scp` when the lab cannot reach the source (Google Drive). Test-set
evaluation of a reference model fits on CPU (2-11 min per model and dataset), so it needs no booking:
the exact commands of step 2 are in `results/step2_public/README.md`.

## After a campaign
```bash
scripts/alcor/cleanup.sh          # stop/remove our containers, drop dangling layers
ALL=1 scripts/alcor/cleanup.sh    # also remove the image (pull it again from Docker Hub when needed)
```
Release the GPU booking on the portal if you finished early.
