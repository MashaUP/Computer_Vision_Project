# Lean Geometry

LeJEPA (SIGReg) self-supervised pre-training vs random init for lightweight depth encoders
(FlexDepth, ZipDepth, BoRe-Depth, METER), on NYU Depth V2 and KITTI. Overview in `README.md`,
experimental protocol in `docs/protocol.md`, checklist in `docs/experimental_plan.md` (tick items as they are done).

## Setup
- Local: `.venv` with Python 3.12; `pip install torch torchvision` from PyPI, then `pip install '.[test]'`.
- Third-party code lives in submodules: `git submodule update --init --recursive`.
- Lab machine (ALCOR, Podman): see `docs/alcor.md`.

## Commands
- `python -m pytest -q` (CPU only, ~3 min)
- `python main.py check [--device cuda|mps] [--models ...]`: smoke test of encoders + both LeJEPA recipes
- `python main.py pretrain|finetune|evaluate --config configs/runs/<file>.yaml --set key=value`
  (the six protocol pre-trainings: `configs/runs/pretrain_<flexdepth|zipdepth|bore>_joint_<classic|dense>.yaml`)
- `python main.py eval-public --model flexdepth|zipdepth|bore --dataset nyu|kitti --weights <path> --test-list splits/nyu_labeled_test.txt`
- FlexDepth on NYU (original trainer, needs CUDA + `pip install '.[flexdepth-train]'`):
  `python scripts/train_flexdepth_nyu.py --name flexdepth_n_nyu [-- <extra FlexDepth options>]`
- ZipDepth pseudo-depth for `loss: zipdepth` (Depth Anything V2 Large, GPU, resumable; `--limit 200` to time it; NYU ~2 frames/s on a 1080 Ti):
  `python scripts/make_pseudo_depth.py --dataset nyu|kitti --list splits/<dataset>_raw_triplets_train.txt`

## Hard rules
- `sota/` is pinned third-party code: NEVER modify it. Adapt in `models/baselines.py` or the callers of `sota/loader.py`.
- `models/meter.py` is METER from phase 1: do not change it without asking.
- Precision: fp32 on Pascal (Tower GTX) and in every test; fp16 autocast on Volta and newer (Tower Titan, RTX 5070;
  `utils/device.py`). Never bf16 (SIGReg diverges).
- LeJEPA recipes (9/12, agreed with Claudio): `classic` = official recipe (no gradient clipping, so the run config must
  say `grad_clip: 0`; warm-up + cosine stepped every batch; weight decay 5e-2 for BoRe via `by_model`), with the
  2 + 6 views kept on every encoder and the other differences declared in `docs/protocol.md` (*LeJEPA recipes*);
  `dense` = METER recipe, unchanged. Do not edit `configs/lejepa/classic.yaml` or `dense.yaml` without asking:
  every pre-training stores its resolved recipe and a resume with a changed one is refused.
- Step-3 loss (decided 28/11): the original loss where the model has one. `loss: photometric` for FlexDepth,
  `loss: bore` for BoRe-Depth (14/12: stage 1 of its paper, `L_view + L_geo + L_bnd` on DAv2 Large pseudo-depth; stage 2
  not reproducible, its MPViT segmentation encoder is unreleased), `loss: zipdepth` for ZipDepth (`ZipDepthLoss` on
  Depth Anything V2 Large pseudo-depth, as in its original distillation). `loss: silog` (ground truth) is only a
  reference. The trainer refuses `zipdepth` and `bore` on other models.
- LeJEPA pre-training (Claudio, 28/11): **one per model and variant on NYU raw + KITTI raw together**, balanced
  (half NYU, half KITTI per batch; NYU frame resized as today, KITTI random 4:3 crop then the same resize):
  6 pre-trainings. Fine-tuning separately on NYU and on KITTI:
  18 decoder runs with a frozen encoder, plus an ablation (30/11) with the encoder unfrozen at the decoder's
  learning rate (`freeze_encoder: false`): 18 more. **1 seed for now** for all. Zero-shot evaluation (SUN RGB-D, DIODE or Virtual KITTI 2) later.
- Pre-training and fine-tuning use the full NYU raw set, not only the 795 labeled frames.
- NYU validation = ~5% of the non-test raw scenes (chosen by a hash of the scene id, so it never depends on which scenes are on disk; `data.datasets.check_list` rejects lists containing test or val scenes), excluded from LeJEPA pre-training (`frames`), train (`triplets`) and the 654 test scenes:
  `python -m data.download.nyu triplets` writes `nyu_raw_val_scenes.txt` and the train/val frame triplets.
  Fine-tuning validates on those scenes (14/12, as SC-DepthV3): raw Kinect depth projected onto the rectified RGB frame
  with the NYU toolbox calibration (`data/nyu_projection.py`), valid pixels only, every 10th frame:
  `python -m data.download.nyu val-pairs` writes `nyu/rect_depth/` and `splits/nyu_raw_val_pairs.txt` (`val_list` of
  every NYU fine-tuning config). `select_best: true` (model.pt = lowest val abs_rel epoch) only for BoRe, as its paper.

## Conventions
- Run configs: YAML in `configs/runs/`. LeJEPA recipes: `configs/lejepa/` (per-dataset `by_dataset` and per-encoder
  `by_model` blocks). Unknown keys are an error in both (`RunConfig`, recipes); resume refuses a config that differs
  from the stored one, and a pre-training resume refuses a recipe that differs from its `recipe.yaml`.
- Data, runs and caches stay outside the repo: `LG_DATA_ROOT`, `LG_RUNS_ROOT`, `LG_CACHE_ROOT`.
- `to_depth` uses min depth 0.1 m (Monodepth2 convention); `MIN_DEPTH=1e-3` is only for metrics and clamping.
- Tests must run on CPU; add a test for any risky logic.

## Status (9/12)
- LeJEPA classic aligned with the official code (9/12): no clipping, per-step schedule, BoRe weight decay 5e-2,
  recipe stored per run; the six pre-training configs in `configs/runs/` ran 2 CPU steps each on synthetic
  NYU-size / KITTI-size frames. The FlexDepth classic run started on 1/12 predates this and is redone.
- Split lists live in the data root (`<LG_DATA_ROOT>/splits/`, `/work/data/splits/` in the container), not in the repo;
  `--list splits/...` is resolved against the data root.
- FlexDepth-Nano retrained on NYU with `train_flexdepth_nyu.py` on the lab (50 epochs, `weights/flexdepth_n_nyu/`).
- Step 2 (reference weights, CPU, 28/11): all six runs done (FlexDepth NYU / KITTI, BoRe-Depth NYU / KITTI,
  ZipDepth NYU / KITTI), JSON + `summary.csv` in `results/step2_public/` (protocol, weight SHA-256 and README
  comparison in its README). BoRe NYU matches its README; KITTI numbers are on the 652 improved-GT split, not
  comparable with the raw-LiDAR Eigen tables of BoRe and FlexDepth. Released checkpoints are on the lab in
  `cache/public_weights/{bore,flexdepth_n_kitti}/` (not in git). The released FlexDepth checkpoints carry `thop`
  `total_ops`/`total_params` buffers, dropped by the loader since PR #9; their `encoder.pth` stores only
  height/width/use_stereo (192×640 for KITTI).
- Depth Anything V2 Large pseudo-depth on the lab (1080 Ti, fp32), in `data/pseudo_depth/dav2_vitl/`:
  NYU **done** (28/11): 24,863 PNG (16-bit), no frame missing, 5.6 GB, 3.2 h at 2.1 frames/s, 2.8 GB GPU memory.
  KITTI **done** (29/11): 27,154 PNG (16-bit, 1242×375), no `.tmp.png`, 11 GB, 13.1 h at 0.58 frames/s, 6.0 GB GPU memory.
- KITTI: layout on ALCOR verified (151 drives, 47,889 frames, annotated GT on the same drives); `--make_splits` run on
  28/11: 109 train / 14 val / 28 Eigen test drives, 27,154 train triplets, 652 test pairs; no test or val drive in any
  path of the train lists.
- NYU: 24,863 train triplets (the `.bak` lists from before the `ppm_ok` fix were removed on 29/11).

## Lab right now (9/12)
- **Two machines** (`docs/alcor.md`), each with its own folder:
  - **Tower GTX** (`alcor-gtx`): `/mnt/hdd2/masciarelli`; 1080 / 1080 Ti in fp32, 15 GB of RAM. Data on the SSD:
    `/mnt/hdd2/masciarelli/data` is a symlink to `/mnt/ssd2/masciarelli/data` (88 GB: every file named in the split
    lists + labeled, rect, KITTI depth, pseudo-depth), the full original in `data_hdd/`; a new list naming other
    files needs them copied to the SSD first. GPU 1 reports `ERR!` on fan / power and 100% utilisation with no
    process: avoid it (to report to the GPU admins). Since 3/12 `run.sh` defaults to the Titan folder, so on the GTX:
    `BASE=/mnt/hdd2/$USER scripts/alcor/run.sh ...`.
  - **Tower Titan** (since 2/12): 4x TITAN V (12 GB, fp16 autocast), 125 GB of RAM, hard disks only;
    `/mnt/hhd3/masciarelli`, the default `BASE` of `run.sh`.
- Started on 1/12 on the GTX (Luca): `pretrain_flexdepth_joint_dense` (dense recipe unchanged: it finishes or resumes
  as it is; it reads `data_hdd/`, keep it until the run ends) and `pretrain_flexdepth_joint_classic`, to **redo**
  with the corrected classic recipe: stop it if it still runs, move its run directory away
  (e.g. `mv runs/pretrain_flexdepth_joint_classic runs/old_pretrain_flexdepth_joint_classic`), then launch
  `configs/runs/pretrain_flexdepth_joint_classic.yaml` (resuming the old directory is refused: its config clips).
- Test-set evaluations and list generation run on CPU (`run.sh cpu ...`), no booking.
- On the lab the repository is only updated with `git pull` (no edits there); outputs go to
  `runs/` and `cache/`, and results reach `results/` through a PR.

## Next steps
1. Pre-trainings with the six configs (one job per booked GPU): redo FlexDepth classic (see above), then ZipDepth and
   BoRe, classic and dense. A few steps on CPU on the lab with the real lists first if a config is new there
   (no booking): `--set max_steps_per_epoch=2 epochs=1 batch_size=4 device=cpu name=<test name>`.
2. From the first real runs: batch size that fits (fp32 on the GTX, fp16 on the Titan), time per epoch, then the
   GPU-credit plan for the 6 pre-trainings + 36 fine-tunings (18 frozen + 18 unfrozen).
3. BatchNorm frames: **decided** (29/11 random arm, 9/12 LeJEPA arms too): both arms re-estimate BatchNorm on the
   joint pre-training frames (`bn_lists`, `bn_image_size` in every fine-tuning config), on NYU and KITTI fine-tuning.
4. NYU frames (9/12): pre-training, BatchNorm and fine-tuning all read the rectified PNGs; `nyu/rect` must cover
   `splits/nyu_raw_frames_stride10.txt` (`scripts/train_flexdepth_nyu.py --make-png --list <list>`), a missing PNG is an error.

## Open items
- Step-3 loss: `photometric` (FlexDepth), `bore` (BoRe, configs `finetune_bore_{nyu,kitti}.yaml`, batch 8 to tune;
  BoRe input is ImageNet-normalised since 14/12, so eval-public BoRe must be regenerated) and `zipdepth` (ZipDepth) implemented; ZipDepth `cross_scale.low_to_high`
  is trained with the decoder in both. Not yet run as a training job on GPU.
- `make_views` takes ~65% of a training step on CPU; not measured on GPU yet.
