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
  (joint NYU + KITTI pre-training: `dataset: joint` + `train_lists`, see `configs/runs/example_pretrain_joint.yaml`)
- `python main.py eval-public --model flexdepth|zipdepth|bore --dataset nyu|kitti --weights <path> --test-list splits/nyu_labeled_test.txt`
- FlexDepth on NYU (original trainer, needs CUDA + `pip install '.[flexdepth-train]'`):
  `python scripts/train_flexdepth_nyu.py --name flexdepth_n_nyu [-- <extra FlexDepth options>]`
- ZipDepth pseudo-depth for `loss: zipdepth` (Depth Anything V2 Large, GPU, resumable; `--limit 200` to time it; NYU ~2 frames/s on a 1080 Ti):
  `python scripts/make_pseudo_depth.py --dataset nyu|kitti --list splits/<dataset>_raw_triplets_train.txt`

## Hard rules
- `sota/` is pinned third-party code: NEVER modify it. Adapt in `models/baselines.py` or the callers of `sota/loader.py`.
- `models/meter.py` is METER from phase 1: do not change it without asking.
- Precision: fp32 on the lab GPUs (Pascal) and in every test; fp16 autocast only on newer GPUs (`utils/device.py`). Never bf16 (SIGReg diverges).
- Step-3 loss (decided 28/11): the original loss where the model has one. `loss: photometric` for FlexDepth and
  BoRe-Depth, `loss: zipdepth` for ZipDepth (`ZipDepthLoss` on Depth Anything V2 Large pseudo-depth, as in its
  original distillation). `loss: silog` (ground truth) is only a reference. The trainer refuses `zipdepth` on other models.
- LeJEPA pre-training (Claudio, 28/11): **one per model and variant on NYU raw + KITTI raw together**, balanced
  (half NYU, half KITTI per batch; NYU frame resized as today, KITTI random 4:3 crop then the same resize):
  6 pre-trainings. Fine-tuning separately on NYU and on KITTI:
  18 decoder runs with a frozen encoder, plus an ablation (30/11) with the encoder unfrozen at the decoder's
  learning rate (`freeze_encoder: false`): 18 more. **1 seed for now** for all. Zero-shot evaluation (SUN RGB-D, DIODE or Virtual KITTI 2) later.
- Pre-training and fine-tuning use the full NYU raw set, not only the 795 labeled frames.
- NYU validation = ~5% of the non-test raw scenes (chosen by a hash of the scene id, so it never depends on which scenes are on disk; `data.datasets.check_list` rejects lists containing test or val scenes), excluded from LeJEPA pre-training (`frames`), train (`triplets`) and the 654 test scenes:
  `python -m data.download.nyu triplets` writes `nyu_raw_val_scenes.txt` and the train/val frame triplets.

## Conventions
- Run configs: YAML in `configs/runs/`. LeJEPA recipes: `configs/lejepa/`. Unknown keys are an error in both
  (`RunConfig`, recipes); resume refuses a config that differs from the stored one.
- Data, runs and caches stay outside the repo: `LG_DATA_ROOT`, `LG_RUNS_ROOT`, `LG_CACHE_ROOT`.
- `to_depth` uses min depth 0.1 m (Monodepth2 convention); `MIN_DEPTH=1e-3` is only for metrics and clamping.
- Tests must run on CPU; add a test for any risky logic.

## Status (28/11)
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

## Lab right now (1/12)
- **Data on the SSD**: `/mnt/hhd3/masciarelli/data` is a symlink to `/mnt/ssd2/masciarelli/data` (88 GB: every file
  named in the split lists + labeled, rect, KITTI depth, pseudo-depth); the full original is in `data_hdd/`
  (`docs/alcor.md`). A new list naming other files needs them copied to the SSD first.
- Running on 1/12 (Luca): `pretrain_flexdepth_joint_dense` and `pretrain_flexdepth_joint_classic`, started before
  the switch, so they still read `data_hdd/`: keep it until they finish (a resume reads the SSD, same paths).
- GPU 1 reports `ERR!` on fan / power and 100% utilisation with no process: avoid it (to report to the GPU admins).
- GPU 0 (1080, 8 GB) is free. Test-set evaluations and list generation run on CPU (`run.sh cpu ...`), no booking.
- On the lab the repository is only updated with `git pull` (no edits there); outputs go to
  `runs/` and `cache/`, and results reach `results/` through a PR.

## Next steps
1. Joint pre-training data: **done** (29/11, `dataset: joint`, `JointFrames` + `BalancedEpochSampler`), CPU tests
   pass and 2 steps run for every encoder and variant on synthetic frames. Next: a few steps on CPU on the lab with
   the real lists (no booking), e.g. `--set max_steps_per_epoch=2 epochs=1 batch_size=4 device=cpu`.
2. First real pre-training on the lab (GPU booked): batch size that fits in fp32, time per epoch, then the
   GPU-credit plan for the 6 pre-trainings + 36 fine-tunings (18 frozen + 18 unfrozen).
3. Random arm BatchNorm frames: **decided** (29/11): the joint pre-training frames (`bn_lists`, `bn_image_size`
   in the fine-tuning config), on both NYU and KITTI fine-tuning.

## Open items
- Step-3 loss: `photometric` (FlexDepth, BoRe) and `zipdepth` (ZipDepth) implemented; ZipDepth `cross_scale.low_to_high`
  is trained with the decoder in both. Not yet run as a training job on GPU.
- `make_views` takes ~65% of a training step on CPU; not measured on GPU yet.
