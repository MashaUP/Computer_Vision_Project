# Comparison protocol

## Question
Does LeJEPA pre-training of a lightweight encoder, on unlabelled frames of both target domains (NYU raw and
KITTI raw together), improve monocular depth estimation over random initialisation, when the encoder is then
frozen and only the decoder is trained on each dataset?

Protocol as agreed with Claudio Schiavella (email of 28/11 + messages of 28/11 evening): one joint pre-training
per model and variant, 1 seed for now, zero-shot evaluation on unseen datasets later.

## Models
| Model | Encoder | Decoder | Pyramid (channels, finest to deepest) | Native output |
|---|---|---|---|---|
| FlexDepth-Nano | YOLO11-N, 1.37 M | 0.16 M | 16 / 64 / 128 / 128 / 256 | sigmoid disparity (4 scales) |
| ZipDepth-Base | QARep CNN, 6.63 M (unfused) | 0.15 M | 24 / 48 / 96 / 192 / 384 | affine-invariant inverse depth (ReLU) |
| BoRe-Depth | MPViT-Tiny, 5.63 M | 3.04 M | 64 / 96 / 176 / 216 / 216 | depth = 1 / (10 sigmoid + 0.01) |
| METER (xxs / xs / s) | MobileViT, 0.64 / 1.20 / 2.99 M | 0.08 / 0.25 / 0.30 M | 5 levels | metric depth (1/4 resolution) |

Numbers measured on the pinned commits (`tests/test_baselines.py`). Decoders differ by about 20x,
so LeJEPA gains are compared **within** each model, not across models.

## Steps (per model)

The [26 December report](../risultati_lean_geometry_2026-12-26.md) covers the unfrozen runs with seed 0.
The FlexDepth pilot predates NYU depth validation. The BoRe-Depth runs predate the 19 December changes
to NYU validation and the horizontal flip. The protocol below describes the current implementation.

1. **Public weights**, evaluated on the test sets without retraining (FlexDepth on NYU: retrained by us).
2. **LeJEPA pre-training** of the encoder on the deepest map (stride 32), **once per model and variant on
   NYU raw and KITTI raw together** (decided 28/11, replaces "one pre-training per dataset"), with test and
   validation scenes / drives of both datasets excluded and balanced sampling (see *Joint pre-training data*):
   - classic: official recipe, [`configs/lejepa/classic.yaml`](../configs/lejepa/classic.yaml), with the declared
     differences of *LeJEPA recipes* below;
   - dense: METER recipe (lambda 0.02, lr 5e-3, 4x4 grid), [`configs/lejepa/dense.yaml`](../configs/lejepa/dense.yaml);
   - the six runs: `configs/runs/pretrain_<flexdepth|zipdepth|bore>_joint_<classic|dense>.yaml`, identical except
     for name, model, variant, recipe and `grad_clip` (`tests/test_pretrain_configs.py`);
   - `classic_phase1.yaml` / `dense_phase1.yaml` reproduce the course-project code exactly: same views,
     loss and gradients for the same seed (`scripts/verify_phase1_equivalence.py`). The protocol `dense`
     differs from `dense_phase1` only in drawing crops and colour augmentation per image (phase 1 drew
     one set of parameters for the whole batch).
3. **Frozen encoder, decoder-only training**, identical procedure for the three initialisations
   (random, LeJEPA classic, LeJEPA dense), **separately on NYU and on KITTI**, **1 seed for now**
   (`training/trainer.py`, `task: finetune`). The same jointly pre-trained encoder is used for both datasets.
   - Loss (decided 28/11): the original loss of each model. FlexDepth: photometric
     self-supervised loss on frame triplets (`training/photometric.py`, `loss: photometric`) on
     its 4 decoder disparities as in Monodepth2 (7/12, after the collapse of the KITTI dense run). BoRe-Depth: `loss: bore`
     (14/12), stage 1 of its paper (see *BoRe-Depth stage 1* below), no longer `photometric`. Every fine-tuning saves `model_epoch<NNN>.pt` per epoch; `precision: fp32` forces fp32.
     FlexDepth follows its original recipe (`configs/runs/finetune_flexdepth_{kitti,nyu}_photometric.yaml`): NAdam without
     weight decay, StepLR(15, 0.1), gradient clipping 10, depth range 0.1 / 100 m on KITTI (`train_max_depth`; metrics stay
     capped at 80) and **both stages**: 30 epochs, then `stage2_epochs: 20` with a fresh decoder, two frozen copies of the
     stage-1 model as teachers, a dynamic mask `|d0^0.7 - d1^0.7| < mu` on the photometric error, the uncertainty net
     (`var_net`) and MuPredictor (`dy_mu`). The protocol overrides the encoder: it is our init (frozen; re-created from the
     same init in stage 2 for the unfrozen ablation). MuPredictor receives no gradient (as in the original, the mask is
     not differentiable): its `mu` is a fixed function of its initial weights. ZipDepth:
     its own `ZipDepthLoss` (SSI after median/MAD normalisation + 4-scale gradient matching, weights 1 / 2)
     on Depth Anything V2 Large pseudo-depth, as in its original distillation (`loss: zipdepth`;
     targets from `scripts/make_pseudo_depth.py`, on the middle frames of the same triplet lists).
     ZipDepth follows its **released code** (`sota/zipdepth` @ 91f3fd2: `configs/default.json`, `scripts/train.py`,
     `zipdepth/training/trainer.py`, `zipdepth/data/transforms.py`; `configs/runs/finetune_zipdepth_{nyu,kitti}.yaml`,
     7/12): AdamW lr 1e-3 wd 0.05, OneCycleLR per step (pct 0.05, div 25 / 1000, cosine), batch 96, gradient clipping
     1.0, and its augmentation (random crop after a shorter-side resize or plain resize, p = 0.5 each; flip 0.5; channel
     shuffle and grayscale at 0.05; no colour jitter; pseudo-depth resized with nearest neighbours). Not followed: its
     384x384 input (we use the size of the other models: 288 x 384 on NYU, 192 x 640 on KITTI), its 5 epochs on 14.1 M
     images (we train 25 epochs on our ~25 k frames), bf16 (fp32 on Pascal, fp16 autocast on Volta and newer).
     **The released code differs from the ZipDepth paper** (arXiv 2607.08771, sec. 4.1 and supplementary, checked 19/12);
     we follow the code, declared decision (19/12):
     - schedule: the paper trains in 3 stages, each from the previous checkpoint: 256² for 10 epochs (batch 192 / GPU,
       peak lr 1e-3), 384² for 5 epochs (batch 128 / GPU, peak lr 1e-4), 512² for 3 epochs (batch 96 / GPU, peak lr
       2.5e-4), on 2 GPUs; the code has one stage (384², 5 epochs, batch 96, lr 1e-3);
     - lr schedule: the paper uses a linear warm-up over half an epoch, then cosine annealing to 1 % of the peak; the
       code uses OneCycleLR (5 % warm-up from lr / 25, down to lr / 25 000);
     - augmentation: the paper uses only a shorter-side resize, a random square crop and horizontal flip ("no additional
       data augmentation"); the code also uses a plain resize (p = 0.5), channel shuffle and grayscale (p = 0.05);
     - not in the paper, taken from the code only: optimizer (AdamW), weight decay 0.05, gradient clipping 1.0, bf16,
       4 scales of the gradient loss, encoder from scratch (`pretrained=False`; the paper states it only for the
       baselines);
     - same in both: loss (median / MAD normalisation, SSI x 1 + gradient x 2), Depth Anything V2 Large pseudo-labels,
       the 17-domain 14.1 M image pool (domain-balanced sampler: T = 0.2 in the supplementary, 0.1 in `default.json`;
       not used here). The paper fine-tunes on neither NYU nor KITTI (zero-shot evaluation, least-squares alignment).
     Ground-truth `silog` is implemented as a reference only.
   - ZipDepth's output is affine-invariant inverse depth: its validation uses scale-and-shift, and its
     test numbers are read after scale-and-shift (median scaling is reported but not meaningful).
   - **Ablation (30/11): unfrozen encoder.** The same 18 runs again with `freeze_encoder: false`: the encoder is
     trained together with the decoder, in one parameter group with the **same learning rate** as the decoder,
     BatchNorm in train mode; everything else (loss, data, schedule, epochs, seed, random-arm BatchNorm
     re-estimation before training) as in the frozen runs. It shows whether the LeJEPA gain survives when the
     encoder can adapt.

Totals (1 seed): **6 pre-trainings** (3 models x 2 variants, each on NYU + KITTI), **18 decoder trainings**
with a frozen encoder (3 models x 3 initialisations x 2 datasets) and **18 with the encoder unfrozen** (ablation),
i.e. 42 training runs, each decoder evaluated on the test set of its
dataset; plus FlexDepth on NYU and the public-weight evaluation (done). More seeds only if the results and the GPU
budget call for them (Claudio, 28/11: "for now 1").

4. **Later: zero-shot evaluation** on a dataset never seen in pre-training or fine-tuning (Claudio, 28/11:
   "maybe later"). Candidates: SUN RGB-D, DIODE, Virtual KITTI 2. Which checkpoints and which split: to define
   when the main results are in.

## LeJEPA recipes (pre-training)
**classic** follows the official code (galilai-group/lejepa @ c293d29: README "GOTO hyperparameters", paper,
`MINIMAL.md`), checked against it on 8/12. On 9/12 Claudio agreed to correct three points (no gradient clipping,
schedule stepped every batch, BoRe weight decay) and to keep and declare the 2 + 6 views. What follows the official code:
- the README views and augmentation: 2 global views of 224 px (scale 0.3-1) and 6 local views of 98 px (0.05-0.3),
  flip, colour jitter, grayscale, blur, solarize; projector MLP 2048-2048-512 with BatchNorm on the global average
  of the deepest map; SIGReg (Epps-Pulley, 17 points; 1024 slices, ~1000 in the official launch scripts),
  lambda 0.05, invariance to the centre of the global views;
- AdamW, lr 5e-4, weight decay **5e-4 for the CNN encoders** (FlexDepth, ZipDepth) and **5e-2 for BoRe-Depth**, whose
  MPViT encoder is a transformer (official values by architecture; `by_model` in the recipe);
- **no gradient clipping**, as the official code (`grad_clip: 0` in the recipe: the trainer refuses a classic run
  whose config clips);
- linear warm-up + cosine **stepped every batch**, from lr / 100 to lr, then down to lr / 1000
  (`sched_interval: step`).

Declared differences from the official recipe (kept on purpose, to state in the paper):
1. **2 + 6 views on every encoder.** The paper trains non-ViT backbones on global views only; we keep the README
   multi-crop for all three encoders (decided 9/12): one recipe for every encoder, and the same number of views (8)
   as the dense variant.
2. **Warm-up of 10 epochs out of 50**, as phase 1 and dense (`MINIMAL.md` warms up for 1 epoch; the README gives no length).
3. **Precision:** fp32 on Pascal, fp16 autocast on Volta and newer, never bf16 (the official code trains in bf16;
   SIGReg diverged in bf16 in phase 1).
4. **Batch size and epochs** set by the lab budget: batch 64 (half NYU, half KITTI), 50 epochs (the official runs use
   batch 512 and 100-400 epochs).

**dense** is the METER recipe and is not changed: schedule stepped once per epoch, no gradient clipping (as the
phase-1 dense checkpoints, read on 9/12: Lightning `Trainer` without `gradient_clip_val`; the runs started before
used 1.0), lambda 0.02, lr 5e-3, weight decay 5e-2, 2 x 256 px + 6 x 128 px views, projector 256-512-64 per token.

**Limitation (not corrected): projector size.** The classic projector (official MLP on the pooled map) has 23-26
times the parameters of the dense one (per-token MLP of METER), as many as the encoder itself, measured on 9/12:

| Encoder | Encoder params | Classic projector | Dense projector | Ratio |
|---|---|---|---|---|
| FlexDepth-Nano | 1.37 M | 5.78 M | 0.23 M | 24.9x |
| ZipDepth-Base | 6.63 M | 6.04 M | 0.26 M | 22.8x |
| BoRe-Depth | 5.63 M | 5.70 M | 0.22 M | 25.7x |

The projector is discarded after pre-training (only the encoder is fine-tuned), but it shapes the pre-training
objective, so classic vs dense also differ in projector capacity. Stated as a limitation; an ablation (e.g. dense
with the classic projector) only if reviewers ask for it (Claudio, 9/12).

Runs keep what they used: a pre-training stores its resolved recipe (`recipe.yaml` in the run directory and in the
checkpoint), and a resume with a different recipe is refused.

## Joint pre-training data (`dataset: joint`, `configs/runs/pretrain_*_joint_*.yaml`)
- Every batch holds the same number of NYU and KITTI frames, so neither dataset dominates (Claudio: balanced
  sampling; Luca: half-half batches). Frames come from `nyu_raw_frames_stride10.txt` and `kitti_raw_frames.txt` (KITTI train drives),
  both checked by `check_list` (no test or validation scene / drive).
- Same input size and shape for both datasets (Luca's proposal, 29/11): **NYU unchanged**, the whole 4:3 frame
  resized to the pre-training size (e.g. 288 x 384); **KITTI: a random 4:3 crop first** (375 x 500 out of
  375 x 1242, a new position every time), then the same resize as NYU. The LeJEPA views are drawn from that
  image, as today. No distortion, NYU keeps its full field of view, KITTI loses horizontal context (an accepted
  limit, also in Depth Anything).
- This is the Depth Anything V2 recipe (`sota/depth_anything_v2/metric_depth/dataset/`: resize keeping the aspect
  ratio until the shorter side reaches the crop size, then a random crop) with a 4:3 crop instead of a square one,
  so that NYU is not cropped. Depth Anything trains one dataset at a time, so the per-batch balancing is ours.
- Implementation: `data.datasets.JointFrames` (sources + `random_aspect_crop`) and
  `training.trainer.BalancedEpochSampler`. An epoch has `ceil(max(sizes) / (batch_size / 2))` batches: the larger
  list is seen once, the smaller one is reshuffled and cycled, so both contribute the same number of frames;
  deterministic per (seed, epoch) and resumable mid-epoch. `batch_size` must be even.

## Splits (lists in `<data root>/splits/`, generated on the lab)
| Dataset | Train (raw triplets) | Validation | Test |
|---|---|---|---|
| NYU Depth V2 | 24,863 | ~5% of the non-test raw scenes (hash of the scene id): every 10th RGB frame with the raw Kinect depth projected on it, `nyu_raw_val_pairs.txt` | 654 labelled frames |
| KITTI | 27,154 (109 drives) | 14 drives (hash of the drive name): 1,595 triplets, 1,483 annotated frames | 652 Eigen pairs (28 drives, excluded entirely) |

`data.datasets.check_list` rejects train lists that touch a test or validation scene / drive; on 28/11 the KITTI
lists were also checked on every path of every line.

**NYU validation (decided 14/12, replaces "no validation list on NYU", 1/12).** As SC-DepthV3 (`sc_depth_pl`,
`datasets/validation_folders.py`, `val_mode: depth`): the depth of the validation scenes is the **raw Kinect depth projected
on the rectified RGB frame, not inpainted**, and the metrics use only the pixels with a measurement (0 = invalid, plus the
usual 0.001-10 m range and Eigen crop). `python -m data.download.nyu val-pairs` (after `triplets`, CPU) writes for every
10th RGB frame of each scene of `nyu_raw_val_scenes.txt` the rectified RGB (`nyu/rect/`, 448 x 608, as `--make-png`), the
depth `nyu/rect_depth/<scene>/r-*.png` (uint16 mm, same pixels) and the list `splits/nyu_raw_val_pairs.txt`. The depth comes from
`data/nyu_projection.py`, a port of the official NYU toolbox (`toolbox_nyu_depth_v2.zip`, cs.nyu.edu/~fergus/datasets):
constants of `camera_params.m` copied digit for digit; `project_depth_map.m` (depth undistortion with a noise mask, relative
-> metric depth `351.3 / (1092.5 - d)`, depth plane -> depth world -> RGB world -> RGB plane, z-buffer, `maxDepth` 10 m); RGB
undistorted with the same camera and the same 16 px crop as the PNG cache. Our choices: each RGB frame (the primary stream)
gets the `d-*.pgm` nearest in time and is dropped if it is more than 0.1 s away (`INDEX.txt` is not read: the toolbox matches
by the timestamps in the file names); stride 10 as `nyu_raw_frames_stride10.txt`. Since 19 December, the Eigen crop
on the rectified frame uses rows 29:448 and columns 25:585 in Python slice notation. The 16 px border removal
cuts off the last seven rows of the original crop. The list excludes pairs with fewer than 1,000 valid pixels
in this region. The 654 labelled test frames use the original crop.

## Fairness rules
- Same test sets (NYU 654, KITTI 652 annotated), same crops (Eigen / Garg) and depth caps (10 m / 80 m).
- Metrics after median scaling and after scale-and-shift (on inverse depth): [`evaluation/metrics.py`](../evaluation/metrics.py).
- 1 seed for now (same seed for every arm); mean and standard deviation if more seeds are added. Same training
  budget for every arm.
- Frozen encoder always in eval mode (`DepthBaseline.freeze_encoder()`), so BatchNorm statistics never change.
  Unfrozen ablation: encoder in train mode, same optimiser, learning rate and schedule as the decoder.
- BatchNorm, **both arms** (random since 29/11; LeJEPA arms since 9/12): statistics re-estimated before freezing on
  the same balanced NYU + KITTI frames used by LeJEPA (`bn_lists` = the pre-training `train_lists`, `bn_image_size` =
  its `image_size`, same 4:3 KITTI crop, `bn_recal_batches` batches), for both the NYU and the KITTI fine-tuning, so the
  three arms differ only in the weights. The LeJEPA running statistics come from augmented 224 / 98 px crops and are
  not those of the clean frames the decoder sees. `init: public` keeps the released statistics. The recalibration
  restores each BatchNorm momentum afterwards (an unfrozen encoder would otherwise average every batch ever seen).
- NYU frames (decided 9/12): pre-training, BatchNorm re-estimation and fine-tuning all read the rectified PNGs
  (`nyu/rect/`, 448 x 608), never the raw `.ppm`. `nyu/rect` must cover `splits/nyu_raw_frames_stride10.txt` as well as
  the triplets: `python scripts/train_flexdepth_nyu.py --make-png --list splits/nyu_raw_frames_stride10.txt` (and
  once without `--list` for the triplets). A frame without its PNG is an error. NYU pre-trainings started before this
  (raw `.ppm`) must be restarted.

### BoRe-Depth stage 1 (`loss: bore`, `configs/runs/finetune_bore_{nyu,kitti}.yaml`, decided 14/12)
Source: arXiv 2511.04388, sec. III and IV-A2 (`sota/bore_depth` has no training code). `training/bore_loss.py`:
`L = L_view + L_geo + L_bnd`, all weights 1, no smoothness term; 100 epochs, lr 1e-4; image size 256 x 320 (NYU) and
256 x 832 (KITTI) as `get_size`; depth range 0.1 / 10 m (NYU), 0.1 / 80 m (KITTI) for the loss (the decoder spans 0.1-100).
- `L_view`: 0.15 L1 + 0.85 (1 - SSIM) / 2 (the Monodepth2 error of `training/photometric.py`), warp with the predicted depth
  and the pose, as SC-Depth: auto-mask (warped error below the unwarped one), pixels outside the source dropped, error
  weighted by `1 - D_diff` (no gradient through the weight). The depth of the previous, target and next frames is predicted
  in one pass (the encoder sees 3 x batch images).
- `L_geo`: SC-Depth geometric consistency, `|D_proj - D_interp| / (D_proj + D_interp)`, mean over the valid pixels.
- `L_bnd = 0.1 * |n(D) - n(PD)|_1 + 0.1 * normal ranking` (paper Eq. 7, theta = vartheta = 0.1), implemented as SC-DepthV3
  (`sc_depth_pl` @ bf45d4d, `SC_DepthV3.py` and `losses/normal_ranking_loss.py`): unit normals from the intrinsics `K`
  (kornia `depth_to_normals`, ported in `training/scdepth_losses.py`), the L1 of the normals, and the edge-guided normal
  ranking loss on the target frame as the model sees it (colour-augmented, Sobel edges of its first channel; the
  per-image mean / std normalisation of SC-DepthV3 does not change those edges). Both terms are bounded (unit vectors).
  SC-DepthV3's third term, the mask ranking loss, is left out: BoRe names two terms. PD = Depth Anything V2 Large
  pseudo-depth (`pseudo_depth/dav2_vitl/`, generated by `scripts/make_pseudo_depth.py` for the triplet list; read for the
  target frame). `training/scdepth_losses.py` is GPL-3.0 (adapted from sc_depth_pl, GPL-3.0); the rest of the repository is MIT.
- **Choices where the paper is silent**: PD is affine-invariant inverse depth, so before the normals it is turned into a
  depth: per image, scale only, `s = median(1 / D) / median(pd)` with D detached, `PD = 1 / (s * pd)` clamped to the
  depth range. DAv2's unknown shift is ignored (an approximation; normals do not depend on the scale). A least-squares
  scale + shift fit to D was dropped (15/12): on a flat prediction it gives s ~ 0, a flat PD and a vanishing `L_bnd`
  (seen on the lab, 150 steps from random init); SC-DepthV3 uses LeReS depth as it is, with no fit to D. Weights all 1 (Eq. 8, alpha = beta = gamma = 1),
  so `w_geo` = 1, not SC-DepthV3's 0.1. `depth_to_normals` pads with `replicate` (kornia: `reflect`, which gives a zero
  gradient and a random unit normal on the image border). Values **from the paper**: stage-1 loss terms and weights,
  100 epochs, lr 1e-4, image sizes, depth ranges. Values **from SC-DepthV3** (`configs/v3/{nyu,kitti_raw}.txt`, the paper
  gives no epoch size or batch): Adam (AdamW with weight decay 0), constant lr (StepLR with gamma 1), no clipping, an epoch
  of 1000 steps (`max_steps_per_epoch: 1000`; validation and `select_best` at the end of each such epoch, so 100 epochs =
  100 000 steps), batch 8 on NYU and 4 on KITTI.
  Pose network: the Monodepth2 ResNet-18 of `training/photometric.py` (BoRe's own `PoseNet` loads its weights with
  `torch.hub` and only the depth network is evaluated). Only the finest decoder output enters the loss. Epoch kept, as
  the paper ("weights of the optimal performance period"): `select_best: true`, `model.pt` = the epoch with the
  lowest validation abs_rel (median alignment), named in `best_epoch.txt`, on both datasets (NYU: the projected raw
  Kinect validation pairs, see *Splits*). `model_epoch<NNN>.pt` are all stored. KITTI validation differs from
  SC-DepthV3 (`sc_depth_pl` validates on raw single-scan LiDAR of its val drives): ours uses the annotated KITTI depth
  GT of the 14 val drives, the same GT as our KITTI test, with the same Garg crop and 80 m cap.
- Input normalisation of the BoRe wrapper is ImageNet mean / std (the released inference,
  `sota/bore_depth/datasets/transforms.py`), no longer 0.45 / 0.225 (14/12: this also changes the pre-training).
- **Stage 2 not reproduced**: its semantic loss uses an MPViT segmentation encoder that BoRe-Depth does not release.
  The BoRe-Depth results are therefore stage-1 results. Checked 14/12: the paper names neither the MPViT size nor the
  segmentation dataset or head; the authors do not release `train.py` (GitHub issues #4, #5; the request for the
  semantic encoder in #5 has no answer); the official MPViT repo has segmentation weights only for MPViT-S / -B (UperNet,
  ADE20K), whose channels differ from MPViT-Tiny's, so the cosine loss cannot use them; no fork, reproduction or third-party
  MPViT-Tiny segmentation checkpoint was found. Training one ourselves would also bring supervised ImageNet + segmentation
  knowledge into the encoder, confounding LeJEPA vs random init.

## Numerics
- Pascal GPUs train in fp32, newer GPUs in fp16 autocast, never bf16 (SIGReg diverged in bf16 in phase 1):
  [`utils/device.py`](../utils/device.py).
- SIGReg is not compatible with gradient accumulation: the batch is what fits on the GPU.

## Known pitfalls of the original code (handled here)
- FlexDepth ignores `--seed` (`init_seeds(1 + rank)` is hard-coded) and its `--freeze_encoder` leaves
  BatchNorm in train mode: we only import its architecture.
- ZipDepth: `cross_scale.low_to_high` (18,432 parameters) is not reached from the deepest map, so it is
  trained with the decoder (DDP would need `find_unused_parameters`).
- BoRe-Depth: its MPViT `train()` returns `None` (never chain `.eval()`); mmcv is replaced by plain PyTorch
  for norm layers and checkpoint loading; its public weights must be loaded with strict key checking
  (the original code uses `strict=False`).
- METER needs view sizes divisible by 32 (phase 1 used 256 / 128 px views), so the classic 224 / 98 px views do
  not fit it; FlexDepth, ZipDepth and BoRe-Depth accept them (4 x 4 deepest map at 98 px, 7 x 7 at 224 px).
