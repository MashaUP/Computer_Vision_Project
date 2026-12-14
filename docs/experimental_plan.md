# Experimental plan: frozen LeJEPA encoders vs original models

FlexDepth-Nano, ZipDepth-Base, BoRe-Depth. Evaluation on NYU Depth V2 (654) and KITTI (652).

Editable version of the former `piano_sperimentale_lejepa.pdf` (Luca, 27/11), updated on 29/11 with Claudio's
changes of 28/11: one joint pre-training per model and variant on NYU raw + KITTI raw (balanced), 1 seed for now,
zero-shot evaluation later.
Tick a box in the same commit that completes the item. Protocol details: [`protocol.md`](protocol.md).

## 0. Prerequisites, decisions and common setup
- [x] **Step-3 decoder loss agreed** (28/11; it replaces option A, "photometric for all", and option B, "GT depth on the labelled frames only")
  - [x] FlexDepth-Nano: photometric self-supervised loss on NYU raw / KITTI raw triplets (`loss: photometric`)
  - [x] BoRe-Depth: stage 1 of its paper, `L_view + L_geo + L_bnd` with Depth Anything V2 pseudo-depth (`loss: bore`, 14/12; stage 2 not reproducible: unreleased MPViT segmentation encoder)
  - [ ] Pseudo-depth for `loss: bore` on the lab (same `make_pseudo_depth.py` run as ZipDepth: NYU and KITTI triplet targets are already done)
  - [x] ZipDepth-Base: its own `ZipDepthLoss` on Depth Anything V2 Large pseudo-depth, as in its original distillation (`loss: zipdepth`, PR #4)
  - [x] Ground-truth `silog` kept as a reference only
- [x] **Test sets and unified evaluation protocol**
  - [x] NYU test set (654 images) and KITTI test set (652 Eigen pairs, `kitti_eigen_test.txt`, generated and checked on 28/11), same crops and depth caps
  - [x] Metrics after *median scaling* and after *scale-and-shift*
- [x] **Training data lists** (in `<data root>/splits/`)
  - [x] NYU raw: 24,863 train triplets, ~5% of the non-test scenes held out for validation
  - [ ] NYU validation pairs (14/12, SC-DepthV3 style): raw Kinect depth projected on the rectified RGB, `python -m data.download.nyu val-pairs` (CPU), then copy `nyu/rect*` and the list to the GTX SSD
  - [x] KITTI raw: 27,154 train triplets (109 drives), 14 validation drives, 28 Eigen test drives excluded; leak-checked on 28/11
- [x] **Common trainer** (based on FlexDepth)
  - [x] Remove the method-specific heuristics
  - [x] Reproducible seed handling
  - [x] Encoder BatchNorm kept in `eval`

## 1. Retraining FlexDepth on NYU
- [x] Download the NYU raw sequences (~400 GB)
- [x] Retrain **FlexDepth-Nano** on NYU with the original recipe (50 epochs)
- [x] Save and check the NYU reference checkpoint (`weights/flexdepth_n_nyu/`)

## 2. Evaluation of the reference weights (no retraining)
- [x] **FlexDepth-Nano** (1.52 M)
  - [x] Evaluate on KITTI (652) with the released weights (HuggingFace `StarNew/flexdepth`, 192×640; `results/step2_public/`)
  - [x] Evaluate on NYU (654) with the step-1 checkpoint
- [x] **ZipDepth-Base** (6.79 M)
  - [x] Load the released zero-shot weights (check 278/278 tensors): 278 tensors in `zipdepth_base.pth` = 276 model weights, all loaded strictly and equal after loading, + the `mean` / `std` normalisation buffers
  - [x] Evaluate on NYU (654) and KITTI (652) at their own resolutions (384×512, 384×1280; `results/step2_public/`)
- [x] **BoRe-Depth** (8.66 M)
  - [x] Download the NYU and KITTI weights from Drive and load them with *strict key checking* (`weights_only=True`, SHA-256 in `results/step2_public/README.md`)
  - [x] Evaluate on NYU (654) and KITTI (652) (256×320, 256×832; `results/step2_public/`)
- [x] Save all step-2 numbers (FlexDepth NYU included) in `results/` as JSON / CSV (`results/step2_public/`)

## 3. LeJEPA SSL pre-training and decoder fine-tuning (1 seed for now)

### 3.0 Pseudo-depth targets for ZipDepth (Depth Anything V2 Large)
- [x] Weights cached on the lab and loaded strictly; 200-frame timing on NYU (1080 Ti, fp32: 2.0 frames/s, 2.8 GB)
- [x] NYU, 24,863 frames (28/11: 3.2 h at 2.1 frames/s, 5.6 GB, no frame missing)
- [x] KITTI, 27,154 frames (28-29/11: 13.1 h at 0.58 frames/s, 6.0 GB GPU memory, 11 GB, no `.tmp.png` left)

### 3.1 SSL pre-training of the encoders (hook on the level-5 feature map), on NYU raw + KITTI raw together
- [x] **Joint balanced data for `task: pretrain`** (`dataset: joint`, `train_lists`; `configs/runs/example_pretrain_joint.yaml`)
  - [x] Two frame lists (`nyu_raw_frames_stride10.txt`, `kitti_raw_frames.txt`), each checked by `check_list` for its dataset
  - [x] Every batch half NYU, half KITTI (`BalancedEpochSampler`: larger list once per epoch, smaller one cycled)
  - [x] Same input for both: NYU frame resized as today (4:3, e.g. 288×384); KITTI random 4:3 crop (375×500) then the same resize; then the LeJEPA views (Depth Anything V2 recipe with a 4:3 crop)
  - [x] CPU tests (`tests/test_trainer.py`), and 2 joint pre-training steps on CPU for each encoder and variant on synthetic NYU-size / KITTI-size frames (29/11)
  - [ ] A few steps on CPU on the lab with the real lists (no booking), then the first real pre-training (time per epoch, batch size that fits in fp32)
- [x] **LeJEPA classic aligned with the official recipe** (audit 8/12, corrections agreed with Claudio on 9/12; `docs/protocol.md`, *LeJEPA recipes*)
  - [x] No gradient clipping (the recipe requires `grad_clip: 0` and the trainer refuses a classic run that clips)
  - [x] Warm-up + cosine stepped every batch, down to lr / 1000 (`sched_interval: step`); dense keeps the per-epoch schedule of METER
  - [x] Weight decay 5e-2 for BoRe-Depth (MPViT is a transformer), 5e-4 for the CNN encoders (`by_model` in the recipe)
  - [x] Declared, not changed: 2 + 6 views on every encoder, warm-up 10 epochs, fp32 / fp16, batch and epochs; projector size (classic ~23-26× dense) as a limitation
  - [x] Each pre-training stores its resolved recipe (`recipe.yaml`, checkpoint); a resume with a changed recipe is refused
- [x] **The six run configs** `configs/runs/pretrain_<flexdepth|zipdepth|bore>_joint_<classic|dense>.yaml`, identical except name, model, variant, recipe and `grad_clip` (`tests/test_pretrain_configs.py`); 2 CPU steps each on synthetic NYU-size / KITTI-size frames (9/12)
- [ ] **FlexDepth-Nano (YOLO11-N)**
  - [ ] **LeJEPA classic** pre-training (pooled embedding): **to redo** with the corrected recipe (the run started on 1/12 clipped gradients and stepped the schedule per epoch)
  - [ ] **LeJEPA dense** pre-training (4×4 grid): started on 1/12 (Luca, Tower GTX)
- [ ] **ZipDepth-Base (QARep CNN)**
  - [ ] **LeJEPA classic** pre-training (pooled embedding)
  - [ ] **LeJEPA dense** pre-training (4×4 grid)
- [ ] **BoRe-Depth (MPViT-Tiny)** (note: ~15 img/GPU in `fp32`)
  - [ ] **LeJEPA classic** pre-training (pooled embedding)
  - [ ] **LeJEPA dense** pre-training (4×4 grid)

One pre-training per model and variant on both datasets, 1 seed: **6 in total**. The first real run also gives
the time per epoch for the GPU-credit plan.

### 3.2 Decoder-only fine-tuning with a frozen encoder (1 seed per arm for now)
For every model, **separately on NYU and on KITTI**, with the same jointly pre-trained encoder: same trainer,
frozen encoder with BN in `eval`; for ZipDepth-Base the fusion layer (0.3%, `cross_scale.low_to_high`) is trained
together with the decoder. Loss as decided in section 0.

- [ ] **FlexDepth-Nano** (NYU and KITTI)
  - [ ] **Random**, with the BatchNorm statistics re-estimated on the joint pre-training frames (`bn_lists`)
  - [ ] **LeJEPA classic**
  - [ ] **LeJEPA dense**
- [ ] **ZipDepth-Base** (NYU and KITTI)
  - [ ] **Random**, with the BatchNorm statistics re-estimated on the joint pre-training frames (`bn_lists`)
  - [ ] **LeJEPA classic**
  - [ ] **LeJEPA dense**
- [ ] **BoRe-Depth** (NYU and KITTI)
  - [ ] **Random**, with the BatchNorm statistics re-estimated on the joint pre-training frames (`bn_lists`)
  - [ ] **LeJEPA classic**
  - [ ] **LeJEPA dense**

3 models x 3 initialisations x 2 datasets, 1 seed: **18 decoder trainings in total**.

### 3.3 Ablation: unfrozen encoder (1 seed per arm)
The 18 runs of 3.2 again with `freeze_encoder: false`: encoder trained together with the decoder, same learning
rate (one parameter group), BatchNorm in train mode; everything else unchanged.

- [ ] **FlexDepth-Nano** (NYU and KITTI): Random, LeJEPA classic, LeJEPA dense
- [ ] **ZipDepth-Base** (NYU and KITTI): Random, LeJEPA classic, LeJEPA dense
- [ ] **BoRe-Depth** (NYU and KITTI): Random, LeJEPA classic, LeJEPA dense

**18 more trainings** (36 fine-tunings in total).

## 4. Final evaluation and comparative analysis
- [ ] Evaluate every step-3 checkpoint on NYU (654) and KITTI (652) with the unified protocol
- [ ] Collect the step-3 results (*median scaling* and *scale-and-shift*; 1 seed for now, mean ± std if seeds are added)
- [ ] Compare results **within each model** (no cross-model comparison: the decoders differ by ~20×)
  - [ ] Place **LeJEPA classic** and **LeJEPA dense** between **Random** (lower bound) and **released weights / steps 1–2** (reference)
  - [ ] **Classic vs dense** per architecture and per domain (NYU vs KITTI)

## 5. Later: zero-shot evaluation on unseen datasets
After the main results (Claudio, 28/11: "maybe later"): evaluate on a dataset never seen in pre-training or
fine-tuning. Candidates: SUN RGB-D, DIODE, Virtual KITTI 2.
- [ ] Choose the datasets, the checkpoints to evaluate and the protocol
- [ ] Download and prepare the test split(s) on the lab
- [ ] Evaluate and add the results to `results/`
