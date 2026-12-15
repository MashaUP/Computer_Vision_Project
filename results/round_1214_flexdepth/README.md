# FlexDepth-Nano x LeJEPA, round 11-14 Dec 2026 (ALCOR Titan, GPUs 2/3)

Repo at the time: 68041c6 (pre-training) / later commits for evaluation. fp32, no grad clip, encoder UNFROZEN in fine-tuning
(original FlexDepth recipe), last epoch = model.pt. Joint pre-training NYU raw + KITTI raw, batch 64, 50 epochs.

| arm | KITTI Eigen (652, improved GT) median AbsRel / d1 | NYU labeled test median AbsRel / d1 |
|---|---|---|
| random  | 0.1264 / 0.842 | 0.2215 / 0.658 |
| dense   | 0.1193 / 0.861 | 0.2141 / 0.642 |
| classic | 0.1102 / 0.873 | 0.1984 / 0.679 |

- finetune/ftu32_flexdepth_<ds>_<arm>/: model.pt (last epoch), config, metrics.csv (train/val per epoch), test_metrics_*.json, stdout.log.
  ftu32_flexdepth_nyu_random also has an fp16-eval JSON (same numbers, 0.2214).
- pretrain/pretrain_flexdepth_joint_<arm>/: encoder.pt (the fine-tune init), config, LeJEPA recipe, metrics, log.
- bestval_kitti/bv_<arm>_e<NNN>/: KITTI test of the best-val epochs (stage-1 and stage-2 best), with that epoch's weights
  (model_epochNNN.pt, 1-based = metrics.csv epoch NNN-1). Ranking unchanged: classic 0.1089 / dense 0.1170 / random 0.1246 (stage-1 best).
- bore_eval_public/: BoRe-Depth official weights re-evaluated with ImageNet input normalisation (14/12):
  NYU 0.1019 / 0.882, KITTI 0.0788 / 0.931 (median); for results/step2_public.
- queue_1112.sh, eval_bestval.sh: the lab scripts that produced them.
Not included: last.ckpt (240 MB each, optimizer state), per-epoch model_epoch*.pt (still on the lab, runs/).

## In this repository (15/12)
- Everything above except `bore_eval_public/` (copied to `results/step2_public/`) and the `bestval_kitti/*.pt` weights
  (36 MB): the 2 `encoder.pt` and 6 `model.pt` are here (46 MB). The best-val weights are on the lab (`runs/`) and in
  the lab archive `flexdepth_lejepa_2026-12-14.tar.gz`
  (SHA-256 `c89a97ca3070c1a47e9976d80959a506146ceb5fd65f41cc7b44a036415e8605`); their SHA-256 are in `weights_sha256.txt`.
- This round is a pilot, not one of the protocol's 36 fine-tunings: 30 epochs, batch 12, encoder unfrozen at lr 1e-4,
  `loss: photometric`, no `bn_lists`, NYU with no `val_list` (it predates the NYU raw-depth validation), last epoch kept.
  The pre-trainings (`pretrain/`) are the protocol's FlexDepth joint classic and dense runs.
- One seed: the gaps between arms (KITTI 0.110 / 0.119 / 0.126, NYU 0.198 / 0.214 / 0.222) have no error bar yet.
