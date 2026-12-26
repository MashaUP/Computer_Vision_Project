# FlexDepth-Nano in-domain, LeJEPA Classic

Update the ALCOR checkout with `git pull` and run the commands from the project root.
Set `GPU` to a booked GPU index and `DS` to `kitti` or `nyu`.
Use one sequence per domain. Wait for each training log to show `[done]` before launching
the next command. The lab launcher starts detached containers.

```bash
DIR=/work/project/experiments/flexdepth_indomain
PRE=pretrain_flexdepth_${DS}_classic
FT=ftu32_flexdepth_${DS}_classic_indomain
case "$DS" in
  kitti) TEST=splits/kitti_eigen_test.txt ;;
  nyu) TEST=splits/nyu_labeled_test.txt ;;
  *) exit 1 ;;
esac
```

## Pre-training

```bash
scripts/alcor/run.sh "$GPU" "$PRE" env PYTHONPATH=/work/project python3 "$DIR/train.py" "$DIR/$PRE.yaml"
```

The joint pilot recorded 856 batches per epoch. Each in-domain run uses 50 epochs with
856 batches of 64 frames, including 10 warm-up epochs. The sampler cycles through shuffled
passes over the selected domain to reach 42,800 updates. Each batch contains one domain.
KITTI uses a random 4:3 crop before resizing to 288 × 384. NYU uses the full rectified frame.
Check the log for the expected domain, 856 batches per epoch and a final step of 42,800.

## Fine-tuning

```bash
scripts/alcor/run.sh "$GPU" "$FT" env PYTHONPATH=/work/project python3 "$DIR/train.py" "$DIR/$FT.yaml"
```

The run loads the matching encoder and recalibrates BatchNorm on 200 batches of 12 frames
from the same domain using the pre-training geometry. The unfrozen photometric fine-tuning
uses the pilot settings, including fp32, seed 0, 30 + 20 epochs, KITTI validation and the
last checkpoint. NYU follows the pilot with no validation list.

## Test

```bash
scripts/alcor/run.sh "$GPU" "eval_$FT" python3 main.py evaluate --config "$DIR/$FT.yaml" --test-list "$TEST"
```

Read the median-aligned metrics in `$BASE/runs/$FT/test_metrics_*.json`. The joint pilot
used both domains for BatchNorm, so the comparison includes the effect of this change.
