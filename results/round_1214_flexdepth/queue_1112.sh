#!/usr/bin/env bash
# New LeJEPA round on FlexDepth-Nano (user, 10/12): pre-training without gradient clipping (repo 68041c6,
# configs/runs/pretrain_flexdepth_joint_<arm>.yaml), then the two fine-tunes of that arm with the original FlexDepth
# recipe (encoder unfrozen, fp32, BN re-estimated on the joint frames as in the config), then the test.
# The random arms (runs/ftu32_flexdepth_*_random) are kept: same protocol.
#   queue_1112.sh <gpu> <arm> <start-epoch-seconds>      arm = dense | classic
#   SMOKE=1 queue_1112.sh cpu <arm> 0                     tiny CPU run of the whole chain (no booking needed)
# Booking: GPUs 2 and 3, 11-15 Dec 2026. Everything fp32 (user 7/12: "rifai tutto in fp32").
set -uo pipefail
GPU="$1"; ARM="$2"; START="$3"
export BASE=/mnt/hhd3/masciarelli CPUS=5
cd "$BASE/Computer_Vision_Project"
log() { echo "$(date '+%F %T') [$GPU/$ARM] $*"; }

if [[ ${SMOKE:-0} == 1 ]]; then
    P="smk_"; PRE_X=(device=cpu epochs=1 warmup_epochs=0 max_steps_per_epoch=2 batch_size=4 num_workers=2 log_every=1)
    FT_X=(device=cpu epochs=1 stage2_epochs=1 stage2_teacher0_epoch=0 stage2_start_opt_epoch=1 max_steps_per_epoch=2
          batch_size=2 bn_recal_batches=2 num_workers=2 log_every=1 val_list=null)
    EV_X=(device=cpu)
else
    P=""; PRE_X=(); FT_X=(); EV_X=()
fi
PRE="${P}pretrain_flexdepth_joint_${ARM}"

job() {   # $1 = container/run name, $2 = success marker in stdout.log, rest = command
    local name="$1" marker="$2"; shift 2
    if podman container exists "$name"; then log "adopting running $name"
    elif ! scripts/alcor/run.sh "$GPU" "$name" "$@"; then log "$name: launch failed"; return 1; fi
    while podman container exists "$name"; do sleep 30; done
    [[ -z $marker ]] || grep -q "$marker" "$BASE/runs/$name/stdout.log"
}

now=$(date +%s)
if (( START > now )); then log "waiting until $(date -d @"$START" '+%F %T %Z')"; sleep $((START - now)); fi
if [[ $GPU != cpu ]]; then
    uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU")"
    while nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$uuid"; do
        log "GPU $GPU busy, waiting"; sleep 120; done
fi

# 1. pre-training (re-running resumes from last.ckpt)
if [[ -f $BASE/runs/$PRE/encoder.pt ]] && grep -q '\[done\]' "$BASE/runs/$PRE/stdout.log" 2>/dev/null; then
    log "$PRE already done"
else
    log "pretrain $PRE"
    if ! job "$PRE" '\[done\]' python3 main.py pretrain --config "configs/runs/pretrain_flexdepth_joint_${ARM}.yaml" \
            --set name="$PRE" precision=fp32 "${PRE_X[@]}"; then
        log "$PRE FAILED, see $BASE/runs/$PRE/stdout.log"; exit 1
    fi
    log "$PRE done:"; grep '^\[epoch\]' "$BASE/runs/$PRE/stdout.log" | tail -n 1 | cut -c1-200 | sed 's/^/    /'
fi

# 2. fine-tunes: KITTI first, then NYU
for ds in kitti nyu; do
    name="${P}ftu32_flexdepth_${ds}_${ARM}"; cfg="configs/runs/finetune_flexdepth_${ds}_photometric.yaml"
    ov=(name="$name" init=lejepa encoder_ckpt="/work/runs/$PRE/encoder.pt" freeze_encoder=false precision=fp32)
    [[ $ds == nyu ]] && test_list=splits/nyu_labeled_test.txt || test_list=splits/kitti_eigen_test.txt
    [[ ${SMOKE:-0} == 1 ]] && test_list="splits/smk_${ds}_test.txt"   # 4 images
    stem=$(basename "$test_list" .txt)
    if [[ -f $BASE/runs/$name/test_metrics_${stem}.json ]]; then log "$name already tested"; continue; fi
    log "train $name"
    if ! job "$name" '\[done\]' python3 main.py finetune --config "$cfg" --set "${ov[@]}" "${FT_X[@]}"; then
        log "$name FAILED or stopped, see $BASE/runs/$name/stdout.log"; continue
    fi
    log "evaluate $name on $test_list"
    job "eval_${name}" '' python3 main.py evaluate --config "$cfg" --set "${ov[@]}" "${EV_X[@]}" --test-list "$test_list"
    if [[ -f $BASE/runs/$name/test_metrics_${stem}.json ]]; then
        log "$name done:"; python3 -c "import json,sys; d=json.load(open(sys.argv[1]))
for k in ('median','scale_shift'): print('    %-11s abs_rel %.4f  d1 %.3f' % (k, d[k]['abs_rel'], d[k]['a1']))" \
            "$BASE/runs/$name/test_metrics_${stem}.json"
    else
        log "evaluate $name FAILED, see $BASE/runs/eval_${name}/stdout.log"
    fi
done
log "queue finished"
