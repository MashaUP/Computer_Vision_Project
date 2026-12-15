#!/usr/bin/env bash
# Test (KITTI Eigen benchmark) of the best-val fine-tune epochs, on a booked GPU.
# Results go to runs/bv_<arm>_e<NNN>/test_metrics_kitti_eigen_test.json; the runs' own results are untouched.
# model_epochNNN.pt is 1-based (NNN epochs done) = metrics.csv epoch NNN-1.
GPU=${1:-2}
BASE=/mnt/hhd3/masciarelli
cd $BASE/Computer_Vision_Project || exit 1
cfg=configs/runs/finetune_flexdepth_kitti_photometric.yaml
for spec in random:020 random:036 dense:010 dense:039 classic:012 classic:039; do
    arm=${spec%%:*}; ep=${spec##*:}; name=bv_${arm}_e${ep}
    [[ -f $BASE/runs/$name/test_metrics_kitti_eigen_test.json ]] && { echo "$name done already"; continue; }
    if [[ $arm == random ]]; then ov=(init=random encoder_ckpt=null); else ov=(init=lejepa encoder_ckpt=/work/runs/pretrain_flexdepth_joint_$arm/encoder.pt); fi
    echo "$(date -u '+%F %T') $name"
    scripts/alcor/run.sh "$GPU" "$name" python3 main.py evaluate --config $cfg \
        --set name=$name "${ov[@]}" freeze_encoder=false precision=fp32 \
        --weights /work/runs/ftu32_flexdepth_kitti_$arm/model_epoch$ep.pt --test-list splits/kitti_eigen_test.txt || exit 1
    podman wait "$name" >/dev/null 2>&1
    sleep 5
done
echo "$(date -u '+%F %T') all done"
