#!/usr/bin/env bash
# Reference only: the ORIGINAL DSANet protocol (dsanet/mvs1_train.py unmodified, test-AP1 selection),
# 10 seeds on the sit split, then scripts/evaluate_orig_protocol.py.  Usage: bash run_orig_protocol.sh
set -euo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate last-vit
export PYTHONWARNINGS="ignore::UserWarning,ignore::DeprecationWarning"
export MPLBACKEND=Agg   # mvs1_test.py saves per-video plots to ./results -> cwd = the seed's checkpoint dir
SEEDS=${SEEDS:-"234 235 236 237 238 239 240 241 242 243"}
PARALLEL=${PARALLEL:-2}   # >2 concurrent runs crashed this RTX 4090 before (Xid 109)
ROOTDIR=$PWD
mkdir -p logs
run_one() {
  local s=$1 d=$ROOTDIR/checkpoints/orig_protocol/seed$1
  if [[ -f $d/model.pth ]]; then echo "skip seed$s"; return; fi
  mkdir -p "$d"
  (cd "$d" && python "$ROOTDIR/dsanet/mvs1_train.py" --seed "$s" --model-path "$d/model.pth" --checkpoint-path "$d/checkpoint.pth" \
     --train-list "$ROOTDIR/lists/sit_trainall.csv" --test-list "$ROOTDIR/lists/sit_test.csv" \
     --gt-path "$ROOTDIR/lists/gt_sit_test.npy" --gt-segment-path "$ROOTDIR/lists/gt_segment_sit_test.npy" \
     --gt-label-path "$ROOTDIR/lists/gt_label_sit_test.npy" --max-epoch 10) > "$ROOTDIR/logs/orig_protocol_seed$s.log" 2>&1 \
     || echo "seed$s exited non-zero (crash?)" >> "$ROOTDIR/logs/orig_protocol_seed$s.log"
  echo "done seed$s: $(grep -c 'average MAP' "$ROOTDIR/logs/orig_protocol_seed$s.log") epochs evaluated"
}
export -f run_one
export ROOTDIR
# seed 235 (the original seed) first and alone, evaluated right away; then the other seeds.
if [[ " $SEEDS " == *" 235 "* ]]; then
  run_one 235
  python scripts/evaluate_orig_protocol.py --seeds 235 > logs/evaluate_orig_protocol_seed235.log 2>&1 || echo "EVAL FAILED" >> logs/evaluate_orig_protocol_seed235.log
fi
for s in $SEEDS; do [[ $s == 235 ]] || echo "$s"; done | xargs -P "$PARALLEL" -L 1 bash -c 'run_one "$0"'
python scripts/evaluate_orig_protocol.py 2>&1 | tee logs/evaluate_orig_protocol.log
