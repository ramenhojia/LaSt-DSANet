#!/usr/bin/env bash
# Experiment 1 end-to-end.  Usage:
#   bash run_exp1.sh                 # everything (features -> lists -> tests -> 5 groups x seeds -> summary)
#   STAGES="train" EXPS="baseline exp1_classification_fixed" SEEDS="234 235" bash run_exp1.sh
set -euo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate last-vit
export PYTHONWARNINGS="ignore::UserWarning,ignore::DeprecationWarning"

STAGES=${STAGES:-"extract lists diagnostics tests train summary"}
EXPS=${EXPS:-"baseline exp1_classification_fixed exp1_detection_fixed exp1_classification_learnable exp1_detection_learnable"}
SEEDS=${SEEDS:-$(python -c "import yaml;print(*yaml.safe_load(open('configs/baseline.yaml'))['training']['seeds'])")}
PARALLEL=${PARALLEL:-2}   # >2 concurrent runs crashed this RTX 4090 before (Xid 109)
mkdir -p logs

has() { [[ " $STAGES " == *" $1 "* ]]; }

if has extract; then
  python scripts/extract_features.py 2>&1 | tee logs/extract_features.log
fi
if has lists; then
  python scripts/make_lists.py --split sit 2>&1 | tee logs/make_lists.log
fi
if has diagnostics; then
  python scripts/feature_diagnostics.py --alpha 0.05 0.1 0.2 0.5 1.0 > logs/feature_diagnostics.log
fi
if has tests; then
  python -m pytest tests -q -p no:cacheprovider 2>&1 | tee logs/tests.log
fi
if has train; then
  run_one() {
    local g=$1 s=$2
    if [[ -f results/$g/seed$s.json ]]; then echo "skip $g seed$s"; return; fi
    python scripts/train_exp1.py --config configs/$g.yaml --seed $s > logs/train_${g}_seed$s.log 2>&1
    python scripts/evaluate_exp1.py --config configs/$g.yaml --seed $s --save-scores >> logs/train_${g}_seed$s.log 2>&1
    tail -1 logs/train_${g}_seed$s.log
  }
  export -f run_one
  for s in $SEEDS; do for g in $EXPS; do echo "$g $s"; done; done \
    | xargs -P "$PARALLEL" -L 1 bash -c 'run_one "$0" "$1"'
fi
if has summary; then
  python scripts/summarize_exp1.py
fi
