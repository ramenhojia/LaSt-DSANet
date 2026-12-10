#!/usr/bin/env bash
# Experiment 1 under the ORIGINAL DSANet protocol (configs/sp_*.yaml, scripts/make_sp_configs.py):
# test-AP1 checkpoint selection + reload-best each epoch, 10 epochs, seed 235 only.
# Usage: bash run_sp.sh            (PARALLEL=2 by default)
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate last-vit
export PYTHONWARNINGS="ignore::UserWarning,ignore::DeprecationWarning"
SEED=${SEED:-235}
PARALLEL=${PARALLEL:-2}
CONFIGS=${CONFIGS:-"sp_exp1_both_fixed sp_baseline sp_exp1_classification_fixed sp_exp1_detection_fixed"}
mkdir -p logs
run_one() {
  local c=$1
  if [[ -f results/$c/seed$SEED.json ]]; then echo "skip $c"; return; fi
  python scripts/train_exp1.py --config configs/$c.yaml --seed "$SEED" > logs/${c}_seed$SEED.log 2>&1 \
    && python scripts/evaluate_exp1.py --config configs/$c.yaml --seed "$SEED" --save-scores >> logs/${c}_seed$SEED.log 2>&1 \
    && echo "done $c" || echo "FAILED $c"
}
export -f run_one
export SEED
echo $CONFIGS | tr ' ' '\n' | xargs -P "$PARALLEL" -I{} bash -c 'run_one {}'
