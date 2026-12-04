#!/bin/bash
# Submit a training, resume or evaluation job to a GPU node.
# All arguments go to `python -m src.train` (see src/train/cli.py):
#   scripts/msi/submit_train.sh train --config configs/mlp_baseline.json
#   scripts/msi/submit_train.sh resume runs/mlp_baseline
#   scripts/msi/submit_train.sh evaluate runs/mlp_baseline --part test
# Resources come from config.sh and can be overridden from the environment:
# train and resume use TRAIN_PARTITION, TRAIN_GRES, TRAIN_TIME, TRAIN_MEM,
# TRAIN_CPUS (one A100, 14 h); evaluate, analyze, wss and paraview use the EVAL_* ones (one A100, 30 min).
# Every job emails MAIL_USER when it starts, ends or fails (MAIL_TYPE). E.g.
#   TRAIN_TIME=02:00:00 scripts/msi/submit_train.sh train ...
#   EVAL_TIME=01:00:00 scripts/msi/submit_train.sh evaluate runs/linearno --part val
# Runs are written to runs/<name>/ in this checkout; logs to logs/slurm/.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$REPO_DIR/scripts/msi/config.sh"
if [[ $# -eq 0 ]]; then
    echo "usage: $0 train|resume|evaluate|analyze|wss|paraview [args...]" >&2
    exit 2
fi
if [[ "$1" == "evaluate" || "$1" == "analyze" || "$1" == "wss" || "$1" == "paraview" ]]; then
    PARTITION=$EVAL_PARTITION GRES=$EVAL_GRES TIME=$EVAL_TIME MEM=$EVAL_MEM CPUS=$EVAL_CPUS
else
    PARTITION=$TRAIN_PARTITION GRES=$TRAIN_GRES TIME=$TRAIN_TIME MEM=$TRAIN_MEM CPUS=$TRAIN_CPUS
fi
mkdir -p "$REPO_DIR/logs/slurm"
sbatch \
    --account="$SLURM_ACCOUNT" \
    --partition="$PARTITION" \
    --gres="$GRES" \
    --time="$TIME" \
    --mem="$MEM" \
    --cpus-per-task="$CPUS" \
    --mail-user="$MAIL_USER" \
    --mail-type="$MAIL_TYPE" \
    --job-name="aneug-$1" \
    --output="$REPO_DIR/logs/slurm/%x-%j.out" \
    --export=ALL,REPO_DIR="$REPO_DIR" \
    "$REPO_DIR/scripts/msi/train.sbatch" "$@"
