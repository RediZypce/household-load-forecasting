#!/usr/bin/env bash
# Reproduce every result in the report, end to end (CPU only).
# Runs up to $JOBS trainings in parallel, 2 CPU threads each (about 1 hour on a 14-core laptop).
# Usage:  bash run_all.sh            (JOBS=7 by default)
set -euo pipefail
cd "$(dirname "$0")"
JOBS=${JOBS:-7}
mkdir -p logs

python src/download_data.py
python src/prepare_data.py

# Each line: <tag> <arguments for src/train.py>
cat > logs/jobs.txt <<'EOF'
naive_day        naive_day --save_preds
naive_week       naive_week --save_preds
linear           linear --save_preds
cnn              cnn --save_preds
lstm             lstm --save_preds
gru              gru --save_preds
transformer      transformer --save_preds
gru_w24          gru --window 24
gru_w72          gru --window 72
gru_w336         gru --window 336
tune_l1          gru --loss l1
tune_h128        gru --hidden 128
tune_lr3e-4      gru --lr 3e-4
tune_do03        gru --dropout 0.3
gru_final        gru --window 336 --loss l1 --epochs 20 --patience 4 --save_preds
gru_final_mse    gru --window 336 --epochs 20 --patience 4 --save_preds
cnn_s1           cnn --seed 1
cnn_s2           cnn --seed 2
lstm_s1          lstm --seed 1
lstm_s2          lstm --seed 2
gru_s1           gru --seed 1
gru_s2           gru --seed 2
transformer_s1   transformer --seed 1
transformer_s2   transformer --seed 2
gru_final_s1     gru --window 336 --loss l1 --epochs 20 --patience 4 --seed 1
gru_final_s2     gru --window 336 --loss l1 --epochs 20 --patience 4 --seed 2
EOF

# For each line: first word = tag, the rest = train.py arguments; log to logs/<tag>.log
xargs -P "$JOBS" -L 1 bash -c \
  'tag=$1; shift; python src/train.py "$@" --tag "$tag" > "logs/$tag.log" 2>&1 && tail -1 "logs/$tag.log"' \
  _ < logs/jobs.txt

python src/summarize.py        # tables in results/tables/
python src/make_figures.py     # figures in figures/
