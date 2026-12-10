#!/bin/bash
# Tuning run (train -> early stop on valid -> finetune). usage: run_ml_tune.sh <name> <emb> <seed> [extra args]
# e.g. run_ml_tune.sh tiger_title title 2025 --no_alter True --kl_loss_weight 0
name=$1; emb=$2; seed=$3; shift 3
source /venv/main/bin/activate
export SWANLAB_MODE=offline
cd /workspace/soda-project/SODA
python train.py --emb_path data/soda_time/item_emb_$emb.parquet --inter_path data/soda_time \
  --token_model_path models/pretrained/ml_${emb}_tune.pth --seed $seed --constrained True \
  --run_name ml_${name}_s${seed} --eval_dump_dir ../results/ml_${name}_s${seed}_tune "$@" 2>&1 | tee ../logs/ml_${name}_s${seed}_tune.log
