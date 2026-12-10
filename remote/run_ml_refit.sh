#!/bin/bash
# Refit on train+valid with fixed epochs, test once.
# usage: run_ml_refit.sh <name> <emb> <seed> <main_epochs> <finetune_epochs> [extra args]
#   main_epochs = (best main ckpt epoch index) + 1; finetune_epochs = (best finetune ckpt epoch index) + 1
name=$1; emb=$2; seed=$3; me=$4; fe=$5; shift 5
source /venv/main/bin/activate
export SWANLAB_MODE=offline
cd /workspace/soda-project/SODA
python train.py --emb_path data/soda_time_refit/item_emb_$emb.parquet --inter_path data/soda_time_refit \
  --token_model_path models/pretrained/ml_${emb}_refit.pth --seed $seed --constrained True \
  --fixed_epochs $me --fixed_finetune_epochs $fe \
  --run_name ml_${name}_s${seed}_refit --eval_dump_dir ../results/ml_${name}_s${seed}_refit "$@" 2>&1 | tee ../logs/ml_${name}_s${seed}_refit.log
