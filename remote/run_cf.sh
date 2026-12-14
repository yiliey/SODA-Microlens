#!/bin/bash
# Continue SODA main (alternating) training from its best main checkpoint with SODA's own cf_loss switched on.
# usage: run_cf.sh <tag> <cf_loss_weight> <epochs> [extra args]
set -o pipefail
tag=$1; w=$2; ep=$3; shift 3
if ls -d /workspace/soda-project/SODA/ckpt/*_cf_${tag} >/dev/null 2>&1; then echo "cf_${tag} already started, skip"; exit 0; fi
source /venv/main/bin/activate
export SWANLAB_MODE=disabled
cd /workspace/soda-project/SODA
d=$(ls -d ckpt/*_ml_soda_title_s2025 | tail -1)
python train.py --emb_path data/soda_time/item_emb_title.parquet --inter_path data/soda_time \
  --token_model_path models/pretrained/ml_title_tune.pth --seed 2025 --constrained True \
  --loss dpo --kl_loss_weight 1e-4 --tau 0.01 --factor 100 \
  --init_token_ckpt $d/epoch75_token_ndcg@10_0.0100.pth --init_rec_ckpt $d/epoch75_rec_ndcg@10_0.0100.pth \
  --cf_loss_weight $w --union_train_start_epoch 0 --cf_loss_warmup_epoch 2 \
  --rec_warmup_epochs 1 --token_warmup_epochs 1 --epochs $ep --early_stop 1000 \
  --con_eval True --skip_finetune True --run_name cf_${tag} "$@" \
  2>&1 | tee ../logs/cf_${tag}.log
