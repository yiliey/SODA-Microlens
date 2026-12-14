#!/bin/bash
# Contrastive finetune from SODA's best tuning checkpoint.
# usage: run_con.sh <tag> <con_weight> <epochs> [extra args]
set -o pipefail
tag=$1; w=$2; ep=$3; shift 3
# skip if this run already started elsewhere (avoids duplicate queued runs)
if ls -d /workspace/soda-project/SODA/ckpt/*_con_${tag} >/dev/null 2>&1; then echo "con_${tag} already started, skip"; exit 0; fi
source /venv/main/bin/activate
export SWANLAB_MODE=disabled
cd /workspace/soda-project/SODA
d=$(ls -d ckpt/*_ml_soda_title_s2025 | tail -1)
tok=$(ls $d/finetune_epoch114_token_*.pth); rec=$(ls $d/finetune_epoch114_rec_*.pth)
python finetune.py --emb_path data/soda_time/item_emb_title.parquet --inter_path data/soda_time \
  --token_model_path models/pretrained/ml_title_tune.pth --seed 2025 --constrained True \
  --finetune_token_ckpt $tok --finetune_rec_ckpt $rec \
  --con_weight $w --con_eval True --epochs $ep --finetune_early_stop 10 --run_name con_${tag} "$@" \
  2>&1 | tee ../logs/con_${tag}.log
