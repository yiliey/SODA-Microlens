#!/bin/bash
# MicroLens paper protocol (leave-one-out) for TIGER / SODA. usage: run_loo.sh <wait_pattern> <name> <seed> [model args]
# waits until no process matches <wait_pattern> (frees ~8 GB), builds the LOO tokenizer once, then trains.
set -o pipefail
pat=$1; name=$2; seed=$3; shift 3
cd /workspace/soda-project; source /venv/main/bin/activate
export SWANLAB_MODE=offline
while pgrep -f "$pat" > /dev/null; do sleep 120; done
cd SODA
cp -n data/soda_time/item_emb_title.parquet data/soda_loo/        # item ids are identical in both splits
# build the LOO tokenizer once; the .done marker is written only after training finishes
# (pretrain_rqvae.py overwrites the .pth during training, so the .pth existing is not enough)
if mkdir /tmp/loo_tok.lock 2>/dev/null && [ ! -f models/pretrained/ml_title_loo.done ]; then
  python ../scripts/pretrain_rqvae.py --emb_path data/soda_loo/item_emb_title.parquet --out models/pretrained/ml_title_loo.pth \
    --item_text data/soda_loo/item_text.parquet --mask_col in_train 2>&1 | tee ../logs/ml_rqvae_title_loo.log \
    && touch models/pretrained/ml_title_loo.done
fi
while [ ! -f models/pretrained/ml_title_loo.done ]; do sleep 60; done
python train.py --emb_path data/soda_loo/item_emb_title.parquet --inter_path data/soda_loo \
  --token_model_path models/pretrained/ml_title_loo.pth --seed $seed --constrained True \
  --run_name loo_${name}_s${seed} --eval_dump_dir ../results/loo_${name}_s${seed} "$@" 2>&1 | tee ../logs/loo_${name}_s${seed}.log
