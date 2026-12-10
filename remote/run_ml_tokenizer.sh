#!/bin/bash
# usage: run_ml_tokenizer.sh <emb_name>    e.g. title
# 1) embeds titles once into data/soda_time/item_emb_<emb>.parquet (shared by the refit dir)
# 2) trains RQ-VAE on training-period items only, twice: for tuning (in_train) and for refit (in_train_refit)
set -e
emb=$1
source /venv/main/bin/activate
cd /workspace/soda-project/SODA
if [ "$emb" = "title" ] && [ ! -f data/soda_time/item_emb_title.parquet ]; then
  python ../scripts/embed_text.py data/soda_time --out item_emb_title.parquet 2>&1 | tee ../logs/ml_embed_title.log
fi
cp -n data/soda_time/item_emb_$emb.parquet data/soda_time_refit/ || true
python ../scripts/pretrain_rqvae.py --emb_path data/soda_time/item_emb_$emb.parquet --out models/pretrained/ml_${emb}_tune.pth \
  --item_text data/soda_time/item_text.parquet --mask_col in_train 2>&1 | tee ../logs/ml_rqvae_${emb}_tune.log
python ../scripts/pretrain_rqvae.py --emb_path data/soda_time/item_emb_$emb.parquet --out models/pretrained/ml_${emb}_refit.pth \
  --item_text data/soda_time/item_text.parquet --mask_col in_train_refit 2>&1 | tee ../logs/ml_rqvae_${emb}_refit.log
