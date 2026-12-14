#!/bin/bash
# Full retrain with title+image item features: tokenizer -> SODA (same settings as ml_soda_title_s2025).
source /venv/main/bin/activate
cd /workspace/soda-project/SODA
python ../scripts/pretrain_rqvae.py --emb_path data/soda_time/item_emb_titleimg.parquet --out models/pretrained/ml_titleimg_tune.pth \
  --item_text data/soda_time/item_text.parquet --mask_col in_train > ../logs/ml_rqvae_titleimg_tune.log 2>&1 || { echo TOKENIZER_FAIL >> ../logs/mm_status.log; exit 1; }
echo TOKENIZER_DONE >> ../logs/mm_status.log
bash ../run_ml_tune.sh soda_titleimg titleimg 2025
echo SODA_EXIT=$? >> ../logs/mm_status.log
