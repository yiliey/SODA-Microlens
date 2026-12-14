#!/bin/bash
# After SODA(title+img) finishes: (1) system eval of SODA alone, (2) item-head finetune (same recipe as con_head_k0:
# k0, 15 epochs, rec_warmup 1, item_head_lr 1e-3), (3) system eval of the item head at epoch 12 (same rule as before).
cd /workspace/soda-project
until grep -q SODA_EXIT logs/mm_status.log 2>/dev/null; do sleep 120; done
source /venv/main/bin/activate; export SWANLAB_MODE=disabled
export EMB=data/soda_time/item_emb_titleimg.parquet TOK=models/pretrained/ml_titleimg_tune.pth
cd SODA
d=$(ls -d ckpt/*_ml_soda_titleimg_s2025 | tail -1)
best=$(ls $d | grep '^finetune_epoch.*_rec_' | sed -E 's/.*ndcg@10_([0-9.]+)\.pth/\1 &/' | sort -g | tail -1 | cut -d' ' -f2)
tok=$d/${best/_rec_/_token_}; rec=$d/$best
echo "best SODA ckpt: $rec" | tee -a ../logs/mm_status.log
E2=sasrec:../results/bl_sasrec_time,hybrid:../results/bl_hybrid_time
bash ../run_rank_ckpt.sh mm_base $tok $rec $E2; echo MM_BASE_DONE >> ../logs/mm_status.log
python finetune.py --emb_path $EMB --inter_path data/soda_time --token_model_path $TOK --seed 2025 --constrained True \
  --finetune_token_ckpt $tok --finetune_rec_ckpt $rec --con_weight 1.0 --con_eval True --epochs 15 \
  --finetune_early_stop 1000 --rec_warmup_epochs 1 --item_head True --con_hard_k 0 --run_name con_mmhead_k0 \
  > ../logs/con_mmhead_k0.log 2>&1 || { echo MM_HEAD_FAIL >> ../logs/mm_status.log; exit 1; }
h=$(ls -d ckpt/*_con_mmhead_k0 | tail -1)
bash ../run_rank_ckpt.sh mm_head $h/conft_token.pth $h/conft_epoch12_rec.pth $E2
echo MM_ALL_DONE >> ../logs/mm_status.log
