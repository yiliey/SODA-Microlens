#!/bin/bash
# Extra seed for the multimodal item head: same recipe as con_mmhead_k0 (seed 2025), then system eval at epoch 12.
# usage: run_mm_seed.sh <seed>
seed=$1
cd /workspace/soda-project
source /venv/main/bin/activate; export SWANLAB_MODE=disabled
export EMB=data/soda_time/item_emb_titleimg.parquet TOK=models/pretrained/ml_titleimg_tune.pth
cd SODA
d=ckpt/mm_soda_titleimg; tok=$(ls $d/finetune_epoch4_token_*.pth); rec=$(ls $d/finetune_epoch4_rec_*.pth)
python finetune.py --emb_path $EMB --inter_path data/soda_time --token_model_path $TOK --seed $seed --constrained True \
  --finetune_token_ckpt $tok --finetune_rec_ckpt $rec --con_weight 1.0 --con_eval True --epochs 15 \
  --finetune_early_stop 1000 --rec_warmup_epochs 1 --item_head True --con_hard_k 0 --run_name con_mmhead_k0_s$seed \
  > ../logs/con_mmhead_k0_s$seed.log 2>&1 || { echo "SEED${seed}_TRAIN_FAIL" >> ../logs/mm_seed_status.log; exit 1; }
h=$(ls -d ckpt/*_con_mmhead_k0_s$seed | tail -1)
bash ../run_rank_ckpt.sh mm_head_s$seed $h/conft_token.pth $h/conft_epoch12_rec.pth \
  sasrec:../results/bl_sasrec_time,hybrid:../results/bl_hybrid_time
echo "SEED${seed}_DONE" >> ../logs/mm_seed_status.log
