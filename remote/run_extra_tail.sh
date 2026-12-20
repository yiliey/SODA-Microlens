#!/bin/bash
# Second half of run_extra.sh (used after base/head rankers finished): mm_head ranker with the onboarding-delay
# experiment, bootstrap CIs, business analysis, latency breakdown, serving demo.
set -o pipefail
R=/workspace/soda-project
source /venv/main/bin/activate; export SWANLAB_MODE=disabled
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $R/SODA
st() { echo "$(date +%H:%M) $*" >> $R/logs/extra_status.log; }
A="--emb_path data/soda_time/item_emb_titleimg.parquet --inter_path data/soda_time --token_model_path models/pretrained/ml_titleimg_tune.pth --seed 2025 --constrained True --finetune_token_ckpt ckpt/mm_head_k0/conft_token.pth --finetune_rec_ckpt ckpt/mm_head_k0/conft_epoch12_rec.pth --pairs_csv data/pairs.csv"

python ../scripts/ranker_lgbm.py --cand_dir ../results/cands_mm_head --out ../results/ranker_mm_head.json --threads 24 \
  --ablations full,no_user,no_gen --delays 1,6,24,inf > ../logs/ranker_mm_head.log 2>&1 && st RANK_DONE mm_head || { st RANK_FAIL mm_head; exit 1; }
python ../scripts/bootstrap_ci.py ../results/ranker_mm_head_ranks.npz --ref full > ../logs/ci_mm_head_delay.log 2>&1
python ../scripts/analyze_business.py --data data/soda_time --out ../results/business.json \
  base_title=../results/ranker_base_title_top.npz head_title=../results/ranker_head_title_top.npz \
  mm_head=../results/ranker_mm_head_top.npz > ../logs/business.log 2>&1 && st BUSINESS_DONE || st BUSINESS_FAIL
python latency_breakdown.py $A --lat_out ../results/latency_breakdown_mm_head.json \
  --lgb_model ../results/ranker_mm_head_full.lgb --cand_npz ../results/cands_mm_head/test.npz > ../logs/latency_breakdown.log 2>&1 \
  && st LATENCY_DONE || st LATENCY_FAIL
python serving_demo.py $A --serve_out ../results/serving_demo_mm_head.json > ../logs/serving_demo.log 2>&1 \
  && st SERVING_DONE || st SERVING_FAIL
st ALL_DONE
