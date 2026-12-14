#!/bin/bash
# Candidate dump + LightGBM + bootstrap CI for any checkpoint pair.
# usage: run_rank_ckpt.sh <tag> <token_ckpt> <rec_ckpt> <extra_cands spec>
set -o pipefail
tag=$1; tok=$2; rec=$3; extras=$4
source /venv/main/bin/activate
export SWANLAB_MODE=disabled
cd /workspace/soda-project/SODA
ls "$tok" "$rec" || exit 1
common="--emb_path ${EMB:-data/soda_time/item_emb_title.parquet} --inter_path data/soda_time --token_model_path ${TOK:-models/pretrained/ml_title_tune.pth} --seed 2025 --constrained True --finetune_token_ckpt $tok --finetune_rec_ckpt $rec --pairs_csv data/pairs.csv"
python dump_candidates.py $common --cand_out ../results/cands_${tag} --extra_cands "$extras" 2>&1 | tee ../logs/dump_${tag}.log
python ../scripts/ranker_lgbm.py --cand_dir ../results/cands_${tag} --out ../results/ranker_${tag}.json 2>&1 | tee ../logs/ranker_${tag}.log
python ../scripts/bootstrap_ci.py ../results/ranker_${tag}_ranks.npz --ref full 2>&1 | tee ../logs/ci_${tag}.log
echo "ALL DONE ${tag}"
