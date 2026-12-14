#!/bin/bash
# Evaluate a contrastive (item-head) checkpoint end to end: direction-A/global user retrieval on valid+test,
# candidate dump with SASRec / hybrid channels, LightGBM ranker, bootstrap CIs.
# usage: run_con_rank.sh <run_tag> <epoch>      e.g. run_con_rank.sh head_k0 9
set -o pipefail
run=$1; ep=$2
source /venv/main/bin/activate
export SWANLAB_MODE=disabled
cd /workspace/soda-project/SODA
d=$(ls -d ckpt/*_con_${run} | tail -1)
tok=$d/conft_token.pth; rec=$d/conft_epoch${ep}_rec.pth
ls $tok $rec || exit 1
tag=ml_con_${run}_ep${ep}
common="--emb_path data/soda_time/item_emb_title.parquet --inter_path data/soda_time --token_model_path models/pretrained/ml_title_tune.pth --seed 2025 --constrained True --finetune_token_ckpt $tok --finetune_rec_ckpt $rec --pairs_csv data/pairs.csv"
python eval_dirA.py $common --dirA_out ../results/dirA_${tag}.json 2>&1 | tee ../logs/dirA_${tag}.log
python dump_candidates.py $common --cand_out ../results/cands2_${tag} \
  --extra_cands sasrec:../results/bl_sasrec_time,hybrid:../results/bl_hybrid_time 2>&1 | tee ../logs/dump2_${tag}.log
python ../scripts/ranker_lgbm.py --cand_dir ../results/cands2_${tag} --out ../results/ranker2_${tag}.json 2>&1 | tee ../logs/ranker2_${tag}.log
python ../scripts/bootstrap_ci.py ../results/ranker2_${tag}_ranks.npz --ref full 2>&1 | tee ../logs/ci2_${tag}.log
echo "ALL DONE ${tag}"
