#!/bin/bash
# Final-checkpoint version: direction-A eval + candidate dump (with SASRec / hybrid channels) + LightGBM.
# usage: run_ml_rank2.sh <name> <emb> [model args]; uses the best FINETUNE checkpoint of the tuning run
set -o pipefail
name=$1; emb=$2; shift 2
source /venv/main/bin/activate
export SWANLAB_MODE=disabled
cd /workspace/soda-project/SODA
d=$(ls -d ckpt/*_ml_${name}_s2025 | tail -1)
ep=$(ls $d | grep -E "^finetune_epoch[0-9]+_rec" | sed -E "s/finetune_epoch([0-9]+)_.*/\1/" | sort -n | tail -1)
tok=$(ls $d/finetune_epoch${ep}_token_*.pth); rec=$(ls $d/finetune_epoch${ep}_rec_*.pth)
echo "using $tok $rec"
tag=ml_${name}_ft${ep}
common="--emb_path data/soda_time/item_emb_$emb.parquet --inter_path data/soda_time --token_model_path models/pretrained/ml_${emb}_tune.pth --seed 2025 --constrained True --finetune_token_ckpt $tok --finetune_rec_ckpt $rec --pairs_csv data/pairs.csv"
python eval_dirA.py $common --dirA_out ../results/dirA_${tag}.json "$@" 2>&1 | tee ../logs/dirA_${tag}.log
python dump_candidates.py $common --cand_out ../results/cands2_${tag} \
  --extra_cands sasrec:../results/bl_sasrec_time,hybrid:../results/bl_hybrid_time "$@" 2>&1 | tee ../logs/dump2_${tag}.log
python ../scripts/ranker_lgbm.py --cand_dir ../results/cands2_${tag} --out ../results/ranker2_${tag}.json 2>&1 | tee ../logs/ranker2_${tag}.log
python ../scripts/bootstrap_ci.py ../results/ranker2_${tag}_ranks.npz --ref full 2>&1 | tee ../logs/ci2_${tag}.log
