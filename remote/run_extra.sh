#!/bin/bash
# Business metrics, onboarding-delay experiment, latency budget and serving demo for three systems:
#   base_title (SODA, title), head_title (+ item head, title), mm_head (+ item head, title + cover image).
# Order: GPU candidate dumps (parallel) -> CPU rankers (parallel) -> analysis -> latency / serving (alone,
# so timings are not disturbed). Status lines go to logs/extra_status.log.
set -o pipefail
R=/workspace/soda-project
source /venv/main/bin/activate; export SWANLAB_MODE=disabled
# containers often expose all host cores (e.g. 255) but enforce a ~30-core quota: without a cap, three torch
# processes each start 255 threads and the GPU starves. 3 parallel jobs x 8 threads fits the quota.
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $R/SODA
st() { echo "$(date +%H:%M) $*" >> $R/logs/extra_status.log; }

test -f data/soda_time/item_emb_titleimg.parquet || python $R/scripts/build_mm_features.py --feat_dir /workspace/mm/feats --data data/soda_time > $R/logs/build_mm.log 2>&1 \
  || { st BUILD_FAIL; exit 1; }
st BUILD_DONE

declare -A EMB=([base_title]=item_emb_title [head_title]=item_emb_title [mm_head]=item_emb_titleimg)
declare -A TOKM=([base_title]=ml_title_tune [head_title]=ml_title_tune [mm_head]=ml_titleimg_tune)
declare -A CK=([base_title]="ckpt/base_title/tok.pth ckpt/base_title/rec.pth"
               [head_title]="ckpt/con_head_k0/conft_token.pth ckpt/con_head_k0/conft_epoch12_rec.pth"
               [mm_head]="ckpt/mm_head_k0/conft_token.pth ckpt/mm_head_k0/conft_epoch12_rec.pth")
args_for() {  # tag -> common SODA args
  set -- $1 ${CK[$1]}
  echo "--emb_path data/soda_time/${EMB[$1]}.parquet --inter_path data/soda_time --token_model_path models/pretrained/${TOKM[$1]}.pth --seed 2025 --constrained True --finetune_token_ckpt $2 --finetune_rec_ckpt $3 --pairs_csv data/pairs.csv"
}

for t in base_title head_title mm_head; do
  ( python dump_candidates.py $(args_for $t) --cand_out ../results/cands_$t \
      --extra_cands sasrec:../results/bl_sasrec_time,hybrid:../results/bl_hybrid_time > ../logs/dump_$t.log 2>&1 \
    && st DUMP_DONE $t || st DUMP_FAIL $t ) &
done
wait

rk() { python ../scripts/ranker_lgbm.py --cand_dir ../results/cands_$1 --out ../results/ranker_$1.json --threads 10 "${@:2}" \
         > ../logs/ranker_$1.log 2>&1 && st RANK_DONE $1 || st RANK_FAIL $1; }
rk base_title --ablations full & rk head_title --ablations full &
rk mm_head --ablations full,no_user,no_gen --delays 1,6,24,inf &
wait
python ../scripts/bootstrap_ci.py ../results/ranker_mm_head_ranks.npz --ref full > ../logs/ci_mm_head_delay.log 2>&1
python ../scripts/analyze_business.py --data data/soda_time --out ../results/business.json \
  base_title=../results/ranker_base_title_top.npz head_title=../results/ranker_head_title_top.npz \
  mm_head=../results/ranker_mm_head_top.npz > ../logs/business.log 2>&1 && st BUSINESS_DONE || st BUSINESS_FAIL

python latency_breakdown.py $(args_for mm_head) --lat_out ../results/latency_breakdown_mm_head.json \
  --lgb_model ../results/ranker_mm_head_full.lgb --cand_npz ../results/cands_mm_head/test.npz > ../logs/latency_breakdown.log 2>&1 \
  && st LATENCY_DONE || st LATENCY_FAIL
python serving_demo.py $(args_for mm_head) --serve_out ../results/serving_demo_mm_head.json > ../logs/serving_demo.log 2>&1 \
  && st SERVING_DONE || st SERVING_FAIL
st ALL_DONE
