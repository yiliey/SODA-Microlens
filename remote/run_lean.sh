#!/bin/bash
# Re-run every ranking-stage result on the 5-channel production configuration (--lean), CPU only.
# Layout on the host: /workspace/lean/{results/cands_<sys>, scripts, data, out, logs}
cd /workspace/lean
PY=/venv/main/bin/python
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10
st() { echo "$(date +%H:%M) $*" >> logs/status.log; }
rk() { $PY scripts/ranker_lgbm.py --cand_dir results/cands_$1 --out out/ranker_$1_5ch.json --threads 10 --lean "${@:2}" \
         > logs/ranker_$1_5ch.log 2>&1 && st RANK_DONE $1 || st RANK_FAIL $1; }
rk base_title --ablations full,no_gen,no_user,no_seq &
rk head_title --ablations full,no_gen,no_user,no_seq &
rk mm_head --ablations all --delays 1,6,24,inf &
wait
for s in base_title head_title mm_head; do
  $PY scripts/bootstrap_ci.py out/ranker_${s}_5ch_ranks.npz --ref full > logs/ci_${s}_5ch.log 2>&1
done
$PY scripts/analyze_business.py --data data --out out/business_5ch.json \
  base_title=out/ranker_base_title_5ch_top.npz head_title=out/ranker_head_title_5ch_top.npz \
  mm_head=out/ranker_mm_head_5ch_top.npz > logs/business_5ch.log 2>&1 && st BUSINESS_DONE || st BUSINESS_FAIL
# timing: lean vs 8-channel LightGBM scoring, each run alone on the box
$PY scripts/ranker_lgbm.py --cand_dir results/cands_mm_head --out out/ranker_mm_head_5ch_timing.json --threads 10 --lean \
  --ablations full > logs/ranker_mm_head_5ch_timing.log 2>&1 && st TIMINGLEAN_DONE || st TIMINGLEAN_FAIL
# 8-channel timing reference: out/ranker_mm_head_8ch_timing.json from the 12-20 run (same machine, run alone)
st ALL_DONE
