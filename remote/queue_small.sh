#!/bin/bash
# Small-GPU lane (~1.5 GB each): extra baselines and seeds, run one after another.
cd /workspace/soda-project; source /venv/main/bin/activate
B="python scripts/baselines_seq.py"
run() { name=$1; shift; [ -f results/$name/result.json ] && return; $B --out results/$name "$@" 2>&1 | tee logs/$name.log; }
run bl_gru4rec_time            --data SODA/data/soda_time --model gru4rec
run bl_sasrec_loo_nomask       --data SODA/data/soda_loo  --model sasrec
for s in 2026 2027; do
  run bl_twotower_time_s$s     --data SODA/data/soda_time --model twotower --seed $s
  run bl_hybrid_time_s$s       --data SODA/data/soda_time --model hybrid   --seed $s
  run bl_sasrec_time_s$s       --data SODA/data/soda_time --model sasrec   --seed $s
  run bl_gru4rec_time_s$s      --data SODA/data/soda_time --model gru4rec  --seed $s
done
echo QUEUE_SMALL_DONE
