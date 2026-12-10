#!/bin/bash
# One-time setup on a (possibly new) GPU box. Run from /workspace/soda-project.
set -e
source /venv/main/bin/activate
uv pip install -q transformers pandas pyarrow numpy scikit-learn matplotlib tqdm swanlab sentence-transformers faiss-cpu
mkdir -p logs results SODA/ckpt
cd SODA
for d in soda_time soda_time_refit; do test -f data/$d/item_text.parquet || { echo "missing data/$d"; exit 1; }; done
echo "setup ok"
