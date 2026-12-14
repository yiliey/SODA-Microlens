#!/bin/bash
# Build the working SODA tree: upstream SODA at a pinned commit + our modifications + our new files.
# Upstream: https://github.com/freyasa/SODA (no license file; its code is NOT redistributed in this repo).
# usage: ./setup_soda.sh [target_dir=SODA]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DST=${1:-SODA}
UPSTREAM_COMMIT=e203823
git clone -q https://github.com/freyasa/SODA "$DST"
cd "$DST"
git checkout -q "$UPSTREAM_COMMIT"
git apply "$HERE/patches/soda_modifications.patch"   # changes to finetune.py, train.py, trainer.py, utils.py, models/tiger.py
cp "$HERE"/soda_ext/*.py .                             # direction A, candidate dump, popularity, eval-only, contrastive/item head, latency
cp "$HERE"/soda_ext/models/*.py models/                # constrained beam search (code trie)
echo "SODA tree ready in $DST"
