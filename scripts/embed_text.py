"""Encode item text with sentence-t5-base.
Usage: python embed_text.py <data dir> [--out item_emb_td.parquet]
Uses "title. description" when a description column exists (Amazon), otherwise title only (MicroLens).
Rows are written in item_id order (item_id must be 1..N), matching SODA's embedding indexing.
"""
import argparse, os
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer

p = argparse.ArgumentParser()
p.add_argument("data_dir")
p.add_argument("--out", default="item_emb_td.parquet")
p.add_argument("--model", default="sentence-transformers/sentence-t5-base")
a = p.parse_args()

df = pd.read_parquet(os.path.join(a.data_dir, "item_text.parquet")).sort_values("item_id")
assert (df.item_id.values == np.arange(1, len(df) + 1)).all(), "item_id must be 1..N"
title = df.title.fillna("").astype(str)
if "description" in df:
    desc = df.description.fillna("").astype(str)
    texts = [(t + ". " + s).strip(". ") if s else t for t, s in zip(title, desc)]
else:
    texts = list(title)
texts = [t if t.strip() else "untitled video" for t in texts]
print(f"items={len(texts)}  empty texts replaced={int((title.str.strip() == '').sum())}  example: {texts[:3]}")
model = SentenceTransformer(a.model, device="cuda")
emb = model.encode(texts, batch_size=256, show_progress_bar=True, convert_to_numpy=True)
print("embedding shape:", emb.shape)
pd.DataFrame({"embedding": list(emb.astype(np.float32))}).to_parquet(os.path.join(a.data_dir, a.out), index=False)
