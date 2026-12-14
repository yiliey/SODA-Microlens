"""Align the official MicroLens-100K modality features to our item_id and build the title+image item embedding.
Input : extracted_modality_features.zip (recsys.westlake.edu.cn/MicroLens-100k-Dataset/), unzipped to --feat_dir;
        our item_map.parquet / item_emb_title.parquet in --data.
Output: <feat_dir>/{img,bge,vid}.npy (N+1, d; row 0 = padding) and <data>/item_emb_titleimg.parquet
        (per-modality L2-normalised title(768) || CLIP-RN50 image(1024) = 1792 dims).
usage : python scripts/build_mm_features.py --feat_dir /workspace/mm/feats --data SODA/data/soda_time
"""
import argparse, json
import numpy as np, pandas as pd

p = argparse.ArgumentParser(); p.add_argument('--feat_dir', required=True); p.add_argument('--data', required=True)
a = p.parse_args()
m = pd.read_parquet(f'{a.data}/item_map.parquet'); N = m.item_id.max()
out = {}
for f, short in [('image_features_CLIPRN50', 'img'), ('title_en_text_features_BgeM3', 'bge'), ('video_features_VideoMAE', 'vid')]:
    d = json.load(open(f'{a.feat_dir}/MicroLens-100k_{f}.json'))           # keyed by original video id
    E = np.zeros((N + 1, len(next(iter(d.values())))), np.float32)
    for o, i in zip(m.orig_item, m.item_id):
        E[i] = d[str(o)]                                                    # KeyError if any id is missing
    np.save(f'{a.feat_dir}/{short}.npy', E); out[short] = E
    print(short, E.shape)
t = pd.read_parquet(f'{a.data}/item_emb_title.parquet')
T = np.stack(t.embedding.values).astype(np.float32); I = out['img'][1:]
n = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)
X = np.concatenate([n(T), n(I)], 1).astype(np.float32)
pd.DataFrame({'embedding': list(X)}).to_parquet(f'{a.data}/item_emb_titleimg.parquet')
print('title+img', X.shape)
