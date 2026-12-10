"""Convert LETTER's Beauty data into SODA's leave-one-out parquet format.
Usage: python prep_beauty.py <LETTER/data/Beauty dir> <out dir>
Item IDs are shifted by +1 (0 = padding); row i of the item table = item ID i+1.
"""
import json, os, sys
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
inter = json.load(open(os.path.join(src, "Beauty.inter.json")))
items = json.load(open(os.path.join(src, "Beauty.item.json")))

n_items = len(items)
assert sorted(int(k) for k in items) == list(range(n_items))

train, valid, test = [], [], []
for u, seq in inter.items():
    seq = [i + 1 for i in seq]
    assert len(seq) >= 5
    # train rows: SODA expands history+target with a sliding window
    train.append({"user": int(u), "history": seq[:-3], "target": seq[-3]})
    valid.append({"user": int(u), "history": seq[:-2], "target": seq[-2]})
    test.append({"user": int(u), "history": seq[:-1], "target": seq[-1]})

for name, rows in [("train", train), ("valid", valid), ("test", test)]:
    pd.DataFrame(rows).to_parquet(os.path.join(out, f"{name}.parquet"), index=False)

texts = []
for i in range(n_items):
    d = items[str(i)]
    title = (d.get("title") or "").strip()
    desc = (d.get("description") or "").strip()
    texts.append({"item_id": i + 1, "title": title, "description": desc})
pd.DataFrame(texts).to_parquet(os.path.join(out, "item_text.parquet"), index=False)

n_inter = sum(len(s) for s in inter.values())
print(f"users={len(inter)} items={n_items} interactions={n_inter} avg_len={n_inter/len(inter):.3f}")
print(f"train_rows={len(train)} (sliding-window samples={sum(len(r['history']) for r in train)})")
