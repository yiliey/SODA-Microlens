"""Build SODA-format splits for MicroLens-100K.

Usage:
  python prep_microlens.py --pairs pairs.csv --titles title_en.csv --out DIR --protocol time
  python prep_microlens.py ... --protocol loo     # MicroLens paper protocol (leave-one-out per user)

Outputs in DIR:
  train/valid/test.parquet  columns: user, history (list[int]), target (int), ts, cnt_train, group
      train.parquet holds one row per user (SODA expands it with a sliding window)
  train_refit/test_refit.parquet (time protocol only): train on train+valid periods; test groups
      recomputed with train+valid counts. Used for the final run after hyperparameter selection.
  item_text.parquet         item_id (1..N), orig_item, title, in_train, in_train_refit
  item_map.parquet          orig_item -> item_id
Item IDs are 1..N over ALL items (0 = padding), so new items can be tokenized and generated.
group is based on how often the target item appears in the TRAINING data:
  new = 0, cold = 1..10, hot = >10
"""
import argparse, os, collections
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--pairs", required=True)
p.add_argument("--titles", required=True)
p.add_argument("--out", required=True)
p.add_argument("--protocol", choices=["time", "loo"], default="time")
p.add_argument("--max_len", type=int, default=20)
p.add_argument("--train_frac", type=float, default=0.8)
p.add_argument("--valid_frac", type=float, default=0.1)
p.add_argument("--cold_max", type=int, default=10)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

df = pd.read_csv(a.pairs).sort_values(["timestamp", "user", "item"]).reset_index(drop=True)
items = np.sort(df.item.unique())
imap = {int(o): k + 1 for k, o in enumerate(items)}
df["iid"] = df.item.map(imap)
df = df.sort_values(["user", "timestamp"]).reset_index(drop=True)

def group(c):
    return "new" if c == 0 else ("cold" if c <= a.cold_max else "hot")

rows = {"train": [], "valid": [], "test": []}
if a.protocol == "time":
    t1 = df.timestamp.quantile(a.train_frac)
    t2 = df.timestamp.quantile(a.train_frac + a.valid_frac)
    df["split"] = np.where(df.timestamp < t1, "train", np.where(df.timestamp < t2, "valid", "test"))
    train_cnt = collections.Counter(df.loc[df.split == "train", "iid"])
    dropped = collections.Counter()
    for u, g in df.groupby("user", sort=False):
        seq, ts, sp = g.iid.tolist(), g.timestamp.tolist(), g.split.tolist()
        tr = [i for i, s in zip(seq, sp) if s == "train"]
        if len(tr) >= 2:  # need at least one (history -> target) pair
            rows["train"].append({"user": int(u), "history": tr[:-1], "target": tr[-1], "ts": 0, "cnt_train": -1, "group": ""})
        for k in range(len(seq)):
            if sp[k] == "train":
                continue
            hist = seq[:k][-a.max_len:]
            if not hist:  # new user: no prior history at all
                dropped[sp[k]] += 1
                continue
            c = train_cnt.get(seq[k], 0)
            rows[sp[k]].append({"user": int(u), "history": hist, "target": seq[k], "ts": int(ts[k]),
                                "cnt_train": c, "group": group(c)})
    # refit split: train on train+valid periods, test groups counted on train+valid data
    refit_cnt = collections.Counter(df.loc[df.split != "test", "iid"])
    rows["train_refit"], rows["test_refit"] = [], []
    for u, g in df.groupby("user", sort=False):
        seq, sp = g.iid.tolist(), g.split.tolist()
        tv = [i for i, s in zip(seq, sp) if s != "test"]
        if len(tv) >= 2:
            rows["train_refit"].append({"user": int(u), "history": tv[:-1], "target": tv[-1], "ts": 0, "cnt_train": -1, "group": ""})
    for r in rows["test"]:
        c = refit_cnt.get(r["target"], 0)
        rows["test_refit"].append({**r, "cnt_train": c, "group": group(c)})
    print(f"T1={pd.to_datetime(t1, unit='ms')}  T2={pd.to_datetime(t2, unit='ms')}")
    print(f"dropped rows with empty history (new users): {dict(dropped)}")
else:
    seqs = df.groupby("user", sort=False).iid.apply(list)
    train_cnt = collections.Counter(i for s in seqs for i in s[:-2])
    for u, s in seqs.items():
        rows["train"].append({"user": int(u), "history": s[:-3], "target": s[-3], "ts": 0, "cnt_train": -1, "group": ""})
        for name, k in [("valid", len(s) - 2), ("test", len(s) - 1)]:
            c = train_cnt.get(s[k], 0)
            rows[name].append({"user": int(u), "history": s[:k][-a.max_len:], "target": s[k], "ts": 0,
                               "cnt_train": c, "group": group(c)})

for name, r in rows.items():
    out = pd.DataFrame(r)
    out.to_parquet(os.path.join(a.out, f"{name}.parquet"), index=False)
    msg = f"{name}: rows={len(out):,}"
    if name.startswith("train"):
        msg += f" (sliding-window samples={int(out.history.str.len().sum()):,})"
    else:
        vc = out.group.value_counts(normalize=True) * 100
        msg += "  " + "  ".join(f"{g}={vc.get(g, 0):.1f}%" for g in ["new", "cold", "hot"])
        msg += f"  avg_hist_len={out.history.str.len().mean():.2f}"
    print(msg)

titles = pd.read_csv(a.titles, header=None, names=["item", "title"])
titles["title"] = titles.title.fillna("").astype(str).str.strip()
t = pd.DataFrame({"orig_item": items, "item_id": np.arange(1, len(items) + 1)})
t = t.merge(titles.rename(columns={"item": "orig_item"}), on="orig_item", how="left")
t["title"] = t.title.fillna("")
t["in_train"] = t.item_id.map(lambda i: train_cnt.get(i, 0) > 0)
if a.protocol == "time":
    t["in_train_refit"] = t.item_id.map(lambda i: refit_cnt.get(i, 0) > 0)
t[[c for c in ["item_id", "orig_item", "title", "in_train", "in_train_refit"] if c in t]].to_parquet(os.path.join(a.out, "item_text.parquet"), index=False)
t[["orig_item", "item_id"]].to_parquet(os.path.join(a.out, "item_map.parquet"), index=False)
print(f"items={len(t):,} in_train={int(t.in_train.sum()):,} empty_titles={(t.title == '').sum()}")
