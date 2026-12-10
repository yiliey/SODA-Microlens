"""Popularity baselines on the MicroLens time split (Table 1).

Two variants:
  static    : popularity counted in the last W days BEFORE the cutoff (T1 for valid, T2 for test).
              The list is fixed for the whole evaluation period, so it can never contain a video that
              first appears after the cutoff -> the "new" group is 0 by construction.
  streaming : popularity recomputed every hour from the last W hours of ALL users' clicks before that
              hour (including valid/test-period clicks of other users). This is what a real-time
              "trending" list would do. It uses live data that the generative models do not use, so
              treat it as an online reference, not as an apples-to-apples competitor.

Protocol (same as the SODA runs):
  - pick the window W on the validation set (NDCG@10), then report test once
  - test uses the refit split (train+valid as "known" data; groups from test_refit.parquet)
  - items the user already watched are NOT filtered out (SODA's evaluation does not filter either)
  - metrics are per-sample means: Recall@k = hit in top-k, NDCG@k = 1/log2(rank+1) if hit

Usage (Mac, from SODA_project/):
  .venv/bin/python scripts/baseline_popular.py --data data/microlens100k --out results/baseline_popular.json
"""
import argparse, json, os
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/microlens100k")
p.add_argument("--out", default="results/baseline_popular.json")
p.add_argument("--topn", type=int, default=20)
a = p.parse_args()
KS = [10, 20]
DAY, HOUR = 86_400_000, 3_600_000  # timestamps are in milliseconds

# ---- 1. raw interactions with timestamps, mapped to the same item ids as the SODA parquets ----
pairs = pd.read_csv(os.path.join(a.data, "MicroLens-100k_pairs.csv"))
imap = pd.read_parquet(os.path.join(a.data, "soda_time", "item_map.parquet"))
pairs = pairs.merge(imap, left_on="item", right_on="orig_item")[["user", "item_id", "timestamp"]]
# cutoffs computed exactly like prep_microlens.py (80% / 90% timestamp quantiles)
T1 = pairs.timestamp.quantile(0.8)
T2 = pairs.timestamp.quantile(0.9)
print(f"T1={pd.to_datetime(T1, unit='ms')}  T2={pd.to_datetime(T2, unit='ms')}")

valid = pd.read_parquet(os.path.join(a.data, "soda_time", "valid.parquet"))
test = pd.read_parquet(os.path.join(a.data, "soda_time", "test_refit.parquet"))


def score(ranked_lists, targets):
    """ranked_lists: list of top-n item arrays (one per sample); targets: array of item ids.
    Returns per-sample hit-rank (0 = miss, 1..n = position)."""
    ranks = np.zeros(len(targets), dtype=int)
    for i, (lst, t) in enumerate(zip(ranked_lists, targets)):
        pos = np.flatnonzero(lst == t)
        if len(pos):
            ranks[i] = pos[0] + 1
    return ranks


def report(ranks, groups):
    """Per-group Recall@k / NDCG@k from hit ranks."""
    out = {}
    for g in ["all", "new", "cold", "hot"]:
        m = np.ones(len(ranks), bool) if g == "all" else (groups == g)
        if not m.any():
            continue
        r = ranks[m]
        row = {"n": int(m.sum())}
        for k in KS:
            hit = (r > 0) & (r <= k)
            row[f"Recall@{k}"] = float(hit.mean())
            gain = np.zeros(len(r))
            gain[hit] = 1 / np.log2(r[hit] + 1)            # rank 1 -> 1.0, rank 2 -> 0.63, ...
            row[f"NDCG@{k}"] = float(gain.mean())
        out[g] = row
    return out


def top_items(events, start, end, n):
    """Most-clicked items among events with start <= timestamp < end."""
    w = events[(events.timestamp >= start) & (events.timestamp < end)]
    return w.item_id.value_counts().index.values[:n]


# ---- 2. static popularity: one fixed list computed before the cutoff ----
def static_eval(eval_df, cutoff, window_days):
    start = -np.inf if window_days is None else cutoff - window_days * DAY
    lst = top_items(pairs, start, cutoff, a.topn)          # only data strictly before the cutoff
    ranks = score([lst] * len(eval_df), eval_df.target.values)
    return report(ranks, eval_df.group.values)


# ---- 3. streaming popularity: list refreshed every hour from the previous W hours ----
def streaming_eval(eval_df, window_hours):
    bucket = (eval_df.ts.values // HOUR) * HOUR             # start of the hour of each query
    lists = {}
    for b in np.unique(bucket):
        # window ends at the start of the query's hour -> never sees the query's own click
        lists[b] = top_items(pairs, b - window_hours * HOUR, b, a.topn)
    ranks = score([lists[b] for b in bucket], eval_df.target.values)
    return report(ranks, eval_df.group.values)


results = {"static": {}, "streaming": {}}
fmt = lambda r: "  ".join(f"{g}:R@10={v['Recall@10']:.4f}" for g, v in r.items())

# ---- 4. choose the window on validation (NDCG@10 of "all"), then test once ----
static_windows = [1, 3, 7, None]                            # None = all training history
best = max(static_windows, key=lambda w: static_eval(valid, T1, w)["all"]["NDCG@10"])
for w in static_windows:
    print(f"[static  valid] W={w} days  {fmt(static_eval(valid, T1, w))}")
results["static"] = {"window_days": best, "valid": static_eval(valid, T1, best),
                     "test": static_eval(test, T2, best)}  # refit: list built from data before T2
print(f"[static  test ] W={best} days  {fmt(results['static']['test'])}")

stream_windows = [1, 6, 24, 72]
vals = {w: streaming_eval(valid, w) for w in stream_windows}
for w in stream_windows:
    print(f"[stream  valid] W={w} h  {fmt(vals[w])}")
best = max(stream_windows, key=lambda w: vals[w]["all"]["NDCG@10"])
results["streaming"] = {"window_hours": best, "valid": vals[best], "test": streaming_eval(test, best)}
print(f"[stream  test ] W={best} h  {fmt(results['streaming']['test'])}")

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(results, open(a.out, "w"), indent=2)

# ---- 5. final table ----
print("\nTest (refit split), per group:")
print(f"{'method':<22}{'group':<6}{'n':>8}{'R@10':>9}{'R@20':>9}{'N@10':>9}{'N@20':>9}")
for name, key in [("static popular", "static"), ("streaming popular", "streaming")]:
    for g, r in results[key]["test"].items():
        print(f"{name:<22}{g:<6}{r['n']:>8}{r['Recall@10']:>9.4f}{r['Recall@20']:>9.4f}{r['NDCG@10']:>9.4f}{r['NDCG@20']:>9.4f}")
