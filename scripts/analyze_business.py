"""Business-facing analysis of the final recommendation lists (project addition).

For each system, from the ranker's saved top-20 lists (`ranker_<tag>_top.npz`, method 'full'):
  - accuracy: Recall@10, NDCG@10, MRR@20
  - new-video distribution: share of top-10 slots on never-trained-on videos, number of distinct new videos
    exposed, and the share of "clickable" new videos (new videos clicked in the test period) that got exposed
  - concentration: catalog coverage, exposure Gini, share of exposure taken by the top 1% of videos
  - decay: Recall@10 per test day (how fast the model goes stale -> retraining cadence)
  - user segments: Recall@10 by history length
  - case studies: a few users with titles (history, target, top-10)

usage: python analyze_business.py --data SODA/data/soda_time --out results/business.json \
         base_title=results/ranker_base_title_top.npz head_title=... mm_head=...
"""
import argparse, json
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
p.add_argument('--case_system', default='mm_head')
p.add_argument('systems', nargs='+', help='name=path_to_top.npz')
a = p.parse_args()

text = pd.read_parquet(f'{a.data}/item_text.parquet').set_index('item_id')
test = pd.read_parquet(f'{a.data}/test.parquet')
n_items = len(text)
is_new = np.zeros(n_items + 1, bool); is_new[text.index.values] = ~text.in_train.values.astype(bool)
hist_len = test.history.apply(len).values
day = ((test.ts.values - test.ts.values.min()) // 86_400_000).astype(int)
clickable_new = set(test.target[is_new[test.target.values]].unique())


def gini(x):
    x = np.sort(x.astype(float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())) if x.sum() > 0 else 0.0


def recall_by(mask_fn_values, hit):
    return {str(k): {'n': int((mask_fn_values == k).sum()), 'Recall@10': float(hit[mask_fn_values == k].mean())}
            for k in np.unique(mask_fn_values)}


out, tops = {}, {}
for spec in a.systems:
    name, path = spec.split('=')
    z = np.load(path, allow_pickle=True)
    assert (z['targets'] == test.target.values).all(), f'{name}: row order mismatch'
    top = z['top_full']; tops[name] = top
    t10 = top[:, :10]
    pos = np.where((top == z['targets'][:, None]).any(1), (top == z['targets'][:, None]).argmax(1) + 1, 0)
    hit10 = (pos > 0) & (pos <= 10)
    ndcg = np.where(hit10, 1 / np.log2(pos + 1), 0)
    mrr = np.where(pos > 0, 1 / np.maximum(pos, 1), 0)
    valid_slots = t10 > 0
    exp = np.bincount(t10[valid_slots].ravel(), minlength=n_items + 1)[1:]
    exposed = np.flatnonzero(exp) + 1
    new_exposed = set(exposed[is_new[exposed]])
    top1 = np.sort(exp)[::-1][:max(1, n_items // 100)].sum() / exp.sum()
    hb = np.digitize(hist_len, [3, 6, 11, 21])           # 1-2, 3-5, 6-10, 11-20, 21+
    hb_names = np.array(['1-2', '3-5', '6-10', '11-20', '21+'])[hb]
    out[name] = {
        'Recall@10': float(hit10.mean()), 'NDCG@10': float(ndcg.mean()), 'MRR@20': float(mrr.mean()),
        'new_share_top10': float(is_new[t10[valid_slots]].mean()),
        'distinct_items_exposed': int(len(exposed)), 'catalog_coverage': float(len(exposed) / n_items),
        'distinct_new_exposed': int(len(new_exposed)),
        'clickable_new_exposed_share': float(len(new_exposed & clickable_new) / len(clickable_new)),
        'exposure_gini': gini(exp), 'top1pct_exposure_share': float(top1),
        'recall_by_test_day': recall_by(day, hit10),
        'recall_by_history_len': recall_by(hb_names, hit10),
    }
    r = out[name]
    print(f"{name:<12} R@10={r['Recall@10']:.4f} NDCG@10={r['NDCG@10']:.4f} MRR@20={r['MRR@20']:.4f} "
          f"new_share={r['new_share_top10']:.3f} new_exposed={r['distinct_new_exposed']} "
          f"clickable_new_exposed={r['clickable_new_exposed_share']:.3f} coverage={r['catalog_coverage']:.3f} "
          f"gini={r['exposure_gini']:.3f} top1%={r['top1pct_exposure_share']:.3f}", flush=True)
    print('   by day      ', {k: round(v['Recall@10'], 4) for k, v in r['recall_by_test_day'].items()})
    print('   by hist len ', {k: (v['n'], round(v['Recall@10'], 4)) for k, v in r['recall_by_history_len'].items()})
out['_meta'] = {'n_items': n_items, 'n_test': len(test), 'clickable_new_videos': len(clickable_new),
                'test_days': int(day.max() + 1)}

# ---- case studies from one system ----
cs = tops.get(a.case_system)
if cs is not None:
    tgt = test.target.values; pos = (cs == tgt[:, None])
    rank = np.where(pos.any(1), pos.argmax(1) + 1, 0)
    rng = np.random.RandomState(0)
    picks = {'hit_new': np.flatnonzero((rank >= 1) & (rank <= 3) & is_new[tgt] & (hist_len >= 5)),
             'hit_old': np.flatnonzero((rank >= 1) & (rank <= 3) & ~is_new[tgt] & (hist_len >= 5)),
             'miss_new': np.flatnonzero((rank == 0) & is_new[tgt] & (hist_len >= 5))}
    t = lambda i: f"{text.title.get(int(i), '?')[:60]}{' [new]' if is_new[int(i)] else ''}"
    cases = []
    for kind, idx in picks.items():
        for i in rng.choice(idx, min(2, len(idx)), replace=False):
            cases.append({'kind': kind, 'user': int(test.user.values[i]), 'rank_of_target': int(rank[i]),
                          'history_last5': [t(x) for x in test.history.values[i][-5:]], 'target': t(tgt[i]),
                          'top10': [t(x) + (' <== clicked' if x == tgt[i] else '') for x in cs[i, :10] if x > 0]})
    out['_cases'] = cases
    for c in cases:
        print(f"\n[{c['kind']}] user {c['user']} target rank {c['rank_of_target']}\n  history: {c['history_last5']}"
              f"\n  target:  {c['target']}\n  top10:   " + "\n           ".join(c['top10']))
json.dump(out, open(a.out, 'w'), indent=2, ensure_ascii=False)
