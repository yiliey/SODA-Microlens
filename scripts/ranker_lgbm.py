"""LightGBM LambdaRank over multi-channel candidates (project addition).

Train on the VALIDATION period (queries the generative model never trained on), early-stop on a
20% user hold-out of it, evaluate once on TEST. Ablations retrain with feature groups removed.

Usage (on the GPU host's CPU):
  python ranker_lgbm.py --cand_dir results/cands_ml_soda_title --out results/ranker_ml_soda_title.json
"""
import argparse, json, time
import numpy as np, lightgbm as lgb

p = argparse.ArgumentParser()
p.add_argument('--cand_dir', required=True)
p.add_argument('--out', required=True)
p.add_argument('--threads', type=int, default=16)
a = p.parse_args()
KS = [10, 20]

GROUPS = {'gen': ['beam_rank', 'l1_rank', 'l2_rank'],
          'pop': ['pop_1h', 'pop_6h', 'pop_24h', 'pop_total', 'pop_1h_rel', 'age_h'],
          'user': ['d_user', 'cos_user'],
          'content': ['d_last', 'd_hist'],
          'seq': ['sasrec_rank', 'hybrid_rank'],
          'twotower': ['twotower_rank']}           # content two-tower channel (control for the item head)
ABLATIONS = {'full': [], 'no_gen': ['gen'], 'no_pop': ['pop'], 'no_user': ['user'],
             'no_user_content': ['user', 'content'], 'no_seq': ['seq'], 'no_gen_user': ['gen', 'user'],
             'no_twotower': ['twotower'], 'no_user_twotower': ['user', 'twotower']}


def load(split):
    z = np.load(f'{a.cand_dir}/{split}.npz', allow_pickle=True)
    return {k: z[k] for k in z.files}


def flat(d, cols):
    """(Q, M, F) -> rows of real candidates, labels, per-query group sizes."""
    mask = d['cands'] > 0
    X = d['feats'][:, :, cols][mask]
    y = (d['cands'] == d['targets'][:, None])[mask].astype(np.int32)
    return X, y, mask.sum(1), mask


def evaluate(d, scores, mask):
    """scores (rows) -> per-group Recall/NDCG; queries whose target is not a candidate count as misses."""
    S = np.full(mask.shape, -np.inf); S[mask] = scores
    order = np.argsort(-S, 1)[:, :max(KS)]
    top = np.take_along_axis(d['cands'], order, 1)
    hit = top == d['targets'][:, None]
    rank = np.where(hit.any(1), hit.argmax(1) + 1, 0)
    out = {'_ranks': rank}
    for g in ['all', 'new', 'cold', 'hot']:
        m = np.ones(len(rank), bool) if g == 'all' else d['groups'] == g
        if not m.any():
            continue
        r = rank[m]; row = {'n': int(m.sum())}
        for k in KS:
            h = (r > 0) & (r <= k)
            gain = np.zeros(len(r)); gain[h] = 1 / np.log2(r[h] + 1)
            row[f'Recall@{k}'] = float(h.mean()); row[f'NDCG@{k}'] = float(gain.mean())
        out[g] = row
    return out


valid, test = load('valid'), load('test')
names = list(valid['feat_names'])
results = {}
per_sample = {}                       # method -> per-query hit rank (0 = miss), for bootstrap CIs


def keep(name, rep):
    per_sample[name] = rep.pop('_ranks')
    return rep

# reference: simple orderings of the same candidate set
for nm, col, sign in [('order_by_beam', 'beam_rank', 1), ('order_by_pop1h', 'pop_1h', -1),
                      ('order_by_sasrec', 'sasrec_rank', 1), ('order_by_hybrid', 'hybrid_rank', 1),
                      ('order_by_twotower', 'twotower_rank', 1)]:
    if col not in names:
        continue
    i = names.index(col)
    _, _, _, mask = flat(test, [i])
    results[nm] = {'test': keep(nm, evaluate(test, -sign * test['feats'][:, :, i][mask], mask))}

# 80/20 split of validation queries by user for early stopping
rng = np.random.RandomState(0)
uniq = np.unique(valid['users']); hold = set(rng.choice(uniq, len(uniq) // 5, replace=False))
is_hold = np.array([u in hold for u in valid['users']])

for name, drop in ABLATIONS.items():
    t0 = time.time()
    dropped = {f for g in drop for f in GROUPS[g]}
    if drop and not (dropped & set(names)):
        continue                                                  # feature group not in this dump
    cols = [i for i, f in enumerate(names) if f not in dropped]
    sets = {}
    for part, qm in [('tr', ~is_hold), ('va', is_hold)]:
        sub = {k: (v[qm] if isinstance(v, np.ndarray) and len(v) == len(qm) else v) for k, v in valid.items()}
        has_pos = (sub['cands'] == sub['targets'][:, None]).any(1)     # queries without a positive give no signal
        sub = {k: (v[has_pos] if isinstance(v, np.ndarray) and len(v) == len(has_pos) else v) for k, v in sub.items()}
        X, y, gsz, _ = flat(sub, cols)
        sets[part] = lgb.Dataset(X, y, group=gsz[gsz > 0], feature_name=[names[i] for i in cols], free_raw_data=False)
    params = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[10], learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                  num_threads=a.threads, verbose=-1, seed=0)
    bst = lgb.train(params, sets['tr'], num_boost_round=2000, valid_sets=[sets['va']],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    Xt, _, _, mt = flat(test, cols)
    rep = keep(name, evaluate(test, bst.predict(Xt, num_iteration=bst.best_iteration), mt))
    imp = dict(zip(bst.feature_name(), bst.feature_importance('gain').round(1).tolist()))
    results[name] = {'test': rep, 'best_iter': bst.best_iteration, 'importance_gain': imp}
    print(f"{name:<16} iters={bst.best_iteration:<5} " +
          "  ".join(f"{g}:R@10={r['Recall@10']:.4f}" for g, r in rep.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)

cov = (test['cands'] == test['targets'][:, None]).any(1)
results['candidate_coverage_test'] = {g: float(cov[(test['groups'] == g) if g != 'all' else slice(None)].mean())
                                      for g in ['all', 'new', 'cold', 'hot']}
json.dump(results, open(a.out, 'w'), indent=2)
np.savez(a.out.replace('.json', '_ranks.npz'), users=test['users'], groups=test['groups'], **per_sample)

print("\nTest Recall@10 / Recall@20 by group")
print(f"{'method':<18}" + "".join(f"{g:>18}" for g in ['all', 'new', 'cold', 'hot']))
for name, r in results.items():
    if 'test' not in r:
        continue
    print(f"{name:<18}" + "".join(f"{r['test'][g]['Recall@10']:>9.4f}/{r['test'][g]['Recall@20']:<8.4f}"
                                  for g in ['all', 'new', 'cold', 'hot'] if g in r['test']))
print("candidate coverage (test):", {k: round(v, 4) for k, v in results['candidate_coverage_test'].items()})
print("feature importance (gain, full):", sorted(results['full']['importance_gain'].items(), key=lambda x: -x[1]))
