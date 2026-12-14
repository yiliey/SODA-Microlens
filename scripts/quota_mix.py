"""Quota mixing: separate rankers for seen (old) and unseen (new) candidates, merged with a fixed slot quota.

Why: one LightGBM over all candidates is dominated by the majority class (75% of positives are new videos,
best explained by recent popularity), so old videos that recall already found get pushed out at ranking.
Here old and new candidates are ranked by their own models and the final list takes a share r of its slots
from the old list (slots interleaved evenly). r is chosen on held-out VALIDATION users only; test is scored once.

Input : a candidate dir from dump_candidates.py ({valid,test}.npz) and the matching ranker *_ranks.npz
        (for the single-ranker 'full' reference in the bootstrap file).
Output: <out>.json (valid-holdout and test curves over r) and <out>_ranks.npz (full vs quota, for bootstrap_ci.py).
usage : python scripts/quota_mix.py --cand_dir results/cands_head --ref_ranks results/ranker_head_ranks.npz \
            --out results/quota_head.json
"""
import argparse
import json
import time
import numpy as np
import lightgbm as lgb

p = argparse.ArgumentParser()
p.add_argument('--cand_dir', required=True)
p.add_argument('--ref_ranks', required=True, help='ranker_lgbm.py *_ranks.npz; its "full" is the single-ranker reference')
p.add_argument('--out', required=True)
p.add_argument('--threads', type=int, default=16)
a = p.parse_args()
RS = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]       # share of slots given to old (seen) videos
KMAX = 20


def load(split):
    z = np.load(f'{a.cand_dir}/{split}.npz', allow_pickle=True)
    return {k: z[k] for k in z.files}


valid, test = load('valid'), load('test')
names = list(valid['feat_names'])
SEEN = names.index('seen')
cols = [i for i, f in enumerate(names) if f != 'seen']          # constant within each sub-ranker


def sub(d, qm):
    return {k: (v[qm] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(qm) else v) for k, v in d.items()}


def flat(d, cand_mask):
    m = (d['cands'] > 0) & cand_mask
    X = d['feats'][:, :, cols][m]
    y = (d['cands'] == d['targets'][:, None])[m].astype(np.int32)
    return X, y, m.sum(1), m


def train(kind):
    """kind 'old' = seen candidates, 'new' = unseen candidates. Same 80/20 user split as ranker_lgbm.py."""
    sets = {}
    for part, qm in [('tr', ~is_hold), ('va', is_hold)]:
        d = sub(valid, qm)
        cm = (d['feats'][:, :, SEEN] > 0.5) if kind == 'old' else (d['feats'][:, :, SEEN] < 0.5)
        pos = ((d['cands'] == d['targets'][:, None]) & cm).any(1)          # queries with a positive in this pool
        d, cm = sub(d, pos), cm[pos]
        X, y, g, _ = flat(d, cm)
        sets[part] = lgb.Dataset(X, y, group=g[g > 0], free_raw_data=False)
    params = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[10], learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                  num_threads=a.threads, verbose=-1, seed=0)
    bst = lgb.train(params, sets['tr'], num_boost_round=2000, valid_sets=[sets['va']],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    print(f"[{kind}] ranker best_iter={bst.best_iteration}", flush=True)
    return bst


def scores(bst, d, kind):
    cm = (d['feats'][:, :, SEEN] > 0.5) if kind == 'old' else (d['feats'][:, :, SEEN] < 0.5)
    X, _, _, m = flat(d, cm)
    S = np.full(m.shape, -np.inf)
    S[m] = bst.predict(X, num_iteration=bst.best_iteration)
    return S


def slot_pattern(r, n):
    """True = old slot. Old slots spread evenly, so every prefix (top-10, top-20) keeps the quota."""
    i = np.arange(n)
    return np.floor((i + 1) * r + 1e-9) > np.floor(i * r + 1e-9)


def mix(d, S_old, S_new, r):
    """Per query: interleave the old and new lists by the slot pattern; fill from the other list when one runs out.
    Returns the hit rank of the target (0 = miss) within the first KMAX slots."""
    o_ord = np.argsort(-S_old, 1)[:, :KMAX]; o_ok = np.take_along_axis(S_old, o_ord, 1) > -np.inf
    n_ord = np.argsort(-S_new, 1)[:, :KMAX]; n_ok = np.take_along_axis(S_new, n_ord, 1) > -np.inf
    o_items = np.where(o_ok, np.take_along_axis(d['cands'], o_ord, 1), 0)
    n_items = np.where(n_ok, np.take_along_axis(d['cands'], n_ord, 1), 0)
    pat = slot_pattern(r, KMAX)
    ranks = np.zeros(len(d['targets']), dtype=np.int64)
    for q in range(len(ranks)):
        ol = [x for x in o_items[q] if x > 0]; nl = [x for x in n_items[q] if x > 0]
        out, io, ino = [], 0, 0
        for want_old in pat:
            if (want_old and io < len(ol)) or ino >= len(nl):
                if io < len(ol):
                    out.append(ol[io]); io += 1
            else:
                out.append(nl[ino]); ino += 1
        t = d['targets'][q]
        if t in out:
            ranks[q] = out.index(t) + 1
    return ranks


def report(ranks, groups, k=10):
    res = {}
    for g in ['all', 'new', 'cold', 'hot']:
        m = np.ones(len(ranks), bool) if g == 'all' else groups == g
        if m.any():
            res[g] = float(((ranks[m] > 0) & (ranks[m] <= k)).mean())
    return res


t0 = time.time()
rng = np.random.RandomState(0)
uniq = np.unique(valid['users']); hold = set(rng.choice(uniq, len(uniq) // 5, replace=False))
is_hold = np.array([u in hold for u in valid['users']])
b_old, b_new = train('old'), train('new')

vh = sub(valid, is_hold)
Sv_old, Sv_new = scores(b_old, vh, 'old'), scores(b_new, vh, 'new')
St_old, St_new = scores(b_old, test, 'old'), scores(b_new, test, 'new')
curve = {}
for r in RS:
    rv = mix(vh, Sv_old, Sv_new, r); rt = mix(test, St_old, St_new, r)
    curve[r] = {'valid_hold': report(rv, vh['groups']), 'test': report(rt, test['groups']), '_test_ranks': rt}
    print(f"r={r:.1f}  valid-hold R@10 all={curve[r]['valid_hold']['all']:.4f}   "
          f"test R@10 " + "  ".join(f"{g}={v:.4f}" for g, v in curve[r]['test'].items()), flush=True)

best_r = max(RS, key=lambda r: curve[r]['valid_hold']['all'])           # chosen on validation only
print(f"\nchosen on validation holdout: r={best_r}  ->  test {curve[best_r]['test']}")

ref = np.load(a.ref_ranks, allow_pickle=True)
assert len(ref['full']) == len(test['targets'])
np.savez(a.out.replace('.json', '_ranks.npz'), users=test['users'], groups=test['groups'],
         full=ref['full'], quota=curve[best_r]['_test_ranks'])
json.dump({'chosen_r': best_r, 'single_ranker_test': report(ref['full'], test['groups']),
           'curve': {str(r): {k: v for k, v in c.items() if not k.startswith('_')} for r, c in curve.items()}},
          open(a.out, 'w'), indent=2)
print(f"single ranker (full) test: {report(ref['full'], test['groups'])}   ({time.time() - t0:.0f}s)")
