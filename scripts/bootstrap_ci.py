"""User-level bootstrap confidence intervals for Recall@K, and paired differences between methods.

Input: an npz with `users`, `groups` and one array of per-query hit ranks per method (0 = miss),
e.g. the *_ranks.npz written by ranker_lgbm.py. Queries of the same user are resampled together
(they are not independent), and every method is evaluated on the SAME resample, so differences are paired.

Usage: python scripts/bootstrap_ci.py results/ranker_ml_soda_title_ep75_ranks.npz --ref full --k 10
"""
import argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('npz')
p.add_argument('--ref', default='full', help='method that differences are measured against')
p.add_argument('--k', type=int, default=10)
p.add_argument('--n_boot', type=int, default=1000)
p.add_argument('--seed', type=int, default=0)
a = p.parse_args()

z = np.load(a.npz, allow_pickle=True)
users, groups = z['users'], z['groups'].astype(str)
methods = [m for m in z.files if m not in ('users', 'groups')]
hits = {m: ((z[m] > 0) & (z[m] <= a.k)).astype(np.float64) for m in methods}

# per-user sums so one resample = one bincount
uid, inv = np.unique(users, return_inverse=True)
rng = np.random.RandomState(a.seed)
draws = rng.randint(0, len(uid), size=(a.n_boot, len(uid)))
weights = np.stack([np.bincount(d, minlength=len(uid)) for d in draws])            # (n_boot, n_users)

for g in ['all', 'new', 'cold', 'hot']:
    m = np.ones(len(users), bool) if g == 'all' else groups == g
    if not m.any():
        continue
    cnt = np.bincount(inv[m], minlength=len(uid))
    denom = weights @ cnt
    print(f"\n[{g}] n={m.sum()}  Recall@{a.k}: point [95% CI]   diff vs {a.ref} [95% CI]")
    ref_b = weights @ np.bincount(inv[m], weights=hits[a.ref][m], minlength=len(uid)) / denom
    for meth in methods:
        val = hits[meth][m].mean()
        b = weights @ np.bincount(inv[m], weights=hits[meth][m], minlength=len(uid)) / denom
        lo, hi = np.percentile(b, [2.5, 97.5])
        line = f"  {meth:<18} {val:.4f} [{lo:.4f}, {hi:.4f}]"
        if meth != a.ref:
            d = b - ref_b
            dlo, dhi = np.percentile(d, [2.5, 97.5])
            sig = '*' if (dlo > 0 or dhi < 0) else ' '
            line += f"   {val - hits[a.ref][m].mean():+.4f} [{dlo:+.4f}, {dhi:+.4f}] {sig}"
        print(line)
print("\n* = 95% CI of the paired difference excludes 0")
