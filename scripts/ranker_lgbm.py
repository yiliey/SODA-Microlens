"""LightGBM LambdaRank over multi-channel candidates (project addition).

Train on the VALIDATION period (queries the generative model never trained on), early-stop on a
20% user hold-out of it, evaluate once on TEST. Ablations retrain with feature groups removed.

Usage (on the GPU host's CPU):
  python ranker_lgbm.py --cand_dir results/cands_ml_soda_title --out results/ranker_ml_soda_title.json [--lean]

--lean: the production configuration chosen by the recall-channel analysis (scripts/channel_analysis.py,
redundancy decided on validation coverage). Keep 5 of 8 recall channels (beam, trending, trending new videos in
the user's level-1 regions, catalog-wide user-vector, SASRec) and drop the hybrid two-tower rank feature since
that model is no longer run. The 4-channel variant (also without SASRec) is
--lean --drop_channels pop_new,region_new,sasrec,hybrid.
"""
import argparse, json, time
import numpy as np, lightgbm as lgb

p = argparse.ArgumentParser()
p.add_argument('--cand_dir', required=True)
p.add_argument('--out', required=True)
p.add_argument('--threads', type=int, default=16)
p.add_argument('--ablations', default='all', help="comma list of ABLATIONS keys, or 'all'")
p.add_argument('--delays', default='', help="onboarding-delay experiment, e.g. '1,6,24,inf' (hours)")
p.add_argument('--lean', action='store_true', help='4-channel production configuration (see docstring)')
p.add_argument('--drop_channels', default=None, help="override the channels --lean removes, e.g. 'pop_new,region_new,hybrid'")
a = p.parse_args()
LEAN_DROP_CHANNELS = ['pop_new', 'region_new', 'hybrid']
if a.drop_channels is not None:
    LEAN_DROP_CHANNELS = [c for c in a.drop_channels.split(',') if c]
LEAN_DROP_FEATS = {f'{c}_rank' for c in ('sasrec', 'hybrid') if c in LEAN_DROP_CHANNELS}   # model not run -> no feature
META = {'ch_user', 'ch_other'}                     # candidate provenance, never a ranker feature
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


def evaluate(d, scores, mask, keep_top=False):
    """scores (rows) -> per-group Recall/NDCG; queries whose target is not a candidate count as misses."""
    S = np.full(mask.shape, -np.inf); S[mask] = scores
    order = np.argsort(-S, 1)[:, :max(KS)]
    top = np.take_along_axis(d['cands'], order, 1)
    hit = top == d['targets'][:, None]
    rank = np.where(hit.any(1), hit.argmax(1) + 1, 0)
    out = {'_ranks': rank}
    if keep_top:
        out['_top'] = top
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


def topk_mask(score, ok, k):
    s = np.where(ok, score, -np.inf)
    idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
    m = np.zeros_like(ok); np.put_along_axis(m, idx, True, 1)
    return m & ok


def channel_masks(d):
    """Reconstruct each candidate's recall channel(s) from saved features (same rules as channel_analysis.py)."""
    f = d['feats']; real = d['cands'] > 0
    col = lambda n: f[:, :, names.index(n)]
    unseen = real & (col('seen') == 0)
    ch = {'beam': real & (col('beam_rank') <= 30), 'sasrec': real & (col('sasrec_rank') <= 30),
          'hybrid': real & (col('hybrid_rank') <= 30),
          'pop_all': topk_mask(col('pop_1h'), real & (col('pop_1h') > 0), 50),
          'pop_new': topk_mask(col('pop_1h'), unseen & (col('pop_1h') > 0), 30),
          'user_new': topk_mask(col('cos_user'), unseen & np.isfinite(col('cos_user')), 20)}
    ch['region_new'] = real & (col('ch_user') > 0) & ~ch['user_new']
    other = ch['beam'] | ch['sasrec'] | ch['hybrid'] | ch['pop_all'] | ch['pop_new']
    ch['pop_new_L1'] = real & (col('ch_other') > 0) & ~other
    return ch


def make_lean(d):
    ch = channel_masks(d)
    keep = np.zeros_like(d['cands'] > 0)
    for c, m in ch.items():
        if c not in LEAN_DROP_CHANNELS:
            keep |= m
    d = dict(d); d['cands'] = np.where(keep, d['cands'], 0)
    return d


valid0, test0 = load('valid'), load('test')
names = list(valid0['feat_names'])
if a.lean:
    valid0, test0 = make_lean(valid0), make_lean(test0)
valid, test = valid0, test0
FEAT_OK = [i for i, f in enumerate(names) if f not in META and not (a.lean and f in LEAN_DROP_FEATS)]
tops = {}                             # method -> (Q, 20) recommended items, for business metrics
results = {}
per_sample = {}                       # method -> per-query hit rank (0 = miss), for bootstrap CIs


def keep(name, rep):
    per_sample[name] = rep.pop('_ranks')
    if '_top' in rep:
        tops[name] = rep.pop('_top')
    return rep


def with_delay(d, D):
    """Simulate that a never-trained-on video gets its item-head vector only D hours after its first click:
    before that it has no user-vector features and cannot come from the user-vector channels."""
    d = dict(d); f = d['feats'].copy(); c = d['cands'].copy()
    ix = {n: names.index(n) for n in ['seen', 'age_h', 'd_user', 'cos_user', 'ch_user', 'ch_other']}
    young = (f[:, :, ix['seen']] == 0) & (f[:, :, ix['age_h']] < D)          # age_h = -1: no click yet
    f[:, :, ix['d_user']][young] = np.nan; f[:, :, ix['cos_user']][young] = np.nan
    only_user = young & (f[:, :, ix['ch_user']] > 0) & (f[:, :, ix['ch_other']] == 0)
    c[only_user] = 0
    d['feats'], d['cands'] = f, c
    return d

# reference: simple orderings of the same candidate set
for nm, col, sign in [('order_by_beam', 'beam_rank', 1), ('order_by_pop1h', 'pop_1h', -1),
                      ('order_by_sasrec', 'sasrec_rank', 1), ('order_by_hybrid', 'hybrid_rank', 1),
                      ('order_by_twotower', 'twotower_rank', 1)]:
    if col not in names or (a.lean and col in LEAN_DROP_FEATS):
        continue
    i = names.index(col)
    _, _, _, mask = flat(test, [i])
    results[nm] = {'test': keep(nm, evaluate(test, -sign * test['feats'][:, :, i][mask], mask))}

# 80/20 split of validation queries by user for early stopping
rng = np.random.RandomState(0)
uniq = np.unique(valid['users']); hold = set(rng.choice(uniq, len(uniq) // 5, replace=False))
is_hold = np.array([u in hold for u in valid['users']])

def run(name, drop, valid, test, save_model=False):
    t0 = time.time()
    dropped = {f for g in drop for f in GROUPS[g]}
    if drop and not (dropped & {names[i] for i in FEAT_OK}):
        return                                                    # feature group not in this dump
    cols = [i for i in FEAT_OK if names[i] not in dropped]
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
    rep = keep(name, evaluate(test, bst.predict(Xt, num_iteration=bst.best_iteration), mt, keep_top=(name == 'full')))
    if save_model:
        bst.save_model(a.out.replace('.json', '_full.lgb'), num_iteration=bst.best_iteration)
        ts = []                                   # serving cost: score one request's candidates, single thread
        for q in range(205):
            mq = mt[q]
            Xq = test['feats'][q][mq][:, cols]
            t1 = time.perf_counter(); bst.predict(Xq, num_iteration=bst.best_iteration, num_threads=1)
            if q >= 5:
                ts.append((time.perf_counter() - t1) * 1000)
        results['lgb_latency_one_query'] = {'p50_ms': float(np.median(ts)), 'p99_ms': float(np.percentile(ts, 99)),
                                            'candidates': float(mt[:200].sum(1).mean())}
    imp = dict(zip(bst.feature_name(), bst.feature_importance('gain').round(1).tolist()))
    results[name] = {'test': rep, 'best_iter': bst.best_iteration, 'importance_gain': imp}
    print(f"{name:<16} iters={bst.best_iteration:<5} " +
          "  ".join(f"{g}:R@10={r['Recall@10']:.4f}" for g, r in rep.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)


for name, drop in ABLATIONS.items():
    if a.ablations == 'all' or name in a.ablations.split(',') or name == 'full':
        run(name, drop, valid, test, save_model=(name == 'full'))
for D in filter(None, a.delays.split(',')):
    Dh = float('inf') if D == 'inf' else float(D)
    run(f'delay_{D}h', [], with_delay(valid0, Dh), with_delay(test0, Dh))

cov = (test['cands'] == test['targets'][:, None]).any(1)
results['candidates_per_query_test'] = float((test['cands'] > 0).sum(1).mean())
results['candidate_coverage_test'] = {g: float(cov[(test['groups'] == g) if g != 'all' else slice(None)].mean())
                                      for g in ['all', 'new', 'cold', 'hot']}
json.dump(results, open(a.out, 'w'), indent=2)
np.savez(a.out.replace('.json', '_ranks.npz'), users=test['users'], groups=test['groups'], **per_sample)
np.savez(a.out.replace('.json', '_top.npz'), users=test['users'], groups=test['groups'], ts=test['ts'],
         targets=test['targets'], **{f'top_{k}': v for k, v in tops.items()})

print("\nTest Recall@10 / Recall@20 by group")
print(f"{'method':<18}" + "".join(f"{g:>18}" for g in ['all', 'new', 'cold', 'hot']))
for name, r in results.items():
    if not isinstance(r, dict) or 'test' not in r:
        continue
    print(f"{name:<18}" + "".join(f"{r['test'][g]['Recall@10']:>9.4f}/{r['test'][g]['Recall@20']:<8.4f}"
                                  for g in ['all', 'new', 'cold', 'hot'] if g in r['test']))
print("candidate coverage (test):", {k: round(v, 4) for k, v in results['candidate_coverage_test'].items()})
print("feature importance (gain, full):", sorted(results['full']['importance_gain'].items(), key=lambda x: -x[1]))
