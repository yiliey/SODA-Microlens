"""Per-channel recall analysis for the multi-channel candidate set (project addition).

Part 1 (--mode coverage): reconstruct which recall channel(s) produced each candidate from the saved
features, then report per channel: candidates per query, coverage (target in channel), and unique
coverage (target ONLY in that channel).
Part 2 (--mode drop): drop the candidates that came only from the given channels, retrain the LightGBM
ranker on the validation period exactly as ranker_lgbm.py does, score once on test, save per-query ranks.

Channel reconstruction (see dump_candidates.py CH and extras):
  beam      beam_rank <= 30                 sasrec / hybrid   rank feature <= 30 (top-30 of their top-50)
  pop_all   top-50 by pop_1h (> 0)          pop_new           top-30 by pop_1h among unseen videos
  user_new  top-20 by cos_user among unseen region_new        ch_user and not user_new
  pop_new_L1  residual: ch_other but none of beam / pop_all / pop_new / sasrec / hybrid
Global top-k lists are subsets of the candidate set, so ranking inside the candidates reproduces them
(ties at the cut-off can shift a few items; reported as an approximation).
"""
import argparse, json, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--cand_dir', required=True)
p.add_argument('--mode', choices=['coverage', 'drop'], required=True)
p.add_argument('--drop', default='', help="comma list of channels to remove, '' = full system")
p.add_argument('--out', required=True)
p.add_argument('--threads', type=int, default=10)
a = p.parse_args()

CHANNELS = ['beam', 'pop_all', 'pop_new', 'pop_new_L1', 'region_new', 'user_new', 'sasrec', 'hybrid']


def load(split):
    z = np.load(f'{a.cand_dir}/{split}.npz', allow_pickle=True)
    return {k: z[k] for k in z.files}


def topk_mask(score, valid, k):
    """(Q, M) -> bool mask of the top-k entries of score among valid entries, per query."""
    s = np.where(valid, score, -np.inf)
    idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
    m = np.zeros_like(valid)
    np.put_along_axis(m, idx, True, 1)
    return m & valid


def channels(d, names):
    f = d['feats']; real = d['cands'] > 0
    col = lambda n: f[:, :, names.index(n)]
    unseen = real & (col('seen') == 0)
    ch = {}
    ch['beam'] = real & (col('beam_rank') <= 30)
    ch['sasrec'] = real & (col('sasrec_rank') <= 30)
    ch['hybrid'] = real & (col('hybrid_rank') <= 30)
    ch['pop_all'] = topk_mask(col('pop_1h'), real & (col('pop_1h') > 0), 50)
    ch['pop_new'] = topk_mask(col('pop_1h'), unseen & (col('pop_1h') > 0), 30)
    ch['user_new'] = topk_mask(col('cos_user'), unseen & np.isfinite(col('cos_user')), 20)
    ch['region_new'] = real & (col('ch_user') > 0) & ~ch['user_new']
    other = ch['beam'] | ch['sasrec'] | ch['hybrid'] | ch['pop_all'] | ch['pop_new']
    ch['pop_new_L1'] = real & (col('ch_other') > 0) & ~other
    return ch


valid, test = load('valid'), load('test')
names = [str(n) for n in valid['feat_names']]

if a.mode == 'coverage':
    out = {}
    for split, d in [('valid', valid), ('test', test)]:
        ch = channels(d, names)
        real = d['cands'] > 0
        is_t = (d['cands'] == d['targets'][:, None]) & real
        any_ch = np.zeros_like(real)
        for c in CHANNELS:
            any_ch |= ch[c]
        unassigned = float((real & ~any_ch).sum() / real.sum())
        n_src = sum(ch[c].astype(np.int8) for c in CHANNELS)
        res = {'unassigned_candidate_share': unassigned, 'candidates_per_query': float(real.sum(1).mean()),
               'coverage_all': {}, 'channels': {}}
        groups = d['groups']
        for g in ['all', 'new', 'hot']:
            m = np.ones(len(groups), bool) if g == 'all' else groups == g
            res['coverage_all'][g] = float(is_t[m].any(1).mean())
        for c in CHANNELS:
            in_c = (is_t & ch[c]).any(1)
            only_c = (is_t & ch[c] & (n_src == 1)).any(1)
            row = {'per_query': float(ch[c].sum(1).mean())}
            for g in ['all', 'new', 'hot']:
                m = np.ones(len(groups), bool) if g == 'all' else groups == g
                row[f'cov_{g}'] = float(in_c[m].mean()); row[f'unique_{g}'] = float(only_c[m].mean())
            res['channels'][c] = row
        out[split] = res
        print(f'== {split}: candidates/query {res["candidates_per_query"]:.1f}, coverage {res["coverage_all"]}, '
              f'unassigned {unassigned:.4f}')
        print(f'{"channel":<12}{"per_q":>7}{"cov_all":>9}{"cov_new":>9}{"cov_hot":>9}{"uniq_all":>10}{"uniq_new":>10}{"uniq_hot":>10}')
        for c, r in res['channels'].items():
            print(f'{c:<12}{r["per_query"]:>7.1f}{r["cov_all"]:>9.4f}{r["cov_new"]:>9.4f}{r["cov_hot"]:>9.4f}'
                  f'{r["unique_all"]:>10.4f}{r["unique_new"]:>10.4f}{r["unique_hot"]:>10.4f}')
    json.dump(out, open(a.out, 'w'), indent=2)

else:
    import lightgbm as lgb
    drop = [c for c in a.drop.split(',') if c]
    META = {'ch_user', 'ch_other'}
    cols = [i for i, n in enumerate(names) if n not in META]

    def apply_drop(d):
        if not drop:
            return d
        ch = channels(d, names)
        keep = np.zeros_like(d['cands'] > 0)
        for c in CHANNELS:
            if c not in drop:
                keep |= ch[c]
        d = dict(d); d['cands'] = np.where(keep, d['cands'], 0)
        return d

    def flat(d):
        mask = d['cands'] > 0
        return d['feats'][:, :, cols][mask], (d['cands'] == d['targets'][:, None])[mask].astype(np.int32), mask.sum(1), mask

    t0 = time.time()
    v, t = apply_drop(valid), apply_drop(test)
    rng = np.random.RandomState(0)                                  # same 80/20 user split as ranker_lgbm.py
    uniq = np.unique(v['users']); hold = set(rng.choice(uniq, len(uniq) // 5, replace=False))
    is_hold = np.array([u in hold for u in v['users']])
    sets = {}
    for part, qm in [('tr', ~is_hold), ('va', is_hold)]:
        sub = {k: (x[qm] if isinstance(x, np.ndarray) and len(x) == len(qm) else x) for k, x in v.items()}
        has_pos = (sub['cands'] == sub['targets'][:, None]).any(1)
        sub = {k: (x[has_pos] if isinstance(x, np.ndarray) and len(x) == len(has_pos) else x) for k, x in sub.items()}
        X, y, gsz, _ = flat(sub)
        sets[part] = lgb.Dataset(X, y, group=gsz[gsz > 0], feature_name=[names[i] for i in cols], free_raw_data=False)
    params = dict(objective='lambdarank', metric='ndcg', ndcg_eval_at=[10], learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                  num_threads=a.threads, verbose=-1, seed=0)
    bst = lgb.train(params, sets['tr'], num_boost_round=2000, valid_sets=[sets['va']],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    Xt, _, _, mt = flat(t)
    S = np.full(mt.shape, -np.inf); S[mt] = bst.predict(Xt, num_iteration=bst.best_iteration)
    top = np.take_along_axis(t['cands'], np.argsort(-S, 1)[:, :20], 1)
    hit = top == t['targets'][:, None]
    rank = np.where(hit.any(1), hit.argmax(1) + 1, 0)
    res = {'drop': drop, 'best_iter': bst.best_iteration, 'candidates_per_query': float(mt.sum(1).mean()),
           'coverage': float((t['cands'] == t['targets'][:, None]).any(1).mean())}
    for g in ['all', 'new', 'hot']:
        m = np.ones(len(rank), bool) if g == 'all' else t['groups'] == g
        res[f'R@10_{g}'] = float(((rank[m] > 0) & (rank[m] <= 10)).mean())
    json.dump(res, open(a.out, 'w'), indent=2)
    np.savez(a.out.replace('.json', '_ranks.npz'), users=t['users'], groups=t['groups'], ranks=rank)
    print(json.dumps(res), f'({time.time() - t0:.0f}s)', flush=True)
