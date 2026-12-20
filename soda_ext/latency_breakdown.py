"""Latency budget and the latency/quality trade-off of the retrieval paths (project addition).

1. Beam-size sweep: for beam k in --beams, standalone generative Recall@10 on the first --n_eval test queries
   and per-request latency (batch 1). Dense retrieval with the item head is the extra point on the curve.
2. Per-request breakdown at batch 1: user encoder, dense top-k over all items, beam search, and LightGBM
   scoring of one query's candidates (model saved by ranker_lgbm.py). Feature lookup from a feature store
   is not simulated here.
usage: same args as eval_dirA.py + --lat_out x.json --beams 5,10,20,30 --lgb_model m.lgb --cand_npz test.npz
"""
import json, sys
import numpy as np
import torch
from utils import *
from trainer import Trainer
from contrastive import user_space_item_vectors
import time as _t


def pop_arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name); v = sys.argv[i + 1]; del sys.argv[i:i + 2]; return v
    return default


out_path = pop_arg('--lat_out'); beams = [int(x) for x in pop_arg('--beams', '5,10,20,30').split(',')]
lgb_model = pop_arg('--lgb_model'); cand_npz = pop_arg('--cand_npz'); n_eval = int(pop_arg('--n_eval', '4096'))

args, config = parse_args()
set_seed(config['seed'])
tr = Trainer(args, config)
tr.token_model, tr.rec_model = get_ckpt(tr.token_model, tr.rec_model, args.finetune_token_ckpt, args.finetune_rec_ckpt, args)
tr.generate_code(); tr.token_model.eval(); tr.rec_model.eval()
dev = args.device; codes = tr.codes; ncol, V = codes.shape[1], args.vocab_size
with torch.no_grad():
    embs = torch.tensor(tr.item_dataset.embeddings, dtype=torch.float32, device=dev)
    Z = tr.token_model.encoder(embs)
    Zu, has_head = user_space_item_vectors(args.finetune_rec_ckpt, embs, Z, dev)
Zn = torch.nn.functional.normalize(Zu, dim=-1)
code_hash = torch.zeros(codes.shape[0], dtype=torch.long, device=dev)
for c in range(ncol):
    code_hash = code_hash * V + codes[:, c]
code_hash[0] = -1
order = code_hash.argsort(); sorted_hash = code_hash[order]

# ---- collect the first n_eval test queries ----
H, M, T = [], [], []
for batch in tr.test_dataloader:
    history_idx, _, tgt, _, _, exp_mask, B, max_len, _ = tr.process_batch(batch)
    H.append(codes[history_idx].reshape(B, max_len * ncol)); M.append(exp_mask); T.append(tgt.reshape(-1))
    if sum(len(t) for t in T) >= n_eval:
        break
L = max(h.shape[1] for h in H)                 # batches may differ in padded length: left-pad to the max
H = torch.cat([torch.nn.functional.pad(h, (L - h.shape[1], 0)) for h in H])[:n_eval]
M = torch.cat([torch.nn.functional.pad(m, (L - m.shape[1], 0)) for m in M])[:n_eval]
T = torch.cat(T)[:n_eval]


def beam_items(h, m, k):
    preds = tr.rec_model.generate(input_ids=h, attention_mask=m, num_beams=k, **tr._gen_kwargs())
    preds = preds[:, 1:].reshape(h.shape[0], k, -1)[:, :, :ncol]
    hh = torch.zeros(h.shape[0], k, dtype=torch.long, device=dev)
    for c in range(ncol):
        hh = hh * V + preds[:, :, c]
    pos = torch.searchsorted(sorted_hash, hh).clamp(max=len(sorted_hash) - 1)
    return torch.where(sorted_hash[pos] == hh, order[pos], torch.zeros_like(hh))


def user_vec(h, m):
    enc = tr.rec_model.model.encoder(input_ids=h, attention_mask=m).last_hidden_state
    mm = m.unsqueeze(-1).float()
    return tr.rec_model.mlp_layers((enc * mm).sum(1) / mm.sum(1).clamp(min=1e-9))


def dense_topk(u, k=50):
    s = torch.nn.functional.normalize(u, dim=-1) @ Zn.T
    s[:, 0] = -1e9
    return s.topk(k, dim=1).indices


def first_distinct10(items):
    """first 10 distinct non-pad items per row (beam can repeat an item when codes collide)."""
    out = []
    for row in items.tolist():
        seen, r = set(), []
        for x in row:
            if x and x not in seen:
                seen.add(x); r.append(x)
            if len(r) == 10:
                break
        out.append(r)
    return out


def recall10(lists):
    return float(np.mean([t in l for t, l in zip(T.tolist(), lists)]))


def lat(fn, reps=60):
    ts = []
    with torch.no_grad():
        for r in range(reps + 5):
            i = r % len(H)
            torch.cuda.synchronize(); t0 = _t.perf_counter()
            fn(H[i:i + 1], M[i:i + 1])
            torch.cuda.synchronize()
            if r >= 5:
                ts.append((_t.perf_counter() - t0) * 1000)
    return {'p50_ms': float(np.median(ts)), 'p99_ms': float(np.percentile(ts, 99))}


res = {'n_eval': len(T), 'item_head': has_head, 'sweep': {}}
with torch.no_grad():
    for k in beams:
        lists = []
        for i in range(0, len(H), 128):
            lists += first_distinct10(beam_items(H[i:i + 128], M[i:i + 128], k))
        res['sweep'][f'beam{k}'] = {'Recall@10': recall10(lists), **lat(lambda h, m: beam_items(h, m, k))}
        print(f'beam {k:>3}: {res["sweep"][f"beam{k}"]}', flush=True)
    dl = []
    for i in range(0, len(H), 512):
        dl += dense_topk(user_vec(H[i:i + 512], M[i:i + 512]), 10).tolist()
    res['sweep']['dense'] = {'Recall@10': recall10(dl), **lat(lambda h, m: dense_topk(user_vec(h, m)))}
    print(f'dense    : {res["sweep"]["dense"]}', flush=True)

    # ---- per-request breakdown (batch 1) ----
    res['breakdown'] = {'user_encoder': lat(user_vec)}
    u1 = user_vec(H[:1], M[:1])
    res['breakdown']['dense_topk_all_items'] = lat(lambda h, m: dense_topk(u1))
    res['breakdown'][f'beam{args.beam_size}'] = res['sweep'].get(f'beam{args.beam_size}', {})
if lgb_model and cand_npz:
    import lightgbm as lgb
    bst = lgb.Booster(model_file=lgb_model)
    z = np.load(cand_npz, allow_pickle=True)
    names = list(z['feat_names']); cols = [names.index(f) for f in bst.feature_name()]
    ts = []
    for q in range(205):
        msk = z['cands'][q] > 0
        X = z['feats'][q][msk][:, cols]
        t0 = _t.perf_counter(); bst.predict(X, num_threads=1)
        if q >= 5:
            ts.append((_t.perf_counter() - t0) * 1000)
    res['breakdown']['lightgbm_rank_one_query'] = {'p50_ms': float(np.median(ts)), 'p99_ms': float(np.percentile(ts, 99)),
                                                   'candidates': float(np.mean((z['cands'][:200] > 0).sum(1)))}
print(json.dumps(res['breakdown'], indent=1))
if out_path:
    json.dump(res, open(out_path, 'w'), indent=2)
