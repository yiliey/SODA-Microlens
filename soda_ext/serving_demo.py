"""Serving demo for the dense path: ANN index over item-head vectors, upload-time onboarding of new videos,
and query latency under concurrency (project addition). CPU only after the vectors are computed.

  1. Start from an index of videos that had training clicks (the catalog at the training cutoff).
  2. "Upload" each never-trained-on video: item head forward on CPU (content embedding -> 32-d) + index.add.
     Report per-video onboarding time, and check that a freshly added video is retrievable right away.
  3. Query latency for real test-user vectors: exact (Flat) vs HNSW, single thread, and QPS / p99 with
     concurrent requests. HNSW recall@50 against exact search.
  4. Scale check with a synthetic 1M-item catalog (real vectors + noise).
The title/cover encoders (sentence embedding, CLIP) also run once per upload; they are not timed here.
usage: same args as eval_dirA.py (item-head checkpoint) + --serve_out x.json
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import faiss
import pandas as pd
from utils import *
from trainer import Trainer
from contrastive import ItemHead
import time as _t                      # after `from utils import *`, which shadows `time`

out_path = None
if '--serve_out' in sys.argv:
    i = sys.argv.index('--serve_out'); out_path = sys.argv[i + 1]; del sys.argv[i:i + 2]

args, config = parse_args()
set_seed(config['seed'])
tr = Trainer(args, config)
tr.token_model, tr.rec_model = get_ckpt(tr.token_model, tr.rec_model, args.finetune_token_ckpt, args.finetune_rec_ckpt, args)
tr.generate_code(); tr.token_model.eval(); tr.rec_model.eval()          # codes must be built from the loaded tokenizer
dev = args.device; ncol = tr.codes.shape[1]

# item head on CPU, as an upload service would run it
sd = torch.load(args.finetune_rec_ckpt, map_location='cpu', weights_only=False)['item_head']
head = ItemHead(sd['net.0.weight'].shape[1], sd['net.3.weight'].shape[0], hidden=sd['net.0.weight'].shape[0])
head.load_state_dict(sd); head.eval()
torch.set_num_threads(1)
embs = torch.tensor(tr.item_dataset.embeddings, dtype=torch.float32)            # (N+1, D) content embeddings
with torch.no_grad():
    Zu = torch.nn.functional.normalize(head(embs), dim=-1).numpy().astype('float32')
dim = Zu.shape[1]
text = pd.read_parquet(os.path.join(args.inter_path, 'item_text.parquet')).sort_values('item_id')
seen = np.zeros(len(Zu), bool); seen[text.item_id.values] = text[args.seen_col].values.astype(bool)
old_ids = np.flatnonzero(seen); new_ids = np.flatnonzero(~seen & (np.arange(len(Zu)) > 0))

# user vectors for test queries (GPU, offline here; the per-request encoder cost is in latency_breakdown.py)
U = []
with torch.no_grad():
    for batch in tr.test_dataloader:
        history_idx, _, _, _, _, exp_mask, B, max_len, _ = tr.process_batch(batch)
        h = tr.codes[history_idx].reshape(B, max_len * ncol)
        enc = tr.rec_model.model.encoder(input_ids=h, attention_mask=exp_mask).last_hidden_state
        m = exp_mask.unsqueeze(-1).float()
        U.append(tr.rec_model.mlp_layers((enc * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu())
        if sum(len(x) for x in U) >= 5000:
            break
U = torch.nn.functional.normalize(torch.cat(U)[:5000], dim=-1).numpy().astype('float32')
assert len({tuple(np.round(r, 3)) for r in U[:200]}) > 150, 'user vectors collapsed: codes not generated?'
res = {'items_old': int(len(old_ids)), 'items_new': int(len(new_ids)), 'dim': dim, 'queries': len(U)}
print(res, flush=True)
faiss.omp_set_num_threads(1)


def pct(ts):
    ts = np.array(ts)
    return {'p50_ms': float(np.median(ts)), 'p99_ms': float(np.percentile(ts, 99)), 'mean_ms': float(ts.mean())}


def make(kind):
    if kind == 'flat':
        return faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    ix = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT); ix.hnsw.efConstruction = 80
    return faiss.IndexIDMap2(ix)


# ---- 1+2: onboarding ----
for kind in ['flat', 'hnsw']:
    ix = make(kind); ix.add_with_ids(Zu[old_ids], old_ids.astype('int64'))
    before = ix.search(U, 10)[1]
    ts_head, ts_add = [], []
    with torch.no_grad():
        for j in new_ids:
            t0 = _t.perf_counter(); v = torch.nn.functional.normalize(head(embs[j:j + 1]), dim=-1).numpy()
            t1 = _t.perf_counter(); ix.add_with_ids(v, np.array([j], dtype='int64')); t2 = _t.perf_counter()
            ts_head.append((t1 - t0) * 1000); ts_add.append((t2 - t1) * 1000)
    after = ix.search(U, 10)[1]
    # freshness check: the most recently added video is returned for its own vector
    last = int(new_ids[-1]); found = int(ix.search(Zu[last:last + 1], 1)[1][0, 0]) == last
    res[f'onboard_{kind}'] = {'item_head_cpu': pct(ts_head), 'index_add': pct(ts_add),
                              'new_share_top10_before': float(np.isin(before, new_ids).mean()),
                              'new_share_top10_after': float(np.isin(after, new_ids).mean()),
                              'last_added_retrievable': found}
    print(kind, json.dumps(res[f'onboard_{kind}']), flush=True)

# ---- 3: query latency (full catalog) ----
all_ids = np.arange(1, len(Zu)).astype('int64')
exact = make('flat'); exact.add_with_ids(Zu[1:], all_ids)
gt = exact.search(U, 50)[1]
hn = make('hnsw'); hn.add_with_ids(Zu[1:], all_ids)


def single_latency(ix, n=3000):
    ts = []
    for q in U[:n]:
        t0 = _t.perf_counter(); ix.search(q[None], 50); ts.append((_t.perf_counter() - t0) * 1000)
    return pct(ts)


def concurrent(ix, workers, n=5000):
    def one(q):
        t0 = _t.perf_counter(); ix.search(q[None], 50); return (_t.perf_counter() - t0) * 1000
    t0 = _t.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        ts = list(ex.map(one, U[:n]))
    return {**pct(ts), 'qps': n / (_t.perf_counter() - t0), 'workers': workers}


res['query_flat'] = {'single': single_latency(exact), 'concurrent8': concurrent(exact, 8)}
res['query_hnsw'] = {}
for ef in [16, 32, 64]:
    faiss.downcast_index(hn.index).hnsw.efSearch = ef
    I = hn.search(U, 50)[1]
    rec = float(np.mean([len(set(a) & set(b)) / 50 for a, b in zip(I, gt)]))
    res['query_hnsw'][f'ef{ef}'] = {'recall@50_vs_exact': rec, 'single': single_latency(hn), 'concurrent8': concurrent(hn, 8)}
    print('hnsw ef', ef, json.dumps(res['query_hnsw'][f'ef{ef}']), flush=True)
print('flat', json.dumps(res['query_flat']), flush=True)

# ---- 4: synthetic 1M-item catalog ----
rng = np.random.RandomState(0)
NBIG = 50_000 if os.environ.get('SMOKE') else 1_000_000          # SMOKE=1: quick functional check only
big = np.repeat(Zu[1:], int(np.ceil(NBIG / (len(Zu) - 1))), 0)[:NBIG]
big = big + 0.05 * rng.randn(*big.shape).astype('float32'); faiss.normalize_L2(big)
bf = faiss.IndexFlatIP(dim); bf.add(big)
t0 = _t.perf_counter()
bh = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT); bh.hnsw.efConstruction = 80
faiss.omp_set_num_threads(16); bh.add(big); build_s = _t.perf_counter() - t0; faiss.omp_set_num_threads(1)
bh.hnsw.efSearch = 64
Q = U[:1000]; gtb = bf.search(Q, 50)[1]; Ib = bh.search(Q, 50)[1]
res['scale_1M' if NBIG == 1_000_000 else 'scale_smoke'] = {'flat_single': single_latency(bf, 300), 'hnsw_ef64_single': single_latency(bh, 1000),
                   'hnsw_build_s_16threads': build_s,
                   'hnsw_recall@50_vs_exact': float(np.mean([len(set(a) & set(b)) / 50 for a, b in zip(Ib, gtb)])),
                   'index_memory_MB_flat': big.nbytes / 2**20}
print('scale', NBIG, json.dumps(res.get('scale_1M', res.get('scale_smoke'))), flush=True)
if out_path:
    json.dump(res, open(out_path, 'w'), indent=2)
