"""Inference latency: generative beam search vs. user-vector dense retrieval (item head), same model and GPU.

Both paths start from the same history codes. Dense path = encoder forward + pooling MLP + one matmul over all
item vectors (precomputed offline by the item head) + top-k. Beam path = HF generate with constrained decoding.
Reports median / p95 ms per request at batch size 1 and per-query ms at batch 256.
usage: same args as eval_dirA.py (finetune_token_ckpt / finetune_rec_ckpt / beam_size ...) + --bench_out x.json
"""
import json, time, sys
import numpy as np
import torch
from utils import *
from trainer import Trainer
from contrastive import user_space_item_vectors
import time as _t

out_path = None
if '--bench_out' in sys.argv:
    i = sys.argv.index('--bench_out'); out_path = sys.argv[i + 1]; del sys.argv[i:i + 2]

args, config = parse_args()
set_seed(config['seed'])
tr = Trainer(args, config)
tr.token_model, tr.rec_model = get_ckpt(tr.token_model, tr.rec_model, args.finetune_token_ckpt, args.finetune_rec_ckpt, args)
tr.generate_code(); tr.token_model.eval(); tr.rec_model.eval()
dev = args.device; ncol = tr.codes.shape[1]
with torch.no_grad():
    embs = torch.tensor(tr.item_dataset.embeddings, dtype=torch.float32, device=dev)
    Z = tr.token_model.encoder(embs)
    Zu, has_head = user_space_item_vectors(args.finetune_rec_ckpt, embs, Z, dev)   # offline, not timed
Zn = torch.nn.functional.normalize(Zu, dim=-1)
print(f"items={Zu.shape[0]-1} dim={Zu.shape[1]} item_head={has_head} beam={args.beam_size}", flush=True)

batch = next(iter(tr.test_dataloader))
history_idx, _, _, _, _, exp_mask, B, max_len, _ = tr.process_batch(batch)
hist_all = tr.codes[history_idx].reshape(B, max_len * ncol)


def beam(h, m):
    return tr.rec_model.generate(input_ids=h, attention_mask=m, num_beams=args.beam_size, **tr._gen_kwargs())


def dense(h, m, k=50):
    enc = tr.rec_model.model.encoder(input_ids=h, attention_mask=m).last_hidden_state
    mm = m.unsqueeze(-1).float()
    u = tr.rec_model.mlp_layers((enc * mm).sum(1) / mm.sum(1).clamp(min=1e-9))
    s = torch.nn.functional.normalize(u, dim=-1) @ Zn.T
    s[:, 0] = -1e9
    return s.topk(k, dim=1).indices


def timeit(fn, bs, reps):
    ts = []
    with torch.no_grad():
        for r in range(reps + 3):
            i = (r * bs) % (B - bs + 1)
            h, m = hist_all[i:i + bs], exp_mask[i:i + bs]
            torch.cuda.synchronize(); t = _t.perf_counter()
            fn(h, m)
            torch.cuda.synchronize()
            if r >= 3:                                      # warm-up
                ts.append((_t.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return {'bs': bs, 'median_ms': float(np.median(ts)), 'p95_ms': float(np.percentile(ts, 95)),
            'per_query_ms': float(np.median(ts) / bs)}


res = {}
for name, fn in [('beam', beam), ('dense', dense)]:
    res[name] = {'bs1': timeit(fn, 1, 100), f'bs{min(256, B)}': timeit(fn, min(256, B), 10)}
    print(name, json.dumps(res[name]), flush=True)
res['speedup_bs1'] = res['beam']['bs1']['median_ms'] / res['dense']['bs1']['median_ms']
print(f"speedup (bs=1, median): {res['speedup_bs1']:.1f}x")
if out_path:
    json.dump(res, open(out_path, 'w'), indent=2)
