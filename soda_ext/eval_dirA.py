"""Direction A + hybrid ranking (project addition). Inference only, no retraining.

Problem: the decoder only writes code tuples it has seen as targets, so never-seen (new) items are
never recommended (new-item Recall = 0). SODA trains a user vector in the tokenizer's latent space
(MLP output `token_input`) but drops it at inference.

Variants (all share the same beams, computed once per batch):
  beam              original ranking: items of the beam-search codes, in beam order
  A_L2P5_<s>        pure direction A: candidates = items whose first 2 codes match one of the first 5
                    distinct 2-code prefixes in the beams; ranked by scorer <s>
  H<f>_<s>          hybrid: keep the beam list, but give a fraction f of the top-K slots (at the end)
                    to UNSEEN items (no training interactions) from the same regions, ranked by <s>
Scorers <s> for items inside the region (all in the tokenizer latent space z):
  u     SODA user vector (MLP over mean-pooled encoder states), -squared L2 <- the thing we test
  ucos  same vector, cosine similarity (the contrastive loss trains cosine)
G_<s>               user vector alone, ranked over ALL items
HG0.2_<s>           beam list, 20% of slots = closest UNSEEN items over the whole catalogue
  last  content similarity to the user's most recent item               <- simple content baseline
  hist  similarity to the mean of the user's history items              <- simple content baseline
  rand  random order inside the region                                  <- "region only" control
Popularity variants (direction 1 & 2; uses other users' real-time clicks -> report separately):
  P<W>h_glob_<f>    slots filled with the most-clicked UNSEEN items in the previous W hours (all items)
  P<W>h_L1_<f>      same, but items in the user's top-3 first-code regions (from the beams) come first
  P<W>h_L2_<f>      same, restricted to the top-5 two-code regions first
"Unseen" uses the item_text column given by --seen_col (in_train for tuning, in_train_refit for refit).
Metrics are per-sample means; lists are built separately for each K.
"""
from datetime import datetime
import json
from utils import *
from trainer import Trainer
import time as _time
from popularity import HourlyPop
from contrastive import score_items, user_space_item_vectors

KS = [10, 20]
L_PREFIX, N_PREFIX = 2, 5
FRACS = [0.2, 0.5]
POP_WINDOWS = [1, 6]          # hours
N_PREFIX_L1 = 3


def first_distinct(bp, P):
    """bp: (B, beams) prefix ids in beam order -> bool (B, beams): first occurrence AND among first P distinct."""
    B, n = bp.shape
    earlier = torch.ones(n, n, dtype=torch.bool, device=bp.device).tril(-1)       # [i, j] = j < i
    dup = ((bp[:, :, None] == bp[:, None, :]) & earlier).any(-1)                 # seen at an earlier beam
    first = ~dup
    return first & (first.long().cumsum(1) <= P)


def topk_finite(score, k):
    top = score.topk(k, 1)
    return torch.where(torch.isfinite(top.values), top.indices, torch.zeros_like(top.indices))


def rank_in(lists, target):
    """lists: (B, K) item ids (0 = empty slot); target: (B,) -> 1-based rank, 0 if absent."""
    hit = lists == target[:, None]
    return torch.where(hit.any(1), hit.float().argmax(1) + 1, torch.zeros_like(target))


def report(ranks_by_k, groups):
    out = {}
    for g in ['all', 'new', 'cold', 'hot']:
        if g != 'all' and groups is None:
            continue
        m = np.ones(len(ranks_by_k[KS[0]]), bool) if g == 'all' else (groups == g)
        if not m.any():
            continue
        row = {'n': int(m.sum())}
        for k in KS:
            r = ranks_by_k[k][m]
            hit = (r > 0) & (r <= k)
            gain = np.zeros(len(r)); gain[hit] = 1 / np.log2(r[hit] + 1)
            row[f'Recall@{k}'] = float(hit.mean()); row[f'NDCG@{k}'] = float(gain.mean())
        out[g] = row
    return out


def main():
    args, config = parse_args()
    args.now = 'dirA_' + datetime.now().strftime('%Y-%m-%d_%H:%M:%S')
    set_seed(config['seed'])
    tr = Trainer(args, config)
    tr.token_model, tr.rec_model = get_ckpt(tr.token_model, tr.rec_model, args.finetune_token_ckpt, args.finetune_rec_ckpt, args)
    tr.generate_code()
    tr.token_model.eval(); tr.rec_model.eval()
    dev = args.device
    g = torch.Generator(device=dev).manual_seed(args.seed)

    # ---- item side ----
    codes = tr.codes.clone()                                   # (N+1, C); C = 4 with collision_layer
    ncol, V = codes.shape[1], args.vocab_size
    item_prefix = codes[:, 0] * V + codes[:, 1]                # 2-code prefix id per item
    code_hash = torch.zeros(codes.shape[0], dtype=torch.long, device=dev)
    for c in range(ncol):
        code_hash = code_hash * V + codes[:, c]                # unique id of a full code tuple
    code_hash[0] = -1
    order = code_hash.argsort(); sorted_hash = code_hash[order]
    with torch.no_grad():
        embs = torch.tensor(tr.item_dataset.embeddings, dtype=torch.float32, device=dev)
        Z = tr.token_model.encoder(embs)                       # item vectors in the tokenizer latent space
    Zu, has_head = user_space_item_vectors(args.finetune_rec_ckpt, embs, Z, dev)   # scored against the user vector
    print(f"user-vector item side: {'trained item head' if has_head else 'tokenizer encoder (frozen)'}")
    text = pd.read_parquet(os.path.join(args.inter_path, 'item_text.parquet')).sort_values('item_id')
    seen = torch.zeros(codes.shape[0], dtype=torch.bool, device=dev)
    seen[1:] = torch.tensor(text[args.seen_col].values.astype(bool), device=dev)
    print(f"items={codes.shape[0]-1}  seen ({args.seen_col})={int(seen.sum())}  unseen={int((~seen).sum())-1}")
    item_p1 = codes[:, 0]
    split_df = {sp: pd.read_parquet(dl.dataset.inter_path, columns=['target', 'ts'])
                for sp, dl in [('valid', tr.validation_dataloader), ('test', tr.test_dataloader)]}
    split_ts = {sp: d.ts.values for sp, d in split_df.items()}
    pop = HourlyPop(args.pairs_csv, os.path.join(args.inter_path, 'item_map.parquet'), codes.shape[0],
                    start_ms=min(v.min() for v in split_ts.values()))

    results = {}
    for split, dl in [('valid', tr.validation_dataloader), ('test', tr.test_dataloader)]:
        t0 = _time.time()
        R = {}                                                # name -> {K: [rank tensors]}
        ts_all, off = split_ts[split], 0

        def put(name, lists_by_k, tgt):
            for k, lst in lists_by_k.items():
                R.setdefault(name, {}).setdefault(k, []).append(rank_in(lst, tgt).cpu())

        with torch.no_grad():
            for bi, batch in enumerate(dl):
                history_idx, _, tgt, _, _, exp_mask, B, max_len, _ = tr.process_batch(batch)
                assert (split_df[split].target.values[off:off + B] == tgt.cpu().numpy()).all(), 'row order mismatch'
                ts_b = ts_all[off:off + B]; off += B
                hist = tr.codes[history_idx].reshape(B, max_len * ncol)
                preds = tr.rec_model.generate(input_ids=hist, attention_mask=exp_mask,
                                              num_beams=args.beam_size, **tr._gen_kwargs())
                preds = preds[:, 1:].reshape(B, args.beam_size, -1)[:, :, :ncol]

                # beam codes -> item ids (codes are unique per item with the collision layer)
                h = torch.zeros(B, args.beam_size, dtype=torch.long, device=dev)
                for c in range(ncol):
                    h = h * V + preds[:, :, c]
                pos = torch.searchsorted(sorted_hash, h).clamp(max=len(sorted_hash) - 1)
                beam_items = torch.where(sorted_hash[pos] == h, order[pos], torch.zeros_like(h))
                put('beam', {k: beam_items[:, :k] for k in KS}, tgt)

                # candidate regions: first N_PREFIX distinct 2-code prefixes among the beams
                bp = preds[:, :, 0] * V + preds[:, :, 1]
                keep = first_distinct(bp, N_PREFIX)
                cand = ((item_prefix[None, :, None] == bp[:, None, :]) & keep[:, None, :]).any(-1)  # (B, N+1)
                cand[:, 0] = False

                # scorers
                enc = tr.rec_model.model.encoder(input_ids=hist, attention_mask=exp_mask).last_hidden_state
                m = exp_mask.unsqueeze(-1).float()
                u = tr.rec_model.mlp_layers((enc * m).sum(1) / m.sum(1).clamp(min=1e-9))
                hmask = (history_idx > 0).float().unsqueeze(-1)
                hist_mean = (Z[history_idx] * hmask).sum(1) / hmask.sum(1).clamp(min=1)
                scores = {'u': -torch.cdist(u, Zu) ** 2,
                          'ucos': score_items(u, Zu, 'cos'),
                          'last': -torch.cdist(Z[history_idx[:, -1]], Z) ** 2,
                          'hist': -torch.cdist(hist_mean, Z) ** 2,
                          'rand': torch.rand(B, Z.shape[0], device=dev, generator=g)}

                # user vector alone over ALL items, and hybrid slots filled with the closest UNSEEN items globally
                for sname in ('u', 'ucos'):
                    sc_all = scores[sname].clone(); sc_all[:, 0] = -float('inf')
                    put(f'G_{sname}', {k: sc_all.topk(k, 1).indices for k in KS}, tgt)
                    g_new = topk_finite(sc_all.masked_fill(seen[None, :], -float('inf')), max(KS))
                    put(f'HG0.2_{sname}', {k: torch.cat([beam_items[:, :k - int(round(0.2 * k))],
                                                         g_new[:, :int(round(0.2 * k))]], 1) for k in KS}, tgt)
                for sname, sc in scores.items():
                    region = sc.masked_fill(~cand, -float('inf'))
                    top = region.topk(max(KS), 1)
                    a_items = torch.where(torch.isfinite(top.values), top.indices, torch.zeros_like(top.indices))
                    put(f'A_L2P5_{sname}', {k: a_items[:, :k] for k in KS}, tgt)
                    un = region.masked_fill(seen[None, :], -float('inf')).topk(max(KS), 1)
                    un_items = torch.where(torch.isfinite(un.values), un.indices, torch.zeros_like(un.indices))
                    for f in FRACS:
                        lists, front = {}, {}
                        for k in KS:
                            s = int(round(f * k))
                            lists[k] = torch.cat([beam_items[:, :k - s], un_items[:, :s]], 1)
                            front[k] = torch.cat([un_items[:, :s], beam_items[:, :k - s]], 1)
                        put(f'H{f}_{sname}', lists, tgt)
                # ---- popularity-filled slots (direction 1: global, direction 2: personalised by region) ----
                bp1 = preds[:, :, 0]
                keep1 = first_distinct(bp1, N_PREFIX_L1)
                cand1 = ((item_p1[None, :, None] == bp1[:, None, :]) & keep1[:, None, :]).any(-1)
                for W in POP_WINDOWS:
                    c = pop.counts(ts_b, W).to(dev)
                    ok = (c > 0) & ~seen[None, :]
                    ok[:, 0] = False
                    for rname, boost in [('glob', None), ('L1', cand1), ('L2', cand)]:
                        sc = c if boost is None else c + 1e6 * boost.float()
                        top = sc.masked_fill(~ok, -float('inf')).topk(max(KS), 1)
                        p_items = torch.where(torch.isfinite(top.values), top.indices, torch.zeros_like(top.indices))
                        for f in FRACS:
                            put(f'P{W}h_{rname}_{f}', {k: torch.cat([beam_items[:, :k - int(round(f * k))],
                                                                    p_items[:, :int(round(f * k))]], 1) for k in KS}, tgt)
                if bi % 100 == 0:
                    print(f"  {split} batch {bi}/{len(dl)}  {_time.time() - t0:.0f}s", flush=True)

        n = sum(len(x) for x in R['beam'][KS[0]])
        groups = load_eval_groups(dl.dataset.inter_path, n)
        results[split] = {name: report({k: torch.cat(v).numpy() for k, v in byk.items()}, groups)
                          for name, byk in R.items()}
        assert off == len(ts_all), (off, len(ts_all))
        print(f"\n=== {split} ({_time.time() - t0:.0f}s)  Recall@10 / Recall@20 by group")
        print(f"{'variant':<16}" + "".join(f"{gname:>18}" for gname in ['all', 'new', 'cold', 'hot']))
        for name, rep in results[split].items():
            print(f"{name:<16}" + "".join(
                f"{rep[gname]['Recall@10']:>9.4f}/{rep[gname]['Recall@20']:<8.4f}" if gname in rep else f"{'':>18}"
                for gname in ['all', 'new', 'cold', 'hot']), flush=True)
    if args.dirA_out:
        os.makedirs(os.path.dirname(args.dirA_out) or '.', exist_ok=True)
        json.dump(results, open(args.dirA_out, 'w'), indent=2)


if __name__ == '__main__':
    main()
