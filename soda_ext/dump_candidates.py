"""Multi-channel candidate generation + feature dump for the LightGBM ranker (project addition).

For every valid/test query we build up to M candidates from several recall channels:
  beam      : items of the generative model's beam search (30)
  pop_all   : most-clicked items in the previous 1 hour (50, seen or unseen)
  pop_new   : most-clicked UNSEEN items in the previous 1 hour (30)
  pop_new_L1: most-clicked UNSEEN items in the previous 6 hours, inside the user's top-3 first-code regions (20)
  region_new: UNSEEN items inside the top-5 two-code regions, closest to the user vector (20)
  user_new  : UNSEEN items over the whole catalogue, highest cosine to the user vector (20)
  <extra>   : top-30 of other recall models (e.g. SASRec, hybrid two-tower), from --extra_cands
              "name:dir,name:dir" where dir holds {valid,test}_top50.npz written by scripts/baselines_seq.py
and compute one feature vector per (query, candidate). Label = candidate is the clicked item.
All popularity features use only clicks before the query's hour (see popularity.py).

Output: <out_dir>/<split>.npz with cands (Q, M) int32 (0 = padding), feats (Q, M, F) float32,
        targets, groups, users, ts, feat_names.
"""
from datetime import datetime
from utils import *
from trainer import Trainer
from popularity import HourlyPop
from eval_dirA import first_distinct
from contrastive import score_items, user_space_item_vectors
import time as _time

FEATS = ['beam_rank', 'l1_rank', 'l2_rank',                       # generative model
         'pop_1h', 'pop_6h', 'pop_24h', 'pop_total', 'pop_1h_rel', 'age_h',   # popularity / freshness
         'seen',                                                  # had training interactions
         'd_user', 'cos_user', 'd_last', 'd_hist',                # content / user-vector distances
         'in_hist', 'hist_len']
CH = [('pop_all', 50), ('pop_new', 30), ('pop_new_L1', 20), ('region_new', 20), ('user_new', 20)]


def topk_items(score, k):
    top = score.topk(k, 1)
    return torch.where(torch.isfinite(top.values), top.indices, torch.zeros_like(top.indices))


def main():
    args, config = parse_args()
    args.now = 'dump_' + datetime.now().strftime('%Y-%m-%d_%H:%M:%S')
    set_seed(config['seed'])
    tr = Trainer(args, config)
    tr.token_model, tr.rec_model = get_ckpt(tr.token_model, tr.rec_model, args.finetune_token_ckpt, args.finetune_rec_ckpt, args)
    tr.generate_code()
    tr.token_model.eval(); tr.rec_model.eval()
    dev = args.device
    os.makedirs(args.cand_out, exist_ok=True)

    codes = tr.codes.clone()
    ncol, V, N1 = codes.shape[1], args.vocab_size, codes.shape[0]
    item_p1, item_p2 = codes[:, 0], codes[:, 0] * V + codes[:, 1]
    code_hash = torch.zeros(N1, dtype=torch.long, device=dev)
    for c in range(ncol):
        code_hash = code_hash * V + codes[:, c]
    code_hash[0] = -1
    order = code_hash.argsort(); sorted_hash = code_hash[order]
    with torch.no_grad():
        embs = torch.tensor(tr.item_dataset.embeddings, dtype=torch.float32, device=dev)
        Z = tr.token_model.encoder(embs)
    Zu, has_head = user_space_item_vectors(args.finetune_rec_ckpt, embs, Z, dev)   # scored against the user vector
    print(f"user-vector item side: {'trained item head' if has_head else 'tokenizer encoder (frozen)'}")
    text = pd.read_parquet(os.path.join(args.inter_path, 'item_text.parquet')).sort_values('item_id')
    seen = torch.zeros(N1, dtype=torch.bool, device=dev)
    seen[1:] = torch.tensor(text[args.seen_col].values.astype(bool), device=dev)

    splits = [('valid', tr.validation_dataloader), ('test', tr.test_dataloader)]
    dfs = {sp: pd.read_parquet(dl.dataset.inter_path) for sp, dl in splits}
    pop = HourlyPop(args.pairs_csv, os.path.join(args.inter_path, 'item_map.parquet'), N1,
                    start_ms=min(d.ts.min() for d in dfs.values()))
    extras = []                                                # (name, {split: top50 array})
    for spec in filter(None, args.extra_cands.split(',')):
        nm, d = spec.split(':')
        tops = {}
        for sp, _ in splits:
            z = np.load(os.path.join(d, f'{sp}_top50.npz'), allow_pickle=True)
            assert (z['targets'] == dfs[sp].target.values).all(), f'{nm}: row order mismatch'
            tops[sp] = torch.tensor(z['top'])
        extras.append((nm, tops))
    feat_names = FEATS + [f'{nm}_rank' for nm, _ in extras] + ['ch_user', 'ch_other']   # ch_*: provenance, not ranker features
    N_EXTRA = 30
    M = args.beam_size + sum(k for _, k in CH) + N_EXTRA * len(extras)

    for split, dl in splits:
        df, off, t0 = dfs[split], 0, _time.time()
        all_c, all_f = [], []
        with torch.no_grad():
            for bi, batch in enumerate(dl):
                history_idx, _, tgt, _, _, exp_mask, B, max_len, _ = tr.process_batch(batch)
                assert (df.target.values[off:off + B] == tgt.cpu().numpy()).all(), 'row order mismatch'
                ts_b = df.ts.values[off:off + B]; off += B
                hist = tr.codes[history_idx].reshape(B, max_len * ncol)
                preds = tr.rec_model.generate(input_ids=hist, attention_mask=exp_mask,
                                              num_beams=args.beam_size, **tr._gen_kwargs())
                preds = preds[:, 1:].reshape(B, args.beam_size, -1)[:, :, :ncol]
                h = torch.zeros(B, args.beam_size, dtype=torch.long, device=dev)
                for c in range(ncol):
                    h = h * V + preds[:, :, c]
                pos = torch.searchsorted(sorted_hash, h).clamp(max=len(sorted_hash) - 1)
                beam_items = torch.where(sorted_hash[pos] == h, order[pos], torch.zeros_like(h))

                # ---- dense (B, N+1) feature maps ----
                bp1, bp2 = preds[:, :, 0], preds[:, :, 0] * V + preds[:, :, 1]
                big = float(args.beam_size + 1)
                r_full = torch.full((B, N1), big, device=dev)
                r1 = torch.full((B, N1), big, device=dev); r2 = r1.clone()
                for j in reversed(range(args.beam_size)):          # reversed so the best (smallest) rank wins
                    r_full.scatter_(1, beam_items[:, j:j + 1], float(j + 1))
                    r1 = torch.where(item_p1[None] == bp1[:, j:j + 1], float(j + 1), r1)
                    r2 = torch.where(item_p2[None] == bp2[:, j:j + 1], float(j + 1), r2)
                p1, p6, p24 = (pop.counts(ts_b, w).to(dev) for w in (1, 6, 24))
                ptot = pop.total_before(ts_b).to(dev)
                p1rel = p1 / p1.max(1, keepdim=True).values.clamp(min=1)
                age = pop.age_hours(ts_b).to(dev)
                enc = tr.rec_model.model.encoder(input_ids=hist, attention_mask=exp_mask).last_hidden_state
                m = exp_mask.unsqueeze(-1).float()
                u = tr.rec_model.mlp_layers((enc * m).sum(1) / m.sum(1).clamp(min=1e-9))
                hm = (history_idx > 0).float().unsqueeze(-1)
                d_u = torch.cdist(u, Zu) ** 2
                cos_u = score_items(u, Zu, 'cos')
                d_last = torch.cdist(Z[history_idx[:, -1]], Z) ** 2
                d_hist = torch.cdist((Z[history_idx] * hm).sum(1) / hm.sum(1).clamp(min=1), Z) ** 2
                in_hist = torch.zeros(B, N1, device=dev).scatter_(1, history_idx, 1.0)
                hlen = (history_idx > 0).sum(1, keepdim=True).float().expand(B, N1)
                dense = [r_full, r1, r2, p1, p6, p24, ptot, p1rel, age,
                         seen[None].float().expand(B, N1), d_u, cos_u, d_last, d_hist, in_hist, hlen]
                extra_parts = []
                for nm, tops in extras:
                    t50 = tops[split][off - B:off].to(dev)                  # off already advanced by B
                    rk = torch.full((B, N1), 51.0, device=dev)
                    rk.scatter_(1, t50.flip(1), torch.arange(50, 0, -1, device=dev, dtype=torch.float).expand(B, 50))
                    dense.append(rk)
                    extra_parts.append(t50[:, :N_EXTRA])

                # ---- recall channels ----
                ninf = -float('inf')
                unseen_ok = ~seen[None, :]
                keep1 = first_distinct(bp1, 3)
                cand1 = ((item_p1[None, :, None] == bp1[:, None, :]) & keep1[:, None, :]).any(-1)
                keep2 = first_distinct(bp2, 5)
                cand2 = ((item_p2[None, :, None] == bp2[:, None, :]) & keep2[:, None, :]).any(-1)
                chans = {
                    'pop_all': p1.masked_fill(p1 <= 0, ninf),
                    'pop_new': p1.masked_fill((p1 <= 0) | ~unseen_ok, ninf),
                    'pop_new_L1': p6.masked_fill((p6 <= 0) | ~unseen_ok | ~cand1, ninf),
                    'region_new': (-d_u).masked_fill(~unseen_ok | ~cand2, ninf),
                    'user_new': cos_u.masked_fill(~unseen_ok, ninf),
                }
                ch_tops = [topk_items(chans[name].index_fill(1, torch.tensor([0], device=dev), ninf), k) for name, k in CH]
                parts = [beam_items] + ch_tops + extra_parts
                # provenance: did the candidate come from a user-vector channel, and/or from any other channel?
                ch_user = torch.zeros(B, N1, device=dev); ch_other = torch.zeros(B, N1, device=dev)
                for (name, _), t in zip(CH, ch_tops):
                    (ch_user if name in ('region_new', 'user_new') else ch_other).scatter_(1, t, 1.0)
                for t in [beam_items] + extra_parts:
                    ch_other.scatter_(1, t, 1.0)
                dense += [ch_user, ch_other]
                cand = torch.cat(parts, 1)                             # (B, M)
                cand, _ = cand.sort(1)
                dup = torch.zeros_like(cand, dtype=torch.bool); dup[:, 1:] = cand[:, 1:] == cand[:, :-1]
                cand = cand.masked_fill(dup, 0)
                feats = torch.stack([f.gather(1, cand) for f in dense], -1)   # (B, M, F)
                all_c.append(cand.int().cpu()); all_f.append(feats.cpu())
                if bi % 100 == 0:
                    print(f"  {split} batch {bi}/{len(dl)}  {_time.time() - t0:.0f}s", flush=True)
        assert off == len(df)
        cands = torch.cat(all_c).numpy(); feats = torch.cat(all_f).numpy()
        cov = (cands == df.target.values[:, None]).any(1)
        g = df.group.astype(str).values if 'group' in df else np.array(['all'] * len(df))
        print(f"[{split}] candidates per query (non-pad) mean={np.mean((cands > 0).sum(1)):.1f}; "
              f"target coverage all={cov.mean():.4f} " +
              " ".join(f"{x}={cov[g == x].mean():.4f}" for x in ['new', 'cold', 'hot'] if (g == x).any()))
        np.savez(os.path.join(args.cand_out, f'{split}.npz'), cands=cands, feats=feats,
                 targets=df.target.values, groups=g, users=df.user.values, ts=df.ts.values,
                 feat_names=np.array(feat_names))


if __name__ == '__main__':
    main()
