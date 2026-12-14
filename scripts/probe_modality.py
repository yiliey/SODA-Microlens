"""Zero-training probe: does an item-feature modality carry signal for NEW videos beyond titles?
user vector = mean of (L2-normalized) history item vectors; score = cosine to every item; R@10/R@50 by group.
Two candidate pools: all items, and unseen-only (items with no training interactions -> pure cold-start ranking).
Features: --feat name=path.npy, each an (N+1, d) float array aligned to our item_id (row 0 = padding).
Concatenation a+b = per-modality L2-normalize then concat (equal weight)."""
import argparse, json, numpy as np, pandas as pd, torch
p = argparse.ArgumentParser()
p.add_argument("--data", default="/workspace/soda-project/SODA/data/soda_time")
p.add_argument("--feat", action="append", required=True)
p.add_argument("--combo", action="append", default=[])
p.add_argument("--out", required=True)
a = p.parse_args()
dev = "cuda"
F = {}
for s in a.feat:
    n, path = s.split("=")
    x = torch.tensor(np.load(path), dtype=torch.float32, device=dev)
    F[n] = torch.nn.functional.normalize(x, dim=-1)
for c in a.combo:
    F[c] = torch.nn.functional.normalize(torch.cat([F[k] for k in c.split("+")], 1), dim=-1)
txt = pd.read_parquet(f"{a.data}/item_text.parquet").sort_values("item_id")
unseen = torch.ones(len(txt) + 1, dtype=torch.bool, device=dev); unseen[0] = False
unseen[1:] = torch.tensor(~txt.in_train.values.astype(bool), device=dev)
res = {}
for split in ["valid", "test"]:
    d = pd.read_parquet(f"{a.data}/{split}.parquet")
    L = max(len(h) for h in d.history)
    H = np.zeros((len(d), L), dtype=np.int64)
    for i, h in enumerate(d.history): H[i, :len(h)] = h
    H = torch.tensor(H, device=dev); T = torch.tensor(d.target.values, device=dev); G = d.group.values
    for name, E in F.items():
        for pool in ["all", "unseen"]:
            ranks = []
            for i in range(0, len(d), 2048):
                h = H[i:i+2048]; m = (h > 0).float().unsqueeze(-1)
                u = torch.nn.functional.normalize((E[h] * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)
                s = u @ E.T; s[:, 0] = -9
                if pool == "unseen": s[:, ~unseen] = -9
                t = T[i:i+2048]
                ranks.append((s > s.gather(1, t[:, None])).sum(1) + 1)
            r = torch.cat(ranks).cpu().numpy()
            for g in ["all", "new", "cold", "hot"]:
                mk = np.ones(len(r), bool) if g == "all" else G == g
                if pool == "unseen" and g in ("all", "hot", "cold"): continue
                res[f"{split}/{name}/{pool}/{g}"] = {"R@10": float((r[mk] <= 10).mean()), "R@50": float((r[mk] <= 50).mean()), "n": int(mk.sum())}
            print(split, name, pool, {g: round(res[k]["R@10"], 4) for k in res for g in [k.split("/")[-1]] if k.startswith(f"{split}/{name}/{pool}/")}, flush=True)
json.dump(res, open(a.out, "w"), indent=2)
