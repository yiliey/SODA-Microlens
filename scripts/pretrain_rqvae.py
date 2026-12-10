"""Pretrain SODA's RQ-VAE tokenizer on item embeddings; keep the lowest-collision checkpoint.
Run from the SODA repo root so `models.rqvae` imports.
Usage: python pretrain_rqvae.py --emb_path X --out models/pretrained/best_collision_model.pth
       [--item_text DIR/item_text.parquet --mask_col in_train]   # train only on items seen in training
With a mask, codebooks are fit only on training items (no peeking at new items); collision rate used
for checkpoint selection is measured on training items, and the rate over all items is printed too.
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.getcwd())
from models.rqvae import RQVAE

p = argparse.ArgumentParser()
p.add_argument("--emb_path", required=True)
p.add_argument("--out", required=True)
p.add_argument("--epochs", type=int, default=10000)
p.add_argument("--batch_size", type=int, default=1024)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--weight_decay", type=float, default=1e-4)
p.add_argument("--e_dim", type=int, default=32)
p.add_argument("--layers", type=int, nargs="+", default=[512, 256, 128, 64])
p.add_argument("--num_emb_list", type=int, nargs="+", default=[256, 256, 256])
p.add_argument("--sk_epsilons", type=float, nargs="+", default=[0.0, 0.0, 0.003])
p.add_argument("--eval_every", type=int, default=50)
p.add_argument("--seed", type=int, default=2025)
p.add_argument("--item_text", default="", help="item_text.parquet with a boolean mask column")
p.add_argument("--device", default="cuda")
p.add_argument("--mask_col", default="", help="e.g. in_train or in_train_refit")
a = p.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
X = np.stack(pd.read_parquet(a.emb_path)["embedding"].values).astype(np.float32)
X_all = torch.from_numpy(X).to(a.device)
if a.mask_col:
    t = pd.read_parquet(a.item_text).sort_values("item_id")
    assert len(t) == len(X_all), "item_text and embeddings must have the same items"
    mask = torch.from_numpy(t[a.mask_col].values.astype(bool)).to(a.device)
else:
    mask = torch.ones(len(X_all), dtype=torch.bool, device=X_all.device)
X = X_all[mask]
N = X.shape[0]
print(f"items total={len(X_all)} used for training={N} dim={X.shape[1]}", flush=True)

model = RQVAE(in_dim=X.shape[1], num_emb_list=a.num_emb_list, e_dim=a.e_dim, layers=a.layers,
              dropout_prob=0.0, bn=False, loss_type="mse", quant_loss_weight=1.0, beta=0.25,
              kmeans_init=True, kmeans_iters=100, sk_epsilons=a.sk_epsilons, sk_iters=50).to(a.device)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
steps_per_epoch = (N + a.batch_size - 1) // a.batch_size
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / (a.epochs * steps_per_epoch)))

# k-means init on the full set (vq layers init on first training forward)
model.train()
with torch.no_grad():
    model(X, use_sk=False)

best, t0 = 1.0, time.time()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
for ep in range(a.epochs):
    model.train()
    perm = torch.randperm(N, device=X.device)
    tot = rec = 0.0
    for b in range(steps_per_epoch):
        x = X[perm[b * a.batch_size:(b + 1) * a.batch_size]]
        out, _, rq_loss, _, _ = model(x, use_sk=True)
        loss, lrec = model.compute_loss(out, rq_loss, xs=x)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tot += loss.item(); rec += lrec.item()
    if (ep + 1) % a.eval_every == 0 or ep == 0:
        model.eval()
        with torch.no_grad():
            _, idx = model.get_indices(X, use_sk=False)
        codes = idx.cpu().numpy()
        uniq = len({tuple(c) for c in codes})
        coll = (N - uniq) / N
        used = [len(np.unique(codes[:, l])) for l in range(codes.shape[1])]
        with torch.no_grad():
            _, idx_all = model.get_indices(X_all, use_sk=False)
        ca = idx_all.cpu().numpy()
        coll_all = (len(ca) - len({tuple(c) for c in ca})) / len(ca)
        msg = (f"ep {ep+1} loss {tot/steps_per_epoch:.4f} recon {rec/steps_per_epoch:.4f} "
               f"collision {coll:.4f} (all items {coll_all:.4f}) codes_used {used} ({time.time()-t0:.0f}s)")
        if coll < best:
            best = coll
            torch.save({"state_dict": model.state_dict(), "epoch": ep + 1, "collision_rate": coll}, a.out)
            msg += "  [saved]"
        print(msg, flush=True)
print(f"best collision rate {best:.4f}")
