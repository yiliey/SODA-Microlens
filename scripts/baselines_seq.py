"""Sequential baselines (Table 1): SASRec (ID only), content two-tower, hybrid two-tower.

All three share one Transformer user encoder (SASRec-style: causal self-attention over the last
max_len items, user vector = output at the last position). They differ only in the item representation:
  sasrec   : learned ID embedding                       -> cannot score never-seen items
  gru4rec  : learned ID embedding, GRU user encoder instead of the Transformer
  twotower : MLP(title embedding)                       -> can score new items from content
  hybrid   : MLP(title embedding) + ID embedding (ID part is 0 for items unseen in training)
Score = dot(user, item). Loss = full softmax over items SEEN in training only (unseen items are never
targets; keeping them as negatives would teach the model to push new items down).

Protocol: next-item samples from every position of each training sequence; pick the epoch on
validation NDCG@10; report test at that epoch; per-sample metrics by group (same as SODA runs).
--mask_history reproduces the MicroLens paper protocol (already-watched items are excluded).
Also dumps top-50 candidates for valid/test (later used as a recall channel for the ranker).

Usage (GPU host, from soda-project/):
  python scripts/baselines_seq.py --data SODA/data/soda_time --model twotower --out results/bl_twotower
  python scripts/baselines_seq.py --data SODA/data/soda_loo --model sasrec --mask_history --out results/bl_sasrec_loo
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--emb', default='item_emb_title.parquet')
p.add_argument('--model', choices=['sasrec', 'gru4rec', 'twotower', 'hybrid'], required=True)
p.add_argument('--out', required=True)
p.add_argument('--seen_col', default='in_train')
p.add_argument('--mask_history', action='store_true')
p.add_argument('--max_len', type=int, default=20)
p.add_argument('--dim', type=int, default=128)
p.add_argument('--layers', type=int, default=2)
p.add_argument('--heads', type=int, default=2)
p.add_argument('--dropout', type=float, default=0.2)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--wd', type=float, default=0.0)
p.add_argument('--temp', type=float, default=0.05, help='softmax temperature for normalized content scores')
p.add_argument('--batch', type=int, default=512)
p.add_argument('--epochs', type=int, default=60)
p.add_argument('--patience', type=int, default=6)
p.add_argument('--seed', type=int, default=2025)
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
KS = [10, 20]
os.makedirs(a.out, exist_ok=True)

# ---------------- data ----------------
text = pd.read_parquet(f'{a.data}/item_text.parquet').sort_values('item_id')
N1 = int(text.item_id.max()) + 1                                    # item ids 1..N, 0 = padding
seen = torch.zeros(N1, dtype=torch.bool); seen[text.item_id.values] = torch.tensor(text[a.seen_col].values.astype(bool))
seen = seen.to(dev)


def pad_left(seq, L):
    seq = list(seq)[-L:]
    return [0] * (L - len(seq)) + seq


train = pd.read_parquet(f'{a.data}/train.parquet')
X, Y = [], []
for h, t in zip(train.history, train.target):                       # every position of the training sequence
    seq = list(h) + [int(t)]
    for i in range(1, len(seq)):
        X.append(pad_left(seq[:i], a.max_len)); Y.append(seq[i])
X, Y = torch.tensor(X), torch.tensor(Y)
print(f"train samples {len(Y):,}  items {N1 - 1}  seen {int(seen.sum())}", flush=True)


def eval_set(name):
    df = pd.read_parquet(f'{a.data}/{name}.parquet')
    H = torch.tensor([pad_left(h, a.max_len) for h in df.history])
    G = df.group.astype(str).values if 'group' in df else np.array(['all'] * len(df))
    return df, H, torch.tensor(df.target.values), G


evals = {s: eval_set(s) for s in ['valid', 'test']}

# ---------------- model ----------------
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        d = a.dim
        if a.model in ('twotower', 'hybrid'):
            e = pd.read_parquet(f'{a.data}/{a.emb}')['embedding'].values
            e = np.vstack([np.zeros(len(e[0]))] + list(e)).astype(np.float32)
            self.register_buffer('content', torch.tensor(e))
            self.tower = nn.Sequential(nn.Linear(e.shape[1], 2 * d), nn.GELU(), nn.Dropout(a.dropout), nn.Linear(2 * d, d))
        if a.model in ('sasrec', 'gru4rec', 'hybrid'):
            self.id_emb = nn.Embedding(N1, d, padding_idx=0)
            nn.init.normal_(self.id_emb.weight, std=0.02)
        if a.model == 'gru4rec':
            self.gru = nn.GRU(d, d, batch_first=True)
        self.pos = nn.Embedding(a.max_len, d)
        layer = nn.TransformerEncoderLayer(d, a.heads, 4 * d, a.dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, a.layers)
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(a.dropout)

    def items(self):
        """(N1, d) item representations."""
        v = 0
        if a.model in ('twotower', 'hybrid'):
            v = v + self.tower(self.content)
        if a.model in ('sasrec', 'gru4rec', 'hybrid'):
            w = self.id_emb.weight
            v = v + (w * seen[:, None].float() if a.model == 'hybrid' else w)   # hybrid: no ID for unseen items
        return v

    def user(self, H, V):
        if a.model == 'gru4rec':                              # left-padded, so the last step is the latest item
            out, _ = self.gru(self.drop(V[H]))
            return self.ln(out[:, -1])
        x = self.drop(V[H] + self.pos.weight[None])
        B, L = H.shape
        eye = torch.eye(L, dtype=torch.bool, device=H.device)
        causal = torch.ones(L, L, dtype=torch.bool, device=H.device).tril()
        # allowed[b, i, j]: position i may attend to j (causal, j not padding); always allow self so no row is
        # fully masked (a fully masked row gives NaN, which would leak into later layers via 0 * NaN)
        allowed = (causal[None] & (H != 0)[:, None, :]) | eye[None]
        mask = torch.zeros(B, L, L, device=H.device).masked_fill(~allowed, -float('inf'))
        mask = mask.repeat_interleave(a.heads, 0)
        x = self.enc(x, mask=mask)
        return self.ln(x[:, -1])

    def scores(self, H):
        V = self.items()
        u = self.user(H, V)
        if a.model in ('sasrec', 'gru4rec'):
            return u @ V.T
        return F.normalize(u, dim=-1) @ F.normalize(V, dim=-1).T / a.temp


model = Model().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)


@torch.no_grad()
def evaluate(name, dump=False):
    model.eval()
    df, H, T, G = evals[name]
    ranks, tops = [], []
    for i in range(0, len(T), 2048):
        h = H[i:i + 2048].to(dev)
        s = model.scores(h)
        s[:, 0] = -float('inf')
        if a.mask_history:
            s.scatter_(1, h, -float('inf'))
        top = s.topk(50, 1).indices
        hit = top[:, :max(KS)] == T[i:i + 2048, None].to(dev)
        ranks.append(torch.where(hit.any(1), hit.float().argmax(1) + 1, torch.zeros(len(h), device=dev)).cpu())
        if dump:
            tops.append(top.cpu())
    r = torch.cat(ranks).numpy()
    out = {}
    for g in ['all', 'new', 'cold', 'hot']:
        m = np.ones(len(r), bool) if g == 'all' else G == g
        if not m.any():
            continue
        rr = r[m]; row = {'n': int(m.sum())}
        for k in KS:
            hk = (rr > 0) & (rr <= k)
            gain = np.zeros(len(rr)); gain[hk] = 1 / np.log2(rr[hk] + 1)
            row[f'Recall@{k}'] = float(hk.mean()); row[f'NDCG@{k}'] = float(gain.mean())
        out[g] = row
    if dump:
        np.savez(f'{a.out}/{name}_top50.npz', top=torch.cat(tops).numpy(), targets=T.numpy(), groups=G)
    return out


best, bad, hist = -1, 0, []
for ep in range(a.epochs):
    model.train(); t0 = time.time(); perm = torch.randperm(len(Y)); tot = 0
    for i in range(0, len(Y), a.batch):
        idx = perm[i:i + a.batch]
        s = model.scores(X[idx].to(dev)).masked_fill(~seen[None, :], -float('inf'))   # softmax over seen items
        loss = F.cross_entropy(s, Y[idx].to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
    v = evaluate('valid')
    hist.append({'epoch': ep, 'loss': tot / len(Y), 'valid': v})
    print(f"ep {ep:3d} loss {tot / len(Y):.4f}  valid " +
          "  ".join(f"{g}:R@10={x['Recall@10']:.4f}" for g, x in v.items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
    if v['all']['NDCG@10'] > best:
        best, bad = v['all']['NDCG@10'], 0
        torch.save(model.state_dict(), f'{a.out}/best.pt')
    else:
        bad += 1
        if bad >= a.patience:
            break

model.load_state_dict(torch.load(f'{a.out}/best.pt'))
res = {'args': vars(a), 'valid': evaluate('valid', dump=True), 'test': evaluate('test', dump=True), 'history': hist}
json.dump(res, open(f'{a.out}/result.json', 'w'), indent=2)
print("\nTEST (best valid epoch):")
for g, x in res['test'].items():
    print(f"  {g:<5} n={x['n']:<7} R@10={x['Recall@10']:.4f} R@20={x['Recall@20']:.4f} N@10={x['NDCG@10']:.4f} N@20={x['NDCG@20']:.4f}")
