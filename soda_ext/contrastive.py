"""In-region contrastive loss for SODA's user vector (project addition).

Diagnosis: SODA's user vector u (MLP over the recommender encoder, in the tokenizer latent space)
only learns to land near the right code at each layer, so it cannot tell apart items that share a
code prefix. Here we add an InfoNCE loss that ranks the clicked item above
  - in-batch negatives (other samples' targets)            -> keeps the coarse structure
  - hard negatives sharing the target's first two codes    -> forces fine-grained discrimination
Item vectors z (tokenizer encoder output of the content embedding) are FIXED (no gradient), so the
tokenizer and all Semantic IDs stay unchanged; only the user side (encoder + MLP) is trained.
Hard negatives are drawn only from items SEEN in training: using never-seen items as negatives would
teach the model to push new items away, the opposite of the goal.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ItemHead(nn.Module):
    """Trainable preference head on the video side (project addition, after the frozen-z attempt failed).
    Maps the title embedding to the user-vector space. Computed from content only, so unseen videos
    get a vector too; it does not touch the tokenizer, so Semantic IDs stay unchanged."""

    def __init__(self, in_dim, out_dim, hidden=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


class HardNegSampler:
    """Samples items that share the target's 2-code prefix (with replacement), among allowed items."""

    def __init__(self, codes, allowed, vocab_size):
        dev = codes.device
        self.prefix = codes[:, 0].long() * vocab_size + codes[:, 1].long()      # (N+1,)
        allowed = allowed.clone().to(dev)
        allowed[0] = False                                                       # padding item
        items = torch.nonzero(allowed).squeeze(1)
        p = self.prefix[items]
        order = p.argsort()
        self.items_sorted = items[order]
        uniq, counts = torch.unique_consecutive(p[order], return_counts=True)
        self.uniq, self.counts = uniq, counts
        self.starts = torch.cumsum(counts, 0) - counts

    def sample(self, target, k, generator=None):
        """target: (B,) item ids -> (B, k) item ids and a (B, k) validity mask."""
        B = target.shape[0]
        p = self.prefix[target]
        pos = torch.searchsorted(self.uniq, p).clamp(max=len(self.uniq) - 1)
        found = self.uniq[pos] == p
        cnt = torch.where(found, self.counts[pos], torch.zeros_like(pos))
        r = (torch.rand(B, k, device=target.device, generator=generator) * cnt[:, None]).long()
        idx = self.items_sorted[(self.starts[pos][:, None] + r).clamp(max=len(self.items_sorted) - 1)]
        valid = (cnt[:, None] > 0) & (idx != target[:, None])
        return idx, valid


def contrastive_loss(u, target, Z, sampler=None, k=20, tau=0.05, item_fn=None):
    """u: (B, d) user vectors (with grad); target: (B,) item ids; Z: (N+1, d) fixed item vectors.
    item_fn: optional callable item ids -> trainable item vectors (replaces the fixed Z).
    Returns (loss, accuracy of the positive being ranked first among all candidates)."""
    vec = item_fn if item_fn is not None else (lambda idx: Z[idx].detach())
    un = F.normalize(u, dim=-1)
    zt = F.normalize(vec(target), dim=-1)
    logits = un @ zt.T / tau                                                    # (B, B), diagonal = positive
    same_item = target[:, None] == target[None, :]
    eye = torch.eye(len(target), dtype=torch.bool, device=u.device)
    logits = logits.masked_fill(same_item & ~eye, float('-inf'))               # other users' copies of the positive
    if sampler is not None and k > 0:
        hidx, hvalid = sampler.sample(target, k)
        zh = F.normalize(vec(hidx), dim=-1)                                     # (B, k, d)
        hl = (un[:, None, :] * zh).sum(-1) / tau
        logits = torch.cat([logits, hl.masked_fill(~hvalid, float('-inf'))], 1)
    labels = torch.arange(len(target), device=u.device)
    loss = F.cross_entropy(logits, labels)
    acc = (logits.argmax(1) == labels).float().mean()
    return loss, acc


@torch.no_grad()
def user_vectors(rec_model, hist, mask):
    """Same pooling as models/tiger.py forward: masked mean of encoder states -> MLP."""
    enc = rec_model.model.encoder(input_ids=hist, attention_mask=mask).last_hidden_state
    m = mask.unsqueeze(-1).float()
    return rec_model.mlp_layers((enc * m).sum(1) / m.sum(1).clamp(min=1e-9))


def score_items(u, Z, kind):
    """Higher = better. kind: 'l2' (negative squared distance, as before) or 'cos'."""
    if kind == 'cos':
        return F.normalize(u, dim=-1) @ F.normalize(Z, dim=-1).T
    return -torch.cdist(u, Z) ** 2


@torch.no_grad()
def user_space_item_vectors(rec_ckpt, embs, Z, device):
    """Item vectors to score SODA's user vector against: the trained item head if the recommender
    checkpoint has one (contrastive runs with --item_head), else the frozen tokenizer outputs Z."""
    ck = torch.load(rec_ckpt, map_location=device, weights_only=False)
    sd = ck.get('item_head') if isinstance(ck, dict) else None
    if not sd:
        return Z, False
    in_dim, hid = sd['net.0.weight'].shape[1], sd['net.0.weight'].shape[0]
    head = ItemHead(in_dim, sd['net.3.weight'].shape[0], hidden=hid).to(device)
    head.load_state_dict(sd); head.eval()
    return head(embs), True
