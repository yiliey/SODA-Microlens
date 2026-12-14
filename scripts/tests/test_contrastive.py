"""Unit tests for contrastive.py (run: PYTHONPATH=third_party/SODA python scripts/tests/test_contrastive.py)."""
import torch
import torch.nn.functional as F
from contrastive import HardNegSampler, contrastive_loss, score_items

torch.manual_seed(0)
V = 769
# items 1..8; codes: (c0, c1, c2, collision)
codes = torch.tensor([
    [0, 0, 0, 0],          # 0 padding
    [1, 300, 600, 0],      # 1  prefix A
    [1, 300, 601, 0],      # 2  prefix A
    [1, 300, 602, 0],      # 3  prefix A (unseen)
    [1, 301, 600, 0],      # 4  prefix B (alone among seen)
    [2, 300, 600, 0],      # 5  prefix C
    [2, 300, 610, 0],      # 6  prefix C
    [2, 300, 611, 0],      # 7  prefix C
    [3, 400, 600, 0],      # 8  prefix D (unseen only)
])
seen = torch.tensor([False, True, True, False, True, True, True, True, False])
s = HardNegSampler(codes, seen, V)

# 1. negatives share the 2-code prefix, exclude the target, never unseen items
idx, valid = s.sample(torch.tensor([1, 5, 4, 8]), 200)
assert set(idx[0][valid[0]].tolist()) == {2}, idx[0][valid[0]].unique()           # 3 is unseen -> excluded
assert set(idx[1][valid[1]].tolist()) == {6, 7}
assert not valid[2].any(), 'item 4 has no seen neighbour'
assert not valid[3].any(), 'item 8: prefix has no seen items'
print("sampler ok")

# 2. loss: perfect user vectors -> low loss, acc 1; gradient only on u
Z = torch.randn(9, 32)
target = torch.tensor([1, 5, 6, 2])
u = Z[target].clone().requires_grad_(True)
Zp = Z.clone().requires_grad_(True)
loss, acc = contrastive_loss(u, target, Zp, s, k=10, tau=0.05)
loss.backward()
assert acc.item() == 1.0 and loss.item() < 0.5, (loss.item(), acc.item())
assert u.grad is not None and Zp.grad is None, 'item vectors must not receive gradient'
print(f"loss perfect={loss.item():.4f} ok, no grad on Z")

# 3. duplicate targets in the batch are not used as negatives
target = torch.tensor([5, 5, 6])
u = Z[target].clone()
l_dup, _ = contrastive_loss(u, target, Z, None, k=0)
logits_manual = F.normalize(u, dim=-1) @ F.normalize(Z[target], dim=-1).T / 0.05
# if duplicates were negatives, row 0 would contain its own positive twice -> loss >= log 2
assert l_dup.item() < 0.69, l_dup.item()
print("duplicate masking ok")

# 4. all hard negatives invalid -> still finite
u = torch.randn(2, 32)
l, _ = contrastive_loss(u, torch.tensor([4, 8]), Z, s, k=5)
assert torch.isfinite(l), l
print("all-invalid hard negatives -> finite loss ok")

# 5. optimizing u reduces the loss (sanity of signs)
target = torch.tensor([1, 2, 5, 6, 7])
u = torch.randn(5, 32, requires_grad=True)
opt = torch.optim.SGD([u], lr=0.5)
first = None
for _ in range(50):
    l, a = contrastive_loss(u, target, Z, s, k=10)
    first = first if first is not None else l.item()
    opt.zero_grad(); l.backward(); opt.step()
assert l.item() < first * 0.2 and a.item() == 1.0, (first, l.item(), a.item())
print(f"optimization: {first:.3f} -> {l.item():.3f} ok")

# 6. score_items: cos ranks the identical vector first
sc = score_items(Z[[3]], Z, 'cos'); assert sc.argmax().item() == 3
sc = score_items(Z[[3]], Z, 'l2'); assert sc.argmax().item() == 3
print("score_items ok\nALL TESTS PASSED")

# 7. trainable item head: gradient reaches the head, loss can be optimized jointly
from contrastive import ItemHead
torch.manual_seed(1)
E = torch.randn(9, 48)
head = ItemHead(48, 32)
u = torch.randn(5, 32, requires_grad=True)
opt = torch.optim.Adam(list(head.parameters()) + [u], lr=1e-2)
target = torch.tensor([1, 2, 5, 6, 7])
first = None
for _ in range(200):
    l, a = contrastive_loss(u, target, None, s, k=5, item_fn=lambda idx: head(E[idx]))
    first = first if first is not None else l.item()
    opt.zero_grad(); l.backward()
    assert head.net[0].weight.grad is not None and head.net[0].weight.grad.abs().sum() > 0
    opt.step()
assert l.item() < first * 0.3, (first, l.item())
print(f"item head: {first:.3f} -> {l.item():.3f} ok\nALL TESTS PASSED (incl. item head)")
