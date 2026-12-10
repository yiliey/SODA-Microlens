"""Unit test for CodeTrie / TrieLogitsProcessor. Run from SODA root: PYTHONPATH=. python ../scripts/tests/test_constrained.py"""
import torch
from models.constrained import CodeTrie, TrieLogitsProcessor

V = 12
codes = torch.tensor([[1, 4, 7], [1, 4, 8], [1, 5, 7], [2, 4, 9], [2, 4, 9]])  # last two collide
trie = CodeTrie(codes, V, 'cpu')
assert trie.n_items_unique == 4
assert trie.allow[0][0].nonzero().flatten().tolist() == [1, 2]
# validity of full tuples
preds = torch.tensor([[[1, 4, 7], [1, 4, 9], [2, 4, 9], [3, 0, 0]]])
assert trie.is_valid(preds).tolist() == [[True, False, True, False]]
# processor: step-by-step masks (input_ids include start token 0)
proc = TrieLogitsProcessor(trie)
s = torch.zeros(4, V)
ids = torch.tensor([[0], [0], [0], [0]])
out = proc(ids, s)
assert torch.isfinite(out[0]).nonzero().flatten().tolist() == [1, 2]
ids = torch.tensor([[0, 1], [0, 2], [0, 3], [0, 1]])
out = proc(ids, s)
assert torch.isfinite(out[0]).nonzero().flatten().tolist() == [4, 5]
assert torch.isfinite(out[1]).nonzero().flatten().tolist() == [4]
assert torch.isfinite(out[2]).nonzero().flatten().tolist() == [0]      # dead beam -> only pad
ids = torch.tensor([[0, 1, 4], [0, 1, 5], [0, 2, 4], [0, 2, 5]])
out = proc(ids, s)
assert torch.isfinite(out[0]).nonzero().flatten().tolist() == [7, 8]
assert torch.isfinite(out[1]).nonzero().flatten().tolist() == [7]
assert torch.isfinite(out[2]).nonzero().flatten().tolist() == [9]
assert torch.isfinite(out[3]).nonzero().flatten().tolist() == [0]
print("ALL TESTS PASSED")
