"""Unit test for group-eval helpers. Run from the SODA repo root: python ../scripts/tests/test_group_eval.py"""
import numpy as np, torch, pandas as pd, tempfile, os
from utils import prefix_hit_index, group_eval_report, load_eval_groups, recall_at_k, ndcg_at_k

# 4 samples, beam 3, codes of length 3
preds = torch.tensor([
    [[1, 2, 3], [1, 2, 4], [9, 9, 9]],   # s0: exact hit at rank 1
    [[1, 2, 4], [5, 6, 7], [1, 2, 3]],   # s1: prefix hit at rank 1, exact hit at rank 3
    [[7, 7, 7], [8, 8, 8], [9, 9, 9]],   # s2: nothing
    [[4, 5, 0], [4, 5, 6], [0, 0, 0]],   # s3: prefix hit rank 1, exact rank 2 (collision weight 0.5)
])
labels = torch.tensor([[1, 2, 3], [1, 2, 3], [1, 2, 3], [4, 5, 6]])
pos = torch.tensor([[1., 0, 0], [0, 0, 1.], [0, 0, 0], [0, 0.5, 0]])
pre = prefix_hit_index(preds, labels)
assert pre.tolist() == [[True, True, False], [True, False, True], [False, False, False], [True, True, False]], pre
groups = np.array(['hot', 'new', 'new', 'cold'])
rep = group_eval_report(pos, pre, groups, [1, 3])
assert rep['all']['n'] == 4 and rep['new']['n'] == 2
assert abs(rep['all']['Recall@1'] - 0.25) < 1e-6
assert abs(rep['all']['Recall@3'] - (1 + 1 + 0 + 0.5) / 4) < 1e-6
assert abs(rep['new']['Recall@3'] - 0.5) < 1e-6
assert abs(rep['new']['Prefix2@1'] - 0.5) < 1e-6
assert abs(rep['cold']['NDCG@3'] - 0.5 / np.log2(3)) < 1e-6
assert abs(rep['all']['Prefix2@3'] - 0.75) < 1e-6
# all-group mean equals plain mean of recall_at_k
assert abs(rep['all']['NDCG@3'] - ndcg_at_k(pos, 3).mean().item()) < 1e-6
# load_eval_groups: with and without the column
d = tempfile.mkdtemp()
pd.DataFrame({'history': [[1]] * 4, 'target': [1] * 4, 'group': groups}).to_parquet(f'{d}/a.parquet')
pd.DataFrame({'history': [[1]] * 4, 'target': [1] * 4}).to_parquet(f'{d}/b.parquet')
assert list(load_eval_groups(f'{d}/a.parquet', 4)) == list(groups)
assert load_eval_groups(f'{d}/b.parquet', 4) is None
assert load_eval_groups(f'{d}/a.parquet', 5) is None
print("ALL TESTS PASSED")
