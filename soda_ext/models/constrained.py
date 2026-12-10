"""Constrained decoding for generative retrieval (project addition).

The decoder writes an item's semantic ID one token per step. Without constraints it can write
code tuples that belong to no item ("empty addresses"). CodeTrie restricts every step to tokens
that continue the prefix of at least one real item, so every finished beam is a real item.

Implementation is fully vectorized on GPU:
  prefix ids: every distinct prefix of length k gets an integer id (length-0 prefix = id 0)
  trans[k]  : (P_k, V) long  -> id of prefix + token at step k+1, or -1 if no item has it
  allow[k]  : (P_k, V) bool  -> which tokens are allowed after a length-k prefix
"""
import torch
from transformers import LogitsProcessor


class CodeTrie:
    def __init__(self, codes, vocab_size, device):
        """codes: (N, L) long tensor of token ids of real items (padding row excluded)."""
        codes = codes.detach().cpu()
        n, L = codes.shape
        self.L, self.V, self.device = L, vocab_size, device
        self.trans, self.allow = [], []
        pid = torch.zeros(n, dtype=torch.long)          # every item starts at the empty prefix
        n_prefix = 1
        for k in range(L):
            tok = codes[:, k]
            key = pid * vocab_size + tok                # unique (prefix, token) pair
            uniq, new_pid = torch.unique(key, return_inverse=True)
            trans = torch.full((n_prefix, vocab_size), -1, dtype=torch.long)
            trans[uniq // vocab_size, uniq % vocab_size] = torch.arange(len(uniq))
            self.trans.append(trans.to(device))
            self.allow.append((trans >= 0).to(device))
            pid, n_prefix = new_pid, len(uniq)
        self.n_items_unique = n_prefix

    def prefix_ids(self, tokens):
        """tokens: (B, k) generated code tokens (no start token). Returns (B,) prefix ids, -1 = invalid."""
        pid = torch.zeros(tokens.shape[0], dtype=torch.long, device=tokens.device)
        for j in range(tokens.shape[1]):
            valid = pid >= 0
            nxt = torch.full_like(pid, -1)
            t = tokens[:, j].clamp(0, self.V - 1)
            nxt[valid] = self.trans[j][pid[valid], t[valid]]
            pid = nxt
        return pid

    def is_valid(self, preds):
        """preds: (..., L) full code tuples. Returns bool tensor (...) = tuple belongs to a real item."""
        flat = preds.reshape(-1, preds.shape[-1])[:, :self.L].to(self.device)
        return (self.prefix_ids(flat) >= 0).reshape(preds.shape[:-1])


class TrieLogitsProcessor(LogitsProcessor):
    """Masks out tokens that would leave the trie. input_ids include the decoder start token."""

    def __init__(self, trie: CodeTrie, pad_token_id: int = 0):
        self.trie, self.pad = trie, pad_token_id

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - 1                   # number of codes already written
        if step >= self.trie.L:
            return scores
        pid = self.trie.prefix_ids(input_ids[:, 1:])
        allow = torch.zeros_like(scores, dtype=torch.bool)
        ok = pid >= 0
        V = min(scores.shape[1], self.trie.V)
        allow[ok, :V] = self.trie.allow[step][pid[ok], :V]
        allow[~ok, self.pad] = True                     # dead beam: keep it finite, it scores 0 anyway
        return scores.masked_fill(~allow, float('-inf'))
