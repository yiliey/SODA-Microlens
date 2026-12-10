# Generative Recommendation under Item Cold-Start (SODA × MicroLens)

Generative recommenders (TIGER, SODA) represent each item as a short code (a *Semantic ID*) and train a
seq2seq model to "write" the code of the next item. They look strong on standard leave-one-out benchmarks.
On a short-video platform, though, most clicks go to videos uploaded *after* the model was trained.

This project re-evaluates SODA on **MicroLens-100K with a global time split**, where 53–75% of test
clicks are on never-seen videos. It diagnoses why generative retrieval fails there and fixes it at
three levels: inference, system, and (in progress) training.

## Key results (MicroLens-100K, time split, test Recall@10)

| Method | All | New videos | Hot videos |
|---|---|---|---|
| TIGER (generative, beam search) | 0.0094 | 0.0000 | 0.0438 |
| SODA (generative, beam search) | 0.0096 | 0.0003 | 0.0442 |
| SASRec / GRU4Rec (3 seeds) | 0.0105 / 0.0107 | 0 | 0.048 / 0.049 |
| Hybrid two-tower: content + ID (3 seeds) | 0.0120 | 0.0010 | 0.0518 |
| Real-time popularity (previous hour) | 0.0986 | 0.1302 | 0.0021 |
| **Multi-channel recall + LightGBM ranker, TIGER features** | 0.1131 [0.1107, 0.1154] | 0.1449 | 0.0181 |
| **Multi-channel recall + LightGBM ranker, SODA features** | **0.1195 [0.1172, 0.1220]** | **0.1537** | 0.0174 |

Brackets: 95% user-level bootstrap CI. Tuning protocol: train < 2022-08-26 ≤ valid < 2022-09-03 ≤ test.

Main findings:
1. **Generative retrieval cannot recommend new items.** On the same test run, SODA gets 0.044 on hot
   videos and 0.0003 on new ones. The decoder only writes code tuples it saw as training targets.
   For new videos it often finds the right first code (~31% within the top 30), but rarely the right
   2-code prefix (2–3%).
2. **SODA's user vector is coarse.** SODA trains a user vector in the tokenizer space but drops it at
   inference. Used directly to rank items, it is near random inside a region and near zero globally.
   Its training loss only aligns code *distributions* per layer, so it never learns to tell items
   in the same region apart.
3. **Standalone, SODA ≈ TIGER. As ranking features, SODA > TIGER (significant).** In the LightGBM ranker:
   - Removing SODA's user-vector features costs −0.0056 Recall@10 (95% CI −0.0071 to −0.0042).
   - Removing TIGER's untrained counterpart costs −0.0008 (not significant).
4. **On this data, new-video clicks are trend-driven.** Restricting "trending new videos" to the user's
   interest region *hurts* (0.025 vs 0.038). The ranker learns how to balance trend and personalization.
5. **Sanity checks.**
   - SODA reproduced on Amazon Beauty: R@10 0.0724 (paper 0.0698).
   - Our SASRec on MicroLens leave-one-out: test HR@10 0.083 (MicroLens paper 0.091).

## Pipeline

```
MicroLens pairs ──► time split (train / valid / test, new / cold / hot groups)
titles ──► sentence embedding ──► RQ-VAE tokenizer (trained on training-period items only)
                                     │
                    TIGER / SODA (seq2seq over Semantic IDs, constrained beam search via code trie)
                                     │
recall channels: beam (30) · 1h trending (50) · trending new (30) · trending new in user's region (20)
                 · new items in decoder regions (20) · SASRec top-30 · hybrid two-tower top-30
                                     │
features: generative ranks · popularity 1/6/24h, age · SODA user-vector distance · content distances
          · SASRec / two-tower ranks ──► LightGBM LambdaRank (trained on the valid period, tested once)
```

## Repository layout

| Path | Content |
|---|---|
| `setup_soda.sh` | Clones upstream SODA at a pinned commit, applies `patches/`, copies `soda_ext/` |
| `patches/soda_modifications.patch` | Our changes to SODA: per-group evaluation, constrained decoding hook, refit mode, `--no_alter`, checkpoint loading fix |
| `soda_ext/` | New SODA-side code: `eval_dirA.py` (direction A / hybrid / popularity slots), `dump_candidates.py` (multi-channel recall + features), `popularity.py` (leak-free hourly popularity), `models/constrained.py` (code-trie logits processor), `eval_ckpt.py` |
| `scripts/` | Data prep (`prep_microlens.py`, `prep_beauty.py`), embeddings, RQ-VAE pretraining, baselines (`baselines_seq.py`: SASRec / GRU4Rec / two-tower / hybrid; `baseline_popular.py`), `ranker_lgbm.py`, `bootstrap_ci.py`, unit tests |
| `remote/` | GPU-box run scripts (tokenizer, tuning, refit, ranking pipeline, job queues) |

Upstream SODA has no license file, so its source is not redistributed here. `setup_soda.sh` rebuilds the
exact working tree from upstream plus our patch.

## How to run

```bash
pip install -r requirements.txt
./setup_soda.sh SODA
# 1. data: download MicroLens-100K pairs + English titles from https://recsys.westlake.edu.cn/ into data/microlens100k/
python scripts/prep_microlens.py --pairs data/microlens100k/MicroLens-100k_pairs.csv \
  --titles data/microlens100k/MicroLens-100k_title_en.csv --out data/microlens100k/soda_time --protocol time
# 2. on the GPU box (see remote/): tokenizer, TIGER/SODA tuning, baselines, ranking
./remote/run_ml_tokenizer.sh title
./remote/run_ml_tune.sh soda_title title 2025 --loss dpo --kl_loss_weight 1e-4 --tau 0.01 --factor 100
./remote/run_ml_tune.sh tiger_title title 2025 --no_alter True --kl_loss_weight 0
python scripts/baselines_seq.py --data SODA/data/soda_time --model hybrid --out results/bl_hybrid_time
./remote/run_ml_rank2.sh soda_title title --loss dpo --kl_loss_weight 1e-4 --tau 0.01 --factor 100
```

The data is not included: the MicroLens license forbids redistribution.

## Status

**Done**
- [x] SODA / TIGER reproduction on Amazon Beauty (matches the paper)
- [x] MicroLens time split with new / cold / hot groups, refit split, leave-one-out split
- [x] Per-group evaluation, Prefix2@k and Valid@k metrics, constrained beam search (code trie)
- [x] TIGER and SODA tuning runs on the time split (title embeddings)
- [x] Baselines: static and real-time popularity, SASRec, GRU4Rec, content two-tower, hybrid two-tower (3 seeds)
- [x] Direction A: decoder prefix + user-vector ranking; hybrid slots; content and random controls
- [x] Popularity slots (global vs. personalized by region)
- [x] Multi-channel recall + LightGBM LambdaRank with feature-group ablations
- [x] User-level bootstrap CIs with paired differences
- [x] Pipeline sanity check against the MicroLens paper (SASRec, leave-one-out)

**In progress / next**
- [ ] Training-side fix: in-region contrastive loss (hard negatives sharing the 2-code prefix), so the
      user vector can tell items in the same region apart. Target: beat the content two-tower on new
      videos, and raise the user vector's contribution in the ranker.
- [ ] Cover-image features (CLIP) for the tokenizer, to improve 2-code-prefix hits on new videos
- [ ] Ranker regression on hot videos (0.017 vs 0.053 for the hybrid two-tower alone): per-segment
      models or reserved slots
- [ ] Candidate coverage (currently 29%): larger beams, a similar-item channel
- [ ] Extra seeds for TIGER / SODA; final refit-protocol numbers (train + valid, fixed epochs)
- [ ] SODA instability on leave-one-out: validation collapses after ~20 epochs while TIGER keeps improving.
      Suspected cause: alternating tokenizer updates change item codes. Measure code churn per update.
- [ ] TIGER on leave-one-out (running), as evidence that generative retrieval works when there is no cold start
- [ ] Inference latency: beam search vs. constrained decoding vs. ranker
- [ ] Write-up

## Acknowledgements

- SODA: https://github.com/freyasa/SODA
- TIGER: Rajput et al., *Recommender Systems with Generative Retrieval*, NeurIPS 2023
- MicroLens: Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale*, https://github.com/westlake-repl/MicroLens
