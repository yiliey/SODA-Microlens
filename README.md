# Generative Recommendation under Item Cold-Start (SODA × MicroLens)

Generative recommenders (TIGER, SODA) represent each item as a short code (a *Semantic ID*) and train a
seq2seq model to "write" the code of the next item. They look strong on standard leave-one-out benchmarks.
On a short-video platform, though, most clicks go to videos uploaded *after* the model was trained.

This project re-evaluates SODA on **MicroLens-100K with a global time split**. Under this split, 75% of
test clicks are on videos with no training interactions. The project:

- diagnoses why generative retrieval fails on these videos;
- adds a trainable item head (following LIGER's hybrid generative + dense idea) and cover-image features;
- puts everything into a multi-channel recall + LightGBM ranking system, pruned from 8 to 5 recall channels;
- measures each part with confidence intervals, ablations and controls.

## System architecture

<p align="center"><img src="assets/architecture.svg" alt="System architecture" width="100%"></p>

Ranking features: popularity (1/6/24 h, total, relative), age, user-vector cosine and distance, content distance to the last and average history item, beam ranks, SASRec rank. The ranker is trained on the validation period and scored once on test.

Blue: from SODA (tokenizer, T5 generative model, beam search). Green: added in this project (cover-image features, trainable item head and item-vector index, trending and user-vector recall channels, SASRec as recall, LightGBM ranker). The item head is trained with an InfoNCE loss between the user vector and the item vector; the tokenizer stays frozen, so Semantic IDs never change. A new video gets its item vector at upload from its title and cover alone, so it can be recalled and ranked immediately.

## Key results (MicroLens-100K, time split, test Recall@10)

| System | Item input | All | New videos | Hot videos |
|---|---|---|---|---|
| SODA alone (constrained beam search) | title | 0.0096 | 0.0003 | 0.0442 |
| Real-time popularity (previous hour) | – | 0.0989 | 0.1307 | 0.0021 |
| 5-channel recall + LightGBM, SODA features | title | 0.1162 [0.1138, 0.1184] | 0.1495 | 0.0167 |
| + trainable item head on SODA's user vector | title | 0.1355 [0.1329, 0.1382] | 0.1737 | 0.0217 |
| + trainable item head | **title + cover image** | **0.1674** [0.1645, 0.1703] | **0.2156** | **0.0226** |

Controls run on the earlier 8-channel version (same settings otherwise):

| System | Item input | All | New videos | Hot videos |
|---|---|---|---|---|
| Recall + LightGBM, SODA features | title | 0.1181 [0.1157, 0.1204] | 0.1519 | 0.0171 |
| + content two-tower recall channel | title | 0.1209 [0.1185, 0.1233] | 0.1555 | 0.0175 |
| Recall + LightGBM, SODA features | title + cover image | 0.1460 [0.1436, 0.1489] | 0.1876 | 0.0212 |

- Brackets: 95% user-level bootstrap CI (1000 resamples).
- Protocol: train < 2022-08-26 ≤ valid < 2022-09-03 ≤ test.
- All model and hyper-parameter choices use the validation period only. Each test configuration is scored once.

## Main findings

1. **Generative retrieval cannot recommend new items.** SODA gets 0.044 on hot videos and 0.0003 on new
   ones. The decoder only writes code tuples it saw as training targets. For new videos it often finds the
   right first code, but rarely the right 2-code prefix (2–3%).
2. **SODA's user vector is unusable as-is; the bottleneck is the frozen item side.**
   - SODA trains a user vector in the tokenizer's latent space, but that space was fit to reconstruct
     titles, not preferences.
   - Two training-side fixes failed:
     - an InfoNCE loss against frozen item vectors did not learn (user-retrieval R@10 ≈ 0.007);
     - SODA's own `cf_loss` collapsed the codes.
   - A small **trainable item head** (title embedding → user space, LIGER-style) fixed it. Codes and
     tokenizer stay unchanged, and new videos get vectors from their content.
3. **The gain comes from the shared sequence encoder, not just from "more content".**
   - Adding a separately trained content two-tower as a recall channel gives +0.003.
   - The item head gives +0.019, about 7× more.
   - With the item head in place, the two-tower channel adds nothing (+0.0005, n.s.).
   - Removing the user-vector features costs −0.023 with the item head vs −0.003 without it (both significant).
4. **Cover images matter; generic video features do not.**
   - Zero-training probe (mean of history vectors, cosine, ranking among new videos only): title 0.037,
     CLIP image 0.044, VideoMAE 0.009, title + image 0.052 (+43%).
   - Full retrain with title + image (tokenizer → SODA → item head) improves the item-head system by 24%
     (0.1355 → 0.1674, +0.032 [0.029, 0.034]).
   - Tokenizer collision rate drops from 3.2% to 1.1%.
5. **Once the user vector is strong, generative features become marginal at system level.** Removing the
   beam-search features costs the item-head system −0.0018 (title) and −0.0012 (title + image). Dense retrieval
   with the item head is also **10× faster** than beam search: 3.6 ms vs 35.8 ms per request on an RTX 4080 SUPER.
6. **New-video clicks are trend-driven, and one ranker under-serves old videos.**
   - Previous-hour popularity alone reaches 0.099.
   - A single LambdaRank model is dominated by new-video positives.
   - Quota mixing (separate rankers for old and new candidates, share r chosen on validation) gives
     hot +53% and cold ×3, at −0.009 overall. Validation picks a larger old-video share than the test
     period needs, because old-video traffic drifts down over time. The share is a business knob,
     not a free fix.
7. **Sanity checks.**
   - SODA reproduced on Amazon Beauty: R@10 0.0724 (paper 0.0698).
   - TIGER reproduced on Amazon Beauty: R@10 0.0668 (paper 0.0594).
   - Our SASRec on MicroLens leave-one-out: HR@10 0.083 (MicroLens paper 0.091).

## Production-oriented analysis (title + image item-head system, 5 channels, RTX 4090)

All three systems were re-ranked on the final 5-channel candidates; the numbers below come from those top-20 lists.

**Pruning recall channels (8 → 5).**
- Per-channel unique coverage on the validation period flagged 3 redundant channels: trending-new (duplicates
  overall trending), in-region user-vector (adds ~1 new candidate per request), and the hybrid two-tower
  (overlaps SASRec and beam search).
- Simulating their removal in production (no candidates *and* no rank features, ranker retrained), overall,
  new-video and hot-video Recall@10 are statistically unchanged vs. 8 channels (−0.0005 [−0.0015, +0.0005]),
  with 10% fewer candidates and one less model to serve.
- Also dropping SASRec leaves overall recall unchanged but cuts hot-video Recall@10 by 22% (0.0232 → 0.0181),
  so it stays. The item-head channel matters most (−0.0066 when removed). See `scripts/channel_analysis.py`.

**New-video distribution.** In every system, about 95% of top-10 slots go to new videos, because new-video
clicks are trend-driven. What changes is *which* new videos get shown:

| System | Distinct new videos recommended | Clicked new videos recommended at least once | Exposure share of top 1% videos |
|---|---|---|---|
| SODA features (title) | 1,133 | 53.6% | 72.0% |
| + item head (title) | 1,291 | 61.1% | 68.8% |
| + item head (title + image) | **1,634 (+44%)** | **76.5%** | **65.0%** |

**Value of upload-time onboarding.** We simulated a delay before a new video gets its item-head vector: until
then it has no user-vector features and no user-vector recall, and the ranker is retrained under the same
condition.

| Delay | Recall@10 | vs. no delay [95% CI] |
|---|---|---|
| none (upload time) | 0.1674 | – |
| 1 h | 0.1651 | −0.0023 [−0.0035, −0.0011] |
| 6 h | 0.1598 | −0.0077 [−0.0091, −0.0062] |
| 24 h | 0.1524 | −0.0151 [−0.0168, −0.0134] |
| until next retrain | 0.1463 | −0.0211 [−0.0230, −0.0192] |

A 24-hour delay loses 72% of the gain.

**Model decay.**
- Recall@10 by test day goes from about 0.20 on days 1–3 to about 0.12–0.13 on days 7–9.
- That points to retraining every 1–3 days. Popularity features are refreshed hourly, and new videos are onboarded at upload, so more frequent retraining isn't needed.

**User segments.**
- Recall@10 is 0.10 for users with a history of 1–2 videos and 0.22 for users with 11–20.
- Every bucket improves with the item head and with image features.

**Latency budget** (batch 1):

| Stage | p50 |
|---|---|
| User encoder | 3.5 ms |
| Dense top-k over all items | 0.19 ms |
| LightGBM ranking (~133 candidates, 431 trees, 1 thread) | 3.7 ms |
| Beam search (beam 30) | 37.4 ms |

- Beam latency hardly depends on beam size: 35.4 ms at beam 5 vs 37.4 ms at beam 30.
- LightGBM cost scales with trees × candidates: 8 channels took 4.0 ms on the same machine (~148 candidates, 400 trees), so channel pruning mainly saves the hybrid two-tower model, not ranking time.
- Generative features are worth only 0.0012 Recall@10 and SASRec still covers established videos, so dropping beam search would make the path roughly 6× faster (~45 → ~7.4 ms, excluding SASRec and feature lookup). Removing beam's candidates and features together was not tested directly.

**Serving demo** (FAISS, CPU):
- **Onboarding a new video:** item-head forward pass 0.13 ms + index insert 0.01 ms (flat) / 0.07 ms (HNSW). The video is retrievable immediately; title/cover encoders not timed.
- **Search over 20K items:** exact 0.15 ms; HNSW 0.03–0.04 ms at 90–97% recall vs. exact.
- **Synthetic 1M items:** exact 9.7 ms; HNSW 0.13 ms at 69% recall. The synthetic vectors are near-duplicates, so HNSW parameters would need tuning on real data.
- **Concurrency:** p99 under 8 concurrent Python threads is 15–50 ms. This is mainly Python scheduling overhead, so a production server would batch requests or run natively.

## Pipeline

```
MicroLens pairs ──► time split (train / valid / test; new / cold / hot groups)
titles (+ cover-image CLIP features) ──► RQ-VAE tokenizer (trained on training-period items only)
                                     │
                    SODA (seq2seq over Semantic IDs, constrained beam search via code trie)
                    + trainable item head: item content ──► SODA's user-vector space
                                     │
recall channels (5): beam (30) · 1h trending (50) · trending new in user's region (≤20)
                 · user-vector nearest new items (20) · SASRec top-30
                 (pruned from 8: trending new, new items in decoder regions, hybrid two-tower)
                                     │
features: generative ranks · popularity 1/6/24h, age · user-vector distance / cosine · content distances
          · SASRec rank ──► LightGBM LambdaRank (trained on the valid period, tested once)
```

## Repository layout

| Path | Content |
|---|---|
| `setup_soda.sh` | Clones upstream SODA at a pinned commit, applies `patches/`, copies `soda_ext/` |
| `patches/soda_modifications.patch` | Our changes to SODA: per-group evaluation, constrained decoding hook, refit mode, `--no_alter`, checkpoint init/resume, contrastive loss + trainable item head in fine-tuning, per-epoch user-retrieval evaluation |
| `soda_ext/` | New SODA-side code: `contrastive.py` (InfoNCE, hard-negative sampler, item head), `eval_dirA.py`, `dump_candidates.py` (multi-channel recall + features), `popularity.py` (leak-free hourly popularity), `bench_latency.py`, `latency_breakdown.py`, `serving_demo.py` (FAISS onboarding / ANN latency), `models/constrained.py` (code-trie logits processor), `eval_ckpt.py` |
| `scripts/` | Data prep, embeddings, RQ-VAE pretraining, baselines (`baselines_seq.py`, `baseline_popular.py`), `ranker_lgbm.py` (`--lean` = final 5 channels, ablations, onboarding-delay experiment), `channel_analysis.py` (per-channel coverage and removal), `quota_mix.py`, `bootstrap_ci.py`, `analyze_business.py` (exposure, decay, segments, case studies), multimodal features (`build_mm_features.py`, `probe_modality.py`), `compare_runs.py`, unit tests |
| `remote/` | GPU-box run scripts: tokenizer, tuning, item head (`run_con.sh`, `run_mm_seed.sh`), multimodal retrain (`run_mm_full.sh`, `run_mm_after.sh`), ranking (`run_rank_ckpt.sh`), 5-channel re-ranking (`run_lean.sh`) |

Upstream SODA has no license file, so its source is not redistributed here. `setup_soda.sh` rebuilds the
exact working tree from upstream plus our patch.

## How to run

```bash
pip install -r requirements.txt
./setup_soda.sh SODA
# 1. data: MicroLens-100K pairs + English titles (+ extracted_modality_features.zip for cover images)
#    from https://recsys.westlake.edu.cn/ into data/microlens100k/
python scripts/prep_microlens.py --pairs data/microlens100k/MicroLens-100k_pairs.csv \
  --titles data/microlens100k/MicroLens-100k_title_en.csv --out data/microlens100k/soda_time --protocol time
# 2. on the GPU box (see remote/)
./remote/run_ml_tokenizer.sh title
./remote/run_ml_tune.sh soda_title title 2025                       # SODA, title only
./remote/run_con.sh head_k0 1.0 15 --rec_warmup_epochs 1 --finetune_early_stop 1000 \
  --item_head True --con_hard_k 0                                    # trainable item head
python scripts/baselines_seq.py --data SODA/data/soda_time --model hybrid --out results/bl_hybrid_time
./remote/run_rank_ckpt.sh head <token_ckpt> <rec_ckpt> sasrec:../results/bl_sasrec_time,hybrid:../results/bl_hybrid_time
# 3. multimodal: build title+image embeddings, then tokenizer -> SODA -> item head -> ranking
python scripts/build_mm_features.py --feat_dir <unzipped features> --data SODA/data/soda_time
./remote/run_mm_full.sh && ./remote/run_mm_after.sh
# 4. business metrics, onboarding delay, latency budget, serving demo for the three systems
./remote/run_extra.sh
# 5. recall-channel analysis and the final 5-channel ranking (CPU only)
python scripts/channel_analysis.py --cand_dir results/cands_mm_head --mode coverage --out results/channel_coverage.json
./remote/run_lean.sh
```

The data is not included: the MicroLens license forbids redistribution.

## Limitations

- One dataset (MicroLens-100K), offline evaluation only.
- The multimodal SODA main training hit its 400-epoch cap with small late gains, so longer training might help a little.
- There is a validation → test gap, and old-video traffic drifts over time (see the quota-mixing result).
- Hot / old videos remain weaker than a dedicated hybrid two-tower ranking alone (0.023 vs 0.052).
- Exposure stays highly concentrated (Gini ≈ 0.98) because popularity dominates; users with very short histories get about half the quality.

## Acknowledgements

- SODA: https://github.com/freyasa/SODA
- TIGER: Rajput et al., *Recommender Systems with Generative Retrieval*, NeurIPS 2023
- LIGER: Yang et al., *Unifying Generative and Dense Retrieval for Sequential Recommendation*, arXiv:2411.18814
- MicroLens: Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale*, https://github.com/westlake-repl/MicroLens
