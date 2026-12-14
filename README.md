# Generative Recommendation under Item Cold-Start (SODA × MicroLens)

Generative recommenders (TIGER, SODA) represent each item as a short code (a *Semantic ID*) and train a
seq2seq model to "write" the code of the next item. They look strong on standard leave-one-out benchmarks.
On a short-video platform, though, most clicks go to videos uploaded *after* the model was trained.

This project re-evaluates SODA on **MicroLens-100K with a global time split**. Under this split, 75% of
test clicks are on videos with no training interactions. The project:

- diagnoses why generative retrieval fails on these videos;
- adds a trainable item head (following LIGER's hybrid generative + dense idea) and cover-image features;
- puts everything into a multi-channel recall + LightGBM ranking system;
- measures each part with confidence intervals, ablations and controls.

## Key results (MicroLens-100K, time split, test Recall@10)

| System | Item input | All | New videos | Hot videos |
|---|---|---|---|---|
| SODA alone (constrained beam search) | title | 0.0096 | 0.0003 | 0.0442 |
| Real-time popularity (previous hour) | – | 0.0989 | 0.1307 | 0.0021 |
| Recall + LightGBM, SODA features | title | 0.1181 [0.1157, 0.1204] | 0.1519 | 0.0171 |
| + content two-tower recall channel (control) | title | 0.1209 [0.1185, 0.1233] | 0.1555 | 0.0175 |
| + trainable item head on SODA's user vector | title | 0.1337 ± 0.0029 (3 seeds) | 0.1713 | 0.0217 |
| Recall + LightGBM, SODA features | **title + cover image** | 0.1460 [0.1436, 0.1489] | 0.1876 | 0.0212 |
| + trainable item head | **title + cover image** | **0.1662 ± 0.0017** (3 seeds) | **0.2137** | **0.0232** |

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
   - Removing the user-vector features costs −0.024 / −0.017 / −0.016 across 3 seeds (all significant).
4. **Cover images matter; generic video features do not.**
   - Zero-training probe (mean of history vectors, cosine, ranking among new videos only): title 0.037,
     CLIP image 0.044, VideoMAE 0.009, title + image 0.052 (+43%).
   - Full retrain with title + image (tokenizer → SODA → item head) improves both systems by ~23–24%
     (item-head system: 0.1337 ± 0.0029 → 0.1662 ± 0.0017, 3 seeds each).
   - Tokenizer collision rate drops from 3.2% to 1.1%.
5. **Once the user vector is strong, generative features become marginal at system level.** Removing the
   beam-search features changes the item-head system by −0.002 / 0.000 / +0.004 (title, 3 seeds) and
   −0.002 / −0.001 / −0.005 (title + image, 3 seeds). Dense retrieval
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

## Pipeline

```
MicroLens pairs ──► time split (train / valid / test; new / cold / hot groups)
titles (+ cover-image CLIP features) ──► RQ-VAE tokenizer (trained on training-period items only)
                                     │
                    SODA (seq2seq over Semantic IDs, constrained beam search via code trie)
                    + trainable item head: item content ──► SODA's user-vector space
                                     │
recall channels: beam (30) · 1h trending (50) · trending new (30) · trending new in user's region (20)
                 · new items in decoder regions (20) · user-vector nearest new items (20)
                 · SASRec top-30 · hybrid two-tower top-30
                                     │
features: generative ranks · popularity 1/6/24h, age · user-vector distance / cosine · content distances
          · SASRec / two-tower ranks ──► LightGBM LambdaRank (trained on the valid period, tested once)
```

## Repository layout

| Path | Content |
|---|---|
| `setup_soda.sh` | Clones upstream SODA at a pinned commit, applies `patches/`, copies `soda_ext/` |
| `patches/soda_modifications.patch` | Our changes to SODA: per-group evaluation, constrained decoding hook, refit mode, `--no_alter`, checkpoint init/resume, contrastive loss + trainable item head in fine-tuning, per-epoch user-retrieval evaluation |
| `soda_ext/` | New SODA-side code: `contrastive.py` (InfoNCE, hard-negative sampler, item head), `eval_dirA.py`, `dump_candidates.py` (multi-channel recall + features), `popularity.py` (leak-free hourly popularity), `bench_latency.py`, `models/constrained.py` (code-trie logits processor), `eval_ckpt.py` |
| `scripts/` | Data prep, embeddings, RQ-VAE pretraining, baselines (`baselines_seq.py`, `baseline_popular.py`), `ranker_lgbm.py`, `quota_mix.py`, `bootstrap_ci.py`, multimodal features (`build_mm_features.py`, `probe_modality.py`), `compare_runs.py`, unit tests |
| `remote/` | GPU-box run scripts: tokenizer, tuning, item head (`run_con.sh`, `run_mm_seed.sh`), multimodal retrain (`run_mm_full.sh`, `run_mm_after.sh`), ranking (`run_rank_ckpt.sh`) |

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
```

The data is not included: the MicroLens license forbids redistribution.

## Limitations

- One dataset (MicroLens-100K), offline evaluation only.
- The multimodal SODA main training hit its 400-epoch cap with small late gains, so longer training might help a little.
- There is a validation → test gap, and old-video traffic drifts over time (see the quota-mixing result).
- Hot / old videos remain weaker than a dedicated hybrid two-tower ranking alone (0.024 vs 0.053).

## Acknowledgements

- SODA: https://github.com/freyasa/SODA
- TIGER: Rajput et al., *Recommender Systems with Generative Retrieval*, NeurIPS 2023
- LIGER: Yang et al., *Unifying Generative and Dense Retrieval for Sequential Recommendation*, arXiv:2411.18814
- MicroLens: Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale*, https://github.com/westlake-repl/MicroLens
