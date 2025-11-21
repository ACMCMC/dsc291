# DSC 291 Homework 8 - Watermarking a DNA Markov Generator

Codex model: GPT-5-based Codex CLI (OpenAI). Claude not used.

## Abstract
We implement and study a keyed Gumbel watermark for a 4-token DNA Markov generator. The watermark perturbs per-step logits with a prefix-conditioned pseudo-random function (PRF), and detection is performed with a log-likelihood ratio statistic. We evaluate (i) a full-time watermark, (ii) watermarking every other token, and (iii) watermarking only after a 20-token warmup. Across 400 sequences per class, detection remains essentially perfect (ROC AUC ~1.0) even when watermarking is sparse, though likelihood penalties shrink as the watermark is applied less frequently. A sweep over PRF prefix length m shows that shorter prefixes preserve fluency but weaken bias strength, while larger m increases detectability at the cost of likelihood. A keyless classifier trained on 10k sequences performs far worse than the keyed detector (AUC 0.886 vs. ~1.0), underscoring the advantage of secret-keyed detection. All plots are embedded below.

## Model and Watermark
**Base generator.** A first-order Markov chain over {A, T, G, C}. Initial token uniform; with prob. 0.4 the chain stays, otherwise transitions uniformly to the other three tokens (sampling and likelihood in `scripts/watermarking.py`).

**Watermark sampler.** For token t, compute base logits `log p(x_t | prefix)`, then add Gumbel noise from a PRF keyed by a secret string and the last m tokens of the prefix. Sampling draws from `softmax(logits + gumbel)`. Variants:
- Full watermark: apply at every step after the initial token.
- Alternate: apply only on even steps (after the first).
- Warmup-20: first 20 tokens plain, then watermark.

**Detector.** A keyed detector recomputes the same Gumbel noises and evaluates the log-likelihood ratio sum_t log q_wm(x_t|prefix) - log p(x_t|prefix). We report the raw score and a z-score (normalized by sqrt(N) of watermark-active steps).

## Experimental Design
- Implementation: `scripts/run_experiments.py` (progress bars show percentage through sequences/epochs; classifier loop logs validation accuracy per epoch). Device auto-selects MPS > CUDA > CPU; runs executed on CPU due to environment constraints.
- Base config: sequence length 100; prefix length m=6; key "dsc291-secret-key"; 400 sequences per class per variant.
- Variants: (1) full watermark, (2) alternate, (3) warmup-20.
- Prefix sweep: m in {2, 4, 6, 8, 10} on watermarked samples.
- Optional classifier: 10k sequences (5k watermarked, 5k plain), unigram+bigram features, 64-hidden-unit MLP, 15 epochs.
- Artifacts: metrics in `report_data/`, figures in `report/figures/`.

## Results
### Full watermark vs. plain
- Likelihood: plain mean -118.6; watermarked -129.3 (penalty visible).
- Detection: z-score plain -4.75, watermarked 3.87; ROC AUC ~1.0.
- Figures:\
  ![Standard watermark: log-likelihood](figures/loglik_standard.png)\
  ![Standard watermark: detection z-scores](figures/detection_standard.png)

### Sparse watermarking
- Alternate tokens: watermarked log-likelihood mean -123.8; detection z 2.71 vs. plain -3.23; AUC ~1.0.
- Warmup-20: watermarked log-likelihood mean -126.6; detection z 3.39 vs. plain -4.27; AUC ~1.0.
- Sparsity reduces the z-gap and likelihood penalty, but keyed detection still separates perfectly at this scale.
- Figures:\
  ![Alternate watermark: log-likelihood](figures/loglik_alternate.png)\
  ![Alternate watermark: detection z-scores](figures/detection_alternate.png)\
  ![Warmup 20 then watermark: log-likelihood](figures/loglik_warmup.png)\
  ![Warmup 20 then watermark: detection z-scores](figures/detection_warmup.png)

### Prefix length m
- Average watermarked log-likelihoods: m=2 (-114.6), m=4 (-108.1), m=6 (-129.5), m=8 (-131.1), m=10 (-131.2).
- Short prefixes weaken the watermark bias (higher likelihoods), while larger m strengthens bias and reduces likelihood.
- Figure:\
  ![Log-likelihood vs prefix length m](figures/loglikelihood_vs_m.png)

### Optional classifier vs. keyed detector
- Keyed detector: ROC AUC ~1.0 on detection z-scores.
- Keyless classifier (10k sequences, 15 epochs): ROC AUC 0.886 - substantially worse than the keyed detector.
- Figure:\
  ![ROC: detector vs classifier](figures/roc_detector_vs_classifier.png)

## Discussion
The keyed Gumbel watermark remains trivially detectable even when watermarking is sparse (alternate steps or post-warmup). Likelihood degradation tracks how often the watermark is applied: alternate < warmup-20 < full watermark. The prefix-length sweep shows a trade-off between fluency and detectability: small m preserves the base chain but weakens bias; larger m pushes sequences off-model and strengthens detection. The classifier experiment highlights that secret-keyed detectors dominate keyless classifiers despite the tiny vocabulary and simple model: without the key, a learned discriminant cannot match the ROC of the keyed statistic.

## Reproduction
- Env: `conda activate "/Users/kenobisan/Documents - local (rinzler)/UCSD_loc/2025/CLASSES/Fall/dsc291_hw/hw8/.conda_env"` (local env). If sandboxed, set `MPLBACKEND=Agg` and writable caches: `MPLCONFIGDIR=$(pwd)/.matplotlib XDG_CACHE_HOME=$(pwd)/.cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
- Run: `python scripts/run_experiments.py` (add `--device cpu` to pin device; `--skip-classifier` to omit the optional experiment).
- Outputs: metrics in `report_data/`; plots in `report/figures/`; this report in `report/report.md` and `report/report.pdf`.
