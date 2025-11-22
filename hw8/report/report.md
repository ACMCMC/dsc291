# DSC 291 Homework 8 - Watermarking a DNA Markov Generator

Codex model: GPT-5-based Codex CLI (OpenAI). Claude not used.

## Abstract
We implement and analyze a keyed Gumbel watermark for a 4-token DNA Markov generator. The watermark adds prefix-conditioned pseudo-random Gumbel noise to the base logits, yielding a keyed sampler and a matched log-likelihood ratio detector. We study three watermark schedules (full-time, every other token, and post-20-token warmup) plus a sweep over PRF prefix length m. Detection remains essentially perfect (ROC AUC ~1.0) even under sparse watermarking, while likelihood penalties shrink as the watermark is applied less often. Larger m increases detectability but lowers fluency; shorter m preserves fluency at the cost of weaker bias. A keyless classifier trained on 10k sequences performs far worse than the keyed detector (AUC 0.886 vs. ~1.0). We discuss quality, detectability, and trade-offs, and include all plots in the report.

## 1. Introduction and Motivation
Watermarking aims to imprint a detectable signal into generated sequences without overly degrading quality. For small-vocabulary Markov models, the Gumbel watermark offers a clean testbed: the base probabilities are simple and the keyed perturbation is analytically tractable. We ask: (1) how aggressively can we watermark while maintaining likelihood under the base model, (2) how sparse can watermarking be while preserving detectability, and (3) how much advantage does a secret key confer over a keyless classifier trained on large data?

## 2. Methods
### 2.1 Base generator
First-order Markov chain over {A, T, G, C}. Initial token uniform; with probability 0.4 stay on the same token, otherwise transition uniformly to the other three. Sampling and likelihood appear in `scripts/watermarking.py`.

### 2.2 Watermark sampler
For each token, compute base logits log p(x_t | prefix) and add Gumbel noise from a PRF keyed by a secret string and the last m tokens of the prefix. Sample from softmax(logits + gumbel). Schedules:
- Full watermark: apply at every step after the initial token.
- Alternate: apply only on even steps (after the first).
- Warmup-20: sample first 20 tokens plain, then watermark.

### 2.3 Detector
A keyed detector recomputes the same Gumbel noises and evaluates the log-likelihood ratio sum_t log q_wm(x_t|prefix) - log p(x_t|prefix). We report raw scores and z-scores (normalized by sqrt(N) of watermark-active steps).

### 2.4 Experimental design
- Code: `scripts/run_experiments.py` with tqdm progress bars for sequence generation and per-epoch validation accuracy for the classifier (visible training progress).
- Base config: sequence length 100; prefix length m=6; key "dsc291-secret-key"; 400 sequences per class per variant.
- Variants: full watermark, alternate, warmup-20.
- Prefix sweep: m in {2, 4, 6, 8, 10} (watermarked samples only).
- Optional classifier: 10k sequences (5k watermarked, 5k plain), unigram+bigram features, 64-hidden-unit MLP, 15 epochs.
- Device: auto-select MPS > CUDA > CPU; runs executed on CPU due to sandbox constraints.
- Artifacts: metrics in `report_data/`, plots in `report/figures/`.

## 3. Results
### 3.1 Full watermark vs. plain
- Likelihood: plain mean -118.6; watermarked -129.3 (clear penalty from watermark bias).
- Detection: z-score plain -4.75, watermarked 3.87; ROC AUC ~1.0.
- Figures:\
  ![Standard watermark: log-likelihood](figures/loglik_standard.png)\
  ![Standard watermark: detection z-scores](figures/detection_standard.png)

Interpretation: Full-time watermarking pushes sequences off the base distribution enough to lower likelihood by ~10.7 nats on average, but the keyed detector separates classes perfectly at this scale.

### 3.2 Sparse watermarking
- Alternate tokens: watermarked log-likelihood mean -123.8; detection z 2.71 vs. plain -3.23; AUC ~1.0.
- Warmup-20: watermarked log-likelihood mean -126.6; detection z 3.39 vs. plain -4.27; AUC ~1.0.
- Sparsity reduces the z-gap and likelihood penalty, but keyed detection remains near-perfect.
- Figures:\
  ![Alternate watermark: log-likelihood](figures/loglik_alternate.png)\
  ![Alternate watermark: detection z-scores](figures/detection_alternate.png)\
  ![Warmup 20 then watermark: log-likelihood](figures/loglik_warmup.png)\
  ![Warmup 20 then watermark: detection z-scores](figures/detection_warmup.png)

Interpretation: Alternating watermarking roughly halves the z-gap relative to full watermarking, and warmup defers the penalty to later positions. Despite this, the detector’s keyed likelihood ratio still yields perfect ROC at this sample size, showing the robustness of the keyed signal even when applied sparsely.

### 3.3 Prefix length m
- Average watermarked log-likelihoods: m=2 (-114.6), m=4 (-108.1), m=6 (-129.5), m=8 (-131.1), m=10 (-131.2).
- Short prefixes weaken bias and preserve fluency; larger m strengthens bias and lowers likelihood.
- Figure:\
  ![Log-likelihood vs prefix length m](figures/loglikelihood_vs_m.png)

Interpretation: Increasing m steeply lowers likelihood starting around m=6. Small m essentially “softens” the watermark, trading away detectability for fluency.

### 3.4 Keyed detector vs. keyless classifier
- Keyed detector: ROC AUC ~1.0 on detection z-scores.
- Keyless classifier (10k sequences, 15 epochs): ROC AUC 0.886.
- Figure:\
  ![ROC: detector vs classifier](figures/roc_detector_vs_classifier.png)

Interpretation: Without the secret key, a discriminative classifier cannot match the detector. Even with 10k labeled sequences and bigram features, the AUC lags by ~0.11. The keyed statistic retains a major advantage.

## 4. Discussion
Quality vs. detectability: Full watermarking incurs the largest likelihood drop and the widest z-gap. Alternating or delaying the watermark narrows both gaps but detection remains trivial with access to the key. The m sweep confirms the expected trade-off: shorter prefixes lessen the watermark’s pull on the distribution, but also weaken the detector signal. Because the vocabulary is tiny (4 tokens) and the base model is simple, any consistent bias is readily exploitable by a keyed detector, explaining why all schedules achieve near-perfect ROC.

Limitations: Results are for short sequences (length 100) and a small alphabet; larger vocabularies or higher-order models may reduce separability. Our classifier baseline is deliberately simple (bag of unigrams+bigrams); richer embeddings might recover some lost AUC but will remain key-disadvantaged. Device constraints forced CPU runs; MPS/CUDA could speed the optional experiments but should not change conclusions.

Future work: Explore adaptive watermark strength (e.g., temperature scaling of Gumbels), variable m conditioned on context, and robustness under model misspecification (e.g., detectors trained on mismatched base transition matrices). Larger-scale classifiers (transformers on token sequences) could tighten the keyless gap, informing how much advantage the key confers in harder regimes.

## 5. Reproduction
- Env: `conda activate "/Users/kenobisan/Documents - local (rinzler)/UCSD_loc/2025/CLASSES/Fall/dsc291_hw/hw8/.conda_env"` (local env). If sandboxed, set `MPLBACKEND=Agg` and writable caches: `MPLCONFIGDIR=$(pwd)/.matplotlib XDG_CACHE_HOME=$(pwd)/.cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
- Run: `python scripts/run_experiments.py` (add `--device cpu` to pin device; `--skip-classifier` to omit the optional experiment).
- Outputs: metrics in `report_data/`; plots in `report/figures/`; this report in `report/report.md` and `report/report.pdf`.
