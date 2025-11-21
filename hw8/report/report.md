# DSC 291 Homework 8 — Watermarking DNA Sequences

Claude version: not used in this workflow (OpenAI Codex/GPT-based assistant).

## Overview
- Model: 4-token Markov generator (stay prob 0.4, otherwise uniform switch) implemented in `scripts/watermarking.py`.
- Watermark: Gumbel PRF keyed by a secret string and prefix length `m`; biased logits sampled with torch on the preferred device (MPS > CUDA > CPU).
- Detection: log-likelihood ratio `sum_t log q(x_t|prefix) - log p(x_t|prefix)` with z-score normalization for reporting.
- Experiments/plots created via `scripts/run_experiments.py` (progress bars + per-epoch validation accuracy for the classifier satisfy the “percentage done” requirement).
- Execution note: torch required unsandboxed run in this environment (OpenMP shared memory); code prefers MPS and will fall back to CPU automatically.

## Experimental Setup
- Default run: 400 sequences per class, length 100, prefix length `m=6`, key `"dsc291-secret-key"`.
- Variants:
  1. Standard watermark on every token after the first.
  2. Watermark every other token (`alternate=True`).
  3. Plain first 20 tokens, then watermark.
- Prefix sweep: `m in {2,4,6,8,10}` (watermarked samples only).
- Optional experiment: 5k watermarked + 5k plain sequences, bigram/unigram features, 15-epoch torch classifier (progress logged each epoch), compared to detector ROC.
- Outputs land in `report_data/` and `report/figures/`.

## Results
### Baseline watermark vs plain
- Log-likelihoods under plain model: plain mean -118.6 (std 6.6), watermarked mean -129.3 (std 7.2); watermarking lowers likelihood as expected (`report/figures/loglik_standard.png`).
- Detection z-scores: plain mean -4.75 (std 1.13), watermarked mean 3.87 (std 0.86); detector ROC AUC ~1.0 (`report/figures/detection_standard.png`).
- Figures:\
  ![Standard watermark: log-likelihood](figures/loglik_standard.png)\
  ![Standard watermark: detection z-scores](figures/detection_standard.png)

### Modified watermarking
- Every other token: watermarked log-likelihood mean -123.8; detection z mean 2.71 vs plain -3.23; detector AUC ~1.0 (`report/figures/loglik_alternate.png`, `report/figures/detection_alternate.png`).
- Warmup 20 tokens: watermarked log-likelihood mean -126.6; detection z mean 3.39 vs plain -4.27; detector AUC ~1.0 (`report/figures/loglik_warmup.png`, `report/figures/detection_warmup.png`).
- Observation: partially applied watermarks reduce separability slightly (mean z shrinks) but remain easily detectable; log-likelihood penalty is milder for alternating injection than full watermark.
- Figures:\
  ![Alternate watermark: log-likelihood](figures/loglik_alternate.png)\
  ![Alternate watermark: detection z-scores](figures/detection_alternate.png)\
  ![Warmup 20 then watermark: log-likelihood](figures/loglik_warmup.png)\
  ![Warmup 20 then watermark: detection z-scores](figures/detection_warmup.png)

### Prefix length sweep
- Average watermarked log-likelihoods by m (`report/figures/loglikelihood_vs_m.png`, data in `report_data/loglikelihood_vs_m.csv`):
  - m=2: -114.6, m=4: -108.1, m=6: -129.5, m=8: -131.1, m=10: -131.2.
- Observation: shorter prefixes (2–4) bias less strongly (higher likelihood), larger m pushes samples further from the base model and lowers likelihood.
- Figure:\
  ![Log-likelihood vs prefix length m](figures/loglikelihood_vs_m.png)

### Optional classifier experiment
- Dataset: 10k sequences (5k watermarked, 5k plain), length 100, m=6.
- Torch classifier (unigram+bigram features, 64-hidden- unit MLP) trained 15 epochs with tqdm progress and per-epoch val accuracy (~0.83 by epoch 15).
- ROC/AUC (`report/figures/roc_detector_vs_classifier.png`, `report_data/classifier_metrics.json`):
  - Detector (with key): AUC ~1.0.
  - Keyless classifier: AUC ~0.886 — noticeably weaker than keyed detector but above chance.
- Figure:\
  ![ROC: detector vs classifier](figures/roc_detector_vs_classifier.png)

## Discussion
- Quality vs detectability: Watermarked sequences remain fluent but have lower likelihood under the plain Markov model, signaling detectability. Detector scores cleanly separate classes because the keyed Gumbel noise is strong relative to the small vocabulary.
- Modifications: Alternating watermarking or delaying start softens the log-likelihood hit and pulls detection scores closer to zero, yet keyed detection still separates perfectly on these settings.
- Prefix length: Small m keeps text closer to the base model (higher likelihood) but reduces watermark signal; very large m increases detectability at the cost of quality.
- Training visibility: Progress bars and val accuracy in `run_experiments.py` expose epoch percentages, satisfying the “know where we are in training” requirement.

## Reproduction Notes
- Activate env: `conda activate "/Users/kenobisan/Documents - local (rinzler)/UCSD_loc/2025/CLASSES/Fall/dsc291_hw/hw8/.conda_env"` (or use `conda run -p ./.conda_env ...`).
- Generate all artifacts (uses auto device selection; set `--device cpu` if MPS/CUDA unavailable):\
  `MPLBACKEND=Agg MPLCONFIGDIR=$(pwd)/.matplotlib XDG_CACHE_HOME=$(pwd)/.cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/run_experiments.py`
- Outputs: metrics in `report_data/sequence_metrics.csv`, `report_data/loglikelihood_vs_m.csv`, classifier stats in `report_data/classifier_metrics.json`, plots under `report/figures/`.
