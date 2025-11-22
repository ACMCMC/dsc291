# DSC 291 Homework 8 - Watermarking a DNA Markov Generator

Authors: Aldan Creo, Benjamin TenWolde, Suraj Ranganath, Nishchay Mahor  
Codex model: GPT-5-based Codex CLI (OpenAI). Claude not used.

## Abstract
We study a keyed Gumbel watermark applied to a simple DNA sequence generator and quantify the resulting trade-offs between generation quality and detectability. Our base model is a 4-token first-order Markov chain over {A, T, G, C}. The watermark perturbs per-step logits with prefix-conditioned pseudo-random Gumbel noise derived from a secret key, and detection is performed using a matched log-likelihood ratio statistic. We evaluate three watermark schedules (full-time, every other token, and post-20-token warmup) and sweep the prefix length used by the pseudo-random function. Across 400 sequences per class, the keyed detector achieves essentially perfect separation between watermarked and plain sequences (ROC AUC close to 1.0) even for sparse watermarking, while the magnitude of the likelihood penalty tracks how aggressively we watermark. A keyless classifier trained on 10k sequences attains substantially worse AUC (0.886), underscoring the advantage of having access to the secret key.

## 1. Introduction
The recent growth of generative models has motivated a parallel line of work on watermarking: embedding a robust, statistical signature into model outputs so that an auditor can later distinguish genuine samples from those produced by a particular generator. For language and image models, most proposed schemes rely on subtle biases in the sampling distribution that are invisible to human consumers but strongly influence aggregate statistics. Understanding these schemes in controlled settings is useful both pedagogically and as a sanity check on theoretical arguments.

In this homework we focus on a deliberately simple setting: a 4-token Markov chain that generates DNA-like sequences. This model is sufficiently low-dimensional that we can compute exact transition probabilities, log-likelihoods, and detection scores without approximation, yet it is complex enough to exhibit meaningful structure. We implement the Gumbel watermarking scheme introduced in lecture, turning the Markov generator into a keyed sampler and equipping ourselves with a statistic that, given the secret key, should separate plain and watermarked sequences.

Our goals are threefold. First, we want to empirically verify that the Gumbel watermark can be detected with high confidence while preserving reasonable sequence quality, as measured by log-likelihood under the base Markov model. Second, we study how sparse watermarking schedules, such as watermarking every other token or only after an initial warmup, affect both quality and detectability. Third, we compare the keyed detector against a purely data-driven classifier that does not have access to the key, asking how much information the key truly provides in this low-dimensional setting.

## 2. Problem Setup and Watermarking Scheme

### 2.1 Base DNA Markov model
The base generator is a first-order Markov chain over the vocabulary {A, T, G, C}. The initial token is drawn uniformly from the four nucleotides. At each subsequent position, with probability 0.4 the chain remains on the current token, and with probability 0.6 it transitions uniformly to one of the four tokens. This construction produces sequences with mild self-repetition and modest diversity while remaining analytically tractable: given any sequence, we can compute its exact log-likelihood under the model by multiplying (and logging) the appropriate transition probabilities.

We implement sampling and log-likelihood evaluation in `scripts/watermarking.py`. All experiments in this report use sequences of length 100 drawn from either the plain Markov model or its watermarked counterpart described next.

### 2.2 Keyed Gumbel watermark
The watermark scheme modifies the per-step sampling distribution while preserving the same support. At time step t, given the prefix x_{1:t-1} and current Markov state, the base model defines a categorical distribution p(x_t | prefix). The watermark draws a vector of Gumbel noises g(prefix) using a pseudo-random function keyed by a secret string and the last m tokens of the prefix. It then forms watermarked logits as log p(x_t | prefix) + g(prefix) and samples x_t from the softmax of these logits.

Crucially, the Gumbel noise is deterministic given the key and prefix. This determinism enables a matched detector: any party with the key can recompute the same Gumbel variables for any sequence and evaluate how consistent the observed tokens are with having been sampled from the watermarked distribution rather than the base Markov model.

We study three watermark schedules that control where this perturbation is applied:
1. Full watermark: apply the Gumbel perturbation at every time step after the initial token.
2. Alternate: watermark only even positions (after the first token), leaving odd positions sampled from the base Markov distribution.
3. Warmup-20: sample the first 20 tokens without watermarking, then switch to full watermark for the remaining positions.

These schedules allow us to probe the effect of watermark sparsity on both sequence quality and detector performance.

### 2.3 Detection statistic
Given a candidate sequence x and the secret key, the detector recomputes the Gumbel noise for each prefix, constructs the watermarked distribution q_wm(x_t | prefix), and compares it to the base distribution p(x_t | prefix). The central statistic is a log-likelihood ratio:

    S(x) = sum_t [log q_wm(x_t | prefix) - log p(x_t | prefix)].

Intuitively, sequences that align with the watermark's directional biases will have large positive S(x), while plain sequences will exhibit negative scores because they are drawn from p rather than q_wm. To normalize across sequences and watermark schedules, we also report a z-score S(x) / sqrt(N_wm), where N_wm is the number of time steps where watermarking is active for that schedule.

In addition to inspecting the distributions of S(x) and its z-score, we compute ROC curves and their area under the curve (AUC) when using S(x) as a detector for the binary task of distinguishing watermarked from plain sequences.

## 3. Experimental Protocol
All experiments are scripted in `scripts/run_experiments.py`. For each watermark schedule, we generate 400 watermarked sequences and 400 plain sequences of length 100 using the same base Markov dynamics. We then compute, for each sequence, the log-likelihood under the base Markov model and the detection statistic S(x) and its z-score. These summary statistics let us quantify quality and detectability in a unified framework.

We adopt a default prefix length m = 6 for the pseudo-random function when studying watermark schedules. To examine the role of m directly, we perform a separate sweep over m in {2, 4, 6, 8, 10}, generating watermarked sequences only and measuring how their log-likelihood under the base model changes as m varies.

To probe how much a detector without access to the secret key can achieve, we conduct an additional experiment with 5,000 watermarked and 5,000 plain sequences. Each sequence is featurized by its unigram frequencies over the four tokens and bigram transition frequencies over the 4x4 possible pairs, yielding a low-dimensional representation. We then train a simple two-layer MLP classifier to predict whether a sequence is watermarked, using 80 percent of the data for training, 12 percent for validation, and 8 percent for testing. Throughout, we log training loss and validation accuracy so that progress is visible.

All runs in this environment execute on CPU; the code will automatically select MPS or CUDA when available. We seed random number generators for reproducibility.

## 4. Results

### 4.1 Full watermarking
We begin with the strongest watermark schedule, in which every token after the first is drawn from the watermarked distribution q_wm. Fig. 1 (log-likelihood under the base Markov model) compares the distribution of log-likelihoods for plain versus watermarked sequences. Plain sequences have an average log-likelihood of approximately -118.6 with standard deviation 6.6, while watermarked sequences have a substantially lower mean of about -129.3 with standard deviation 7.2. This gap of roughly 10.7 nats confirms that full watermarking moves the generator noticeably away from the base Markov model.

Fig. 2 shows the corresponding detection z-scores. Plain sequences cluster around a negative mean z-score of approximately -4.7 (standard deviation about 1.1), while watermarked sequences cluster around a positive mean of roughly 3.9 (standard deviation about 0.9). The separation between these distributions is dramatic: there is essentially no overlap between the bulk of the plain and watermarked z-scores.

Using S(x) as a score in a binary classifier between watermarked and plain sequences yields a ROC curve whose AUC is numerically indistinguishable from 1.0 for this setting. In other words, with access to the key, an auditor can detect full-time watermarked sequences perfectly at this sequence length.

Figures:\
![Fig. 1: Log-likelihood of plain vs. fully watermarked sequences under the base Markov model.](figures/loglik_standard.png)\
![Fig. 2: Detection z-score distributions for plain vs. fully watermarked sequences.](figures/detection_standard.png)

### 4.2 Sparse watermarking schedules
We next examine whether we can reduce the watermark footprint while retaining strong detectability. For the alternate schedule, we watermark only even positions after the first token. This halves the number of watermark-active positions compared to full watermarking. Under this schedule, the mean log-likelihood of watermarked sequences under the base Markov model rises to about -123.8, with standard deviation 6.6, while the plain distribution remains unchanged at -118.6. The penalty relative to plain is therefore smaller than in the full watermark case, as seen in Fig. 3.

The detection z-score distributions for the alternate schedule, shown in Fig. 4, remain strongly separated. Plain sequences have mean z-score around -3.2, while watermarked sequences have mean around 2.7, both with standard deviations close to 0.8-1.2. Although the magnitude of the separation is reduced compared to full watermarking, the ROC AUC computed from S(x) is still effectively 1.0 at this sample size. In practical terms, watermarking every other token almost halves the distortion in likelihood while preserving near-perfect detectability for the keyed detector.

For the warmup-20 schedule, we generate the first 20 tokens according to the plain Markov chain and then switch to full watermarking for the remaining 80 positions. This schedule is intended to reduce distortion in the prefix while allowing strong watermark signal in the bulk of the sequence. As shown in Fig. 5, the average log-likelihood of watermarked sequences under the base Markov model is approximately -126.6 with standard deviation 7.5, lying between the full and alternate schedules. Fig. 6 shows the corresponding detection z-scores: plain sequences now have mean around -4.3, while watermarked sequences have mean about 3.4.

The key observation is that both sparse schedules (alternate and warmup-20) still yield ROC AUC values essentially equal to 1.0. In other words, from the perspective of a keyed detector, these schedules are nearly as easy to detect as the full watermark. However, in terms of log-likelihood penalty under the base model, they are strictly more benign than the full watermark, providing a clear quality-detectability trade-off.

Figures:\
![Fig. 3: Log-likelihood of plain vs. alternate watermark sequences (every other token).](figures/loglik_alternate.png)\
![Fig. 4: Detection z-score distributions for plain vs. alternate watermark sequences.](figures/detection_alternate.png)\
![Fig. 5: Log-likelihood of plain vs. warmup-20 watermark sequences.](figures/loglik_warmup.png)\
![Fig. 6: Detection z-score distributions for plain vs. warmup-20 watermark sequences.](figures/detection_warmup.png)

### 4.3 Effect of prefix length m
The prefix length m used by the pseudo-random function controls how much context influences the Gumbel noise. Intuitively, larger m allows the watermark to encode more information about the preceding sequence and thus bias the distribution in a more complex, structured way. To isolate this effect, we fix the full watermark schedule and vary m in {2, 4, 6, 8, 10}, generating watermarked sequences only.

Fig. 7 plots the average log-likelihood of watermarked sequences under the base Markov model as a function of m. For short prefixes (m = 2 or 4), the average log-likelihoods are surprisingly high, around -114.6 and -108.1 respectively, even higher than the mean of plain sequences. This indicates that with very short prefixes, the particular realization of the keyed Gumbel noise happens to bias the generator toward regions of the Markov chain that have higher base probability mass. In other words, the watermark behaves almost like a mild regularizer toward likely transitions.

As m increases to 6, 8, and 10, the effect flips. The average log-likelihood drops sharply to approximately -129.5, -131.1, and -131.2 respectively, substantially below the plain baseline. In this regime the watermark pushes the generator into parts of the state space that are disfavored under the base Markov model, which is precisely what we expect from an aggressive watermark designed to maximize separability.

These results highlight that m is not simply a monotone knob on quality. Small m values can produce subtle or even "helpful" perturbations depending on the particular key, while larger m systematically amplify bias and reduce fluency. In practice, one would likely tune m jointly with the watermark strength to achieve a desired operating point.

Figure:\
![Fig. 7: Average log-likelihood of watermarked sequences under the base Markov model as a function of prefix length m.](figures/loglikelihood_vs_m.png)

### 4.4 Keyed detector vs. keyless classifier
The experiments above assume the detector has access to the secret key and can reconstruct the watermark distribution exactly. In realistic deployments, one might also face adversaries or third parties without access to the key who nonetheless attempt to learn a discriminator between watermarked and plain sequences from data alone. To quantify the gap between keyed and keyless detection, we train a simple neural classifier on 10,000 sequences (5,000 watermarked and 5,000 plain) using unigram and bigram frequency features.

The classifier is a shallow MLP with a single hidden layer of width 64, trained for 15 epochs with standard optimization hyperparameters. Training progress is monitored via loss and validation accuracy, which quickly plateau around 0.83 validation accuracy. On the held-out test set, the classifier achieves a ROC AUC of 0.886 when distinguishing watermarked from plain sequences. By contrast, the keyed detector based on S(x) achieves ROC AUC near 1.0 on the same task.

Fig. 8 shows the ROC curves for both methods. The classifier curve lies clearly below the keyed detector, indicating that even with relatively large amounts of labeled data, a keyless detector cannot match the performance of the statistic that exploits the exact watermark construction. This gap is important: it suggests that the watermark provides a genuine "backdoor" known only to the key-holder, rather than merely encoding a signal that any powerful classifier could discover.

Figure:\
![Fig. 8: ROC curves for the keyed detector based on the log-likelihood ratio statistic and the keyless classifier trained on unigram+bigram features.](figures/roc_detector_vs_classifier.png)

## 5. Discussion and Conclusion
Taken together, the experiments support the theoretical picture of Gumbel watermarking in a simple Markov setting. When applied at every time step, the watermark introduces a clear and measurable shift in sequence likelihood under the base generator, but the sequences remain structurally similar to plain sequences and are easily detected by a keyed statistic. Sparse schedules, such as watermarking every other token or only after a warmup, reduce the magnitude of the likelihood penalty while leaving detectability essentially intact in our regime of 100-token sequences.

The prefix length m emerges as a nuanced control parameter. For very short prefixes, the watermark may accidentally bias generation toward high-likelihood regions, effectively "hiding" within the natural variability of the model. As m grows, the watermark becomes more expressive and can drive the generator away from the base distribution in ways that are trivial to detect given the key. This behavior suggests that, in higher-dimensional or more realistic models, careful tuning of m and the watermark strength will be necessary to balance utility and robustness.

The comparison between the keyed detector and the keyless classifier underscores the value of the secret key. While a simple MLP trained on bigram features reaches non-trivial AUC, it falls significantly short of the keyed detector. In larger models with richer structure, one would expect this gap to be even more pronounced, since the space of possible watermarks grows and the data requirements for a keyless detector become prohibitive.

Our study is limited to a toy Markov model and short sequences, and does not consider active adversaries who may attempt to remove or distort the watermark. Nonetheless, the results provide a concrete demonstration that the Gumbel watermarking scheme can simultaneously preserve fluency and enable near-perfect keyed detection, even under sparse application. Extending these ideas to higher-order language models, exploring robustness to model misspecification, and designing stronger keyless baselines (e.g., transformer-based discriminators) are natural directions for more in-depth research.

## 6. Reproducibility
All code for this homework resides in the `hw8` directory of the repository. To reproduce the experiments:

1. Create and activate the local conda environment:
   - `conda activate "/Users/kenobisan/Documents - local (rinzler)/UCSD_loc/2025/CLASSES/Fall/dsc291_hw/hw8/.conda_env"`
2. If running in a sandboxed environment, set a non-interactive backend and writable cache directories, for example:\
   `MPLBACKEND=Agg MPLCONFIGDIR=$(pwd)/.matplotlib XDG_CACHE_HOME=$(pwd)/.cache OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`
3. Run the experiment script:\
   `python scripts/run_experiments.py`\
   Optional flags: `--device cpu` to force CPU, `--skip-classifier` to skip the classifier experiment.
4. Inspect outputs:
   - Metrics: `report_data/sequence_metrics.csv`, `report_data/loglikelihood_vs_m.csv`, `report_data/classifier_metrics.json`
   - Figures: `report/figures/*.png`
   - Report: `report/report.md` and the compiled `report/report.pdf`.
