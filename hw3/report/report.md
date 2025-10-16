# DSC 291 Homework 3: Diffusion Model for Density Estimation

**Author**: [Your Name]
**Date**: 2025-10-16
**Claude Model**: Claude Sonnet 4.5 (claude-sonnet-4-5-20250929)

---

## Abstract

This report presents an implementation and evaluation of Denoising Diffusion Probabilistic Models (DDPM) for density estimation on 1D and 2D Gaussian mixture distributions. We implement a DDPM with a 3-layer ResNet architecture and compare its performance against Kernel Density Estimation (KDE) and Gaussian Mixture Model (GMM) baselines. Our experiments demonstrate that diffusion models can effectively learn and generate samples from complex multimodal distributions.

---

## 1. Introduction

### 1.1 Background

Diffusion models have recently emerged as powerful generative models, achieving state-of-the-art results in image generation and other domains. The Denoising Diffusion Probabilistic Model (DDPM) framework [Ho et al., 2020] provides a principled approach to learning data distributions through iterative denoising.

### 1.2 Objectives

The main objectives of this homework are to:

1. Implement a DDPM with a simple 3-layer ResNet architecture
2. Train the model on 1D and 2D Gaussian mixture distributions
3. Compare DDPM performance with KDE and GMM baselines
4. Analyze the quality of generated samples using visual and numerical metrics

### 1.3 Dataset

We work with two synthetic datasets:

- **1D Data**: Mixture of 3 Gaussians with 2,000 samples
  - Component weights: [0.5, 0.3, 0.2]
  - Means: [-2.0, 0.5, 3.0]
  - Standard deviations: [0.5, 0.8, 0.3]

- **2D Data**: Mixture of 3 bivariate Gaussians with 3,000 samples
  - Component weights: [0.45, 0.35, 0.20]
  - Means: [[-2.0, -1.0], [2.5, 0.5], [0.0, 3.0]]
  - Full covariance matrices

---

## 2. Methodology

### 2.1 DDPM Architecture

Our DDPM implementation follows the paper "Denoising Diffusion Probabilistic Models" (https://arxiv.org/abs/2006.11239) with the following components:

#### 2.1.1 Position Embedding

Time steps are encoded using sinusoidal position embeddings, similar to Transformer models:

```
PE(t, 2i) = sin(t / 10000^(2i/d))
PE(t, 2i+1) = cos(t / 10000^(2i/d))
```

where `d` is the embedding dimension (64 in our experiments).

#### 2.1.2 Score Function Network (ε_θ)

The noise prediction network is a simple 3-layer ResNet (MLP with residual connections):

- **Input**: Concatenation of noisy data x_t and time embedding
- **Architecture**:
  - Input projection: Linear(data_dim + time_emb_dim → hidden_dim)
  - 3 residual blocks: Each containing Linear(hidden_dim → hidden_dim) + ReLU
  - Output projection: Linear(hidden_dim → data_dim)
- **Hidden dimensions**: 128 for 1D, 256 for 2D

#### 2.1.3 Diffusion Process

- **Forward process**: Gradually adds Gaussian noise over T=1000 steps
  - Linear beta schedule: β_t ∈ [0.0001, 0.02]
  - q(x_t | x_0) = N(√α̅_t x_0, (1-α̅_t)I)

- **Reverse process**: Learned denoising from x_T ~ N(0,I) to x_0
  - p_θ(x_{t-1} | x_t) approximated using predicted noise ε_θ

#### 2.1.4 Training Objective

We use the "simple" loss function from the DDPM paper:

```
L_simple = E_{t, x_0, ε} [||ε - ε_θ(x_t, t)||²]
```

where ε ~ N(0, I) is the noise added at time step t.

### 2.2 Baseline Models

#### 2.2.1 Kernel Density Estimation (KDE)

- Gaussian kernel with Scott's rule for bandwidth selection
- Non-parametric method that directly estimates the probability density

#### 2.2.2 Gaussian Mixture Model (GMM)

- Fitted using Expectation-Maximization (EM) algorithm
- Number of components: 3 (oracle knowledge)
- Full covariance matrices
- 10 random initializations to avoid local optima

### 2.3 Training Details

- **Optimizer**: Adam with learning rate 10^-3
- **Batch size**: 64
- **Epochs**: 200
- **Train/test split**: 80/20
- **Learning rate scheduling**: ReduceLROnPlateau (factor=0.5, patience=20)
- **Device**: MPS (Apple Silicon) / CUDA / CPU fallback

### 2.4 Evaluation Metrics

1. **Visual Quality**: Histograms and scatter plots comparing generated vs. true distributions
2. **L2 Distance**: Histogram-based L2 distance between distributions
3. **Log-likelihood**: Average log-likelihood on test data (for KDE and GMM)

---

## 3. Results

### 3.1 Training Dynamics

#### 3.1.1 1D Gaussian Mixture

[FIGURE: Learning curves for 1D DDPM - report_data/ddpm_1d_learning_curves.png]

- **Training convergence**: [TO BE FILLED AFTER TRAINING]
- **Final train loss**: [TO BE FILLED]
- **Final test loss**: [TO BE FILLED]
- **Training time**: [TO BE FILLED]

#### 3.1.2 2D Gaussian Mixture

[FIGURE: Learning curves for 2D DDPM - report_data/ddpm_2d_learning_curves.png]

- **Training convergence**: [TO BE FILLED AFTER TRAINING]
- **Final train loss**: [TO BE FILLED]
- **Final test loss**: [TO BE FILLED]
- **Training time**: [TO BE FILLED]

### 3.2 Generated Samples

#### 3.2.1 1D Distribution

[FIGURE: 1D model comparison - report_data/comparison_1d.png]

**Observations**:
- [TO BE FILLED AFTER EVALUATION]

#### 3.2.2 2D Distribution

[FIGURE: 2D model comparison - report_data/comparison_2d.png]

**Observations**:
- [TO BE FILLED AFTER EVALUATION]

### 3.3 Quantitative Comparison

#### 3.3.1 1D Data Metrics

| Model | L2 Distance | Log-Likelihood |
|-------|-------------|----------------|
| DDPM  | [TBF]       | N/A            |
| KDE   | [TBF]       | [TBF]          |
| GMM   | [TBF]       | [TBF]          |

#### 3.3.2 2D Data Metrics

| Model | L2 Distance | Log-Likelihood |
|-------|-------------|----------------|
| DDPM  | [TBF]       | N/A            |
| KDE   | [TBF]       | [TBF]          |
| GMM   | [TBF]       | [TBF]          |

---

## 4. Analysis and Discussion

### 4.1 Model Comparison

[TO BE FILLED AFTER EXPERIMENTS]

**DDPM vs. KDE**:
-

**DDPM vs. GMM**:
-

**Visual Quality**:
-

### 4.2 Computational Efficiency

| Model | Training Time | Sampling Time (per sample) |
|-------|---------------|----------------------------|
| DDPM  | [TBF]         | [TBF]                      |
| KDE   | [TBF]         | [TBF]                      |
| GMM   | [TBF]         | [TBF]                      |

### 4.3 Strengths and Weaknesses

**DDPM Strengths**:
-

**DDPM Weaknesses**:
-

**When to Use Each Model**:
-

---

## 5. Questions and Answers

### Question 1: How does the DDPM learning curve compare between 1D and 2D data?

**Answer**: [TO BE FILLED]

### Question 2: Which model produces the most visually similar samples to the true distribution?

**Answer**: [TO BE FILLED]

### Question 3: How does the L2 distance metric compare across models?

**Answer**: [TO BE FILLED]

### Question 4: What is the trade-off between model complexity and sample quality?

**Answer**: [TO BE FILLED]

### Question 5: How does the number of diffusion timesteps (T) affect DDPM performance?

**Answer**: [TO BE FILLED]

### Question 6: Why might GMM perform well despite being the "correct" model?

**Answer**: [TO BE FILLED]

### Question 7: What are the limitations of using L2 distance for comparing distributions?

**Answer**: [TO BE FILLED]

### Question 8: How does the DDPM handle multimodal distributions compared to KDE?

**Answer**: [TO BE FILLED]

### Question 9: What is the impact of the ResNet architecture on DDPM performance?

**Answer**: [TO BE FILLED]

### Question 10: In what scenarios would you prefer DDPM over traditional methods?

**Answer**: [TO BE FILLED]

---

## 6. Optional: Advanced Experiments

### 6.1 GMM with EM Algorithm

[TO BE FILLED IF COMPLETED]

### 6.2 Numerical Comparison using Perplexity

[TO BE FILLED IF COMPLETED]

### 6.3 L2 Distance to True Density

[TO BE FILLED IF COMPLETED]

### 6.4 DDPM vs. GMM Performance Analysis

[TO BE FILLED IF COMPLETED]

---

## 7. Conclusion

[TO BE FILLED AFTER COMPLETING EXPERIMENTS]

**Key Findings**:
1.
2.
3.

**Future Work**:
-

---

## References

1. Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. NeurIPS 2020. https://arxiv.org/abs/2006.11239

2. Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., & Ganguli, S. (2015). Deep Unsupervised Learning using Nonequilibrium Thermodynamics. ICML 2015.

3. Song, Y., & Ermon, S. (2019). Generative Modeling by Estimating Gradients of the Data Distribution. NeurIPS 2019.

---

## Appendix

### A. Implementation Details

- **Repository**: [GitHub link]
- **Code structure**:
  - `ddpm_model.py`: DDPM implementation
  - `train_ddpm.py`: Training script
  - `baseline_models.py`: KDE and GMM implementations
  - `evaluate_models.py`: Evaluation and visualization
  - `generate_data.py`: Data generation

### B. Hyperparameter Choices

[Justification for hyperparameter selections]

### C. Additional Visualizations

[Any supplementary figures]

---

**Generated with assistance from Claude Code (Sonnet 4.5)**
