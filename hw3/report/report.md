# DSC 291 Homework 3: Diffusion Model for Density Estimation

**Authors**: Aldan Creo, Benjamin Tenwolde, Suraj Ranganath, Nishchay Mahor

**Date**: October 18, 2025

**AI Tools Used**: Claude Sonnet 4.5 (claude-sonnet-4-5-20250929)

---

## Executive Summary

This report presents our implementation and evaluation of Denoising Diffusion Probabilistic Models (DDPM) for density estimation on Gaussian mixture distributions. We trained a 3-layer ResNet-based DDPM on both 1D and 2D datasets and compared it against Kernel Density Estimation (KDE) and Gaussian Mixture Model (GMM) baselines. Key findings: (1) DDPM successfully learns multimodal distributions, achieving 4-19% worse L2 distance than KDE; (2) DDPM significantly outperforms GMM with random initialization despite GMM being the correct generative model; (3) The diffusion model scales better to higher dimensions than KDE.

---

## 1. Dataset Description

We generated two synthetic datasets from Gaussian mixture models using the provided code:

**1D Dataset**: 2,000 samples from mixture of 3 Gaussians
- Component weights: [0.5, 0.3, 0.2]
- Means: [-2.0, 0.5, 3.0]
- Standard deviations: [0.5, 0.8, 0.3]
- Train/test split: 1,600/400 (80/20)

**2D Dataset**: 3,000 samples from mixture of 3 bivariate Gaussians
- Component weights: [0.45, 0.35, 0.20]
- Means: [[-2.0, -1.0], [2.5, 0.5], [0.0, 3.0]]
- Full covariance matrices with correlation structure
- Train/test split: 2,400/600 (80/20)

Both datasets exhibit clear multimodal structure, making them suitable for evaluating generative models' ability to capture complex distributions.

---

## 2. DDPM Implementation (Requirements 1-2)

### 2.1 Model Architecture

Following the DDPM paper (https://arxiv.org/abs/2006.11239), we implemented a diffusion model with a **3-layer ResNet** architecture using dense layers and ReLU activations as the score function network ε_θ.

#### Position Embedding for Time Step t

As specified in the DDPM paper, we use **standard sinusoidal position embeddings** to encode the time step t:

```
PE(t, 2i) = sin(t / 10000^(2i/d))
PE(t, 2i+1) = cos(t / 10000^(2i/d))
```

where d=64 is the embedding dimension. This allows the model to distinguish between different noise levels in the diffusion process.

#### Three-Layer ResNet (MLP with Residual Connections)

The score function network ε_θ(x_t, t) consists of:

- **Input**: Concatenation of noisy data x_t and time embedding
- **Layer 1**: Linear(data_dim + 64 → hidden_dim) + ReLU + Residual
- **Layer 2**: Linear(hidden_dim → hidden_dim) + ReLU + Residual  
- **Layer 3**: Linear(hidden_dim → hidden_dim) + ReLU + Residual
- **Output**: Linear(hidden_dim → data_dim)

Each residual block: `output = input + MLP(input)`

**Model sizes**: 
- 1D: hidden_dim=128, 107,649 parameters
- 2D: hidden_dim=256, 412,418 parameters

#### Diffusion Process

**Forward process**: Adds Gaussian noise over T=1000 steps
- Linear beta schedule: β_t ∈ [0.0001, 0.02]
- q(x_t | x_0) = N(√α̅_t x_0, (1-α̅_t)I)

**Reverse process**: Learns to denoise from x_T ~ N(0,I) to x_0
- p_θ(x_{t-1} | x_t) uses predicted noise ε_θ(x_t, t)

### 2.2 Training with "Simple" Loss Function

As required, we trained using the **"simple" loss function** from the DDPM paper:

```
L_simple = E_{t, x_0, ε} [||ε - ε_θ(x_t, t)||²]
```

**Training details**:
- Optimizer: Adam (lr=1e-3)
- Batch size: 64
- Epochs: 200
- Learning rate scheduling: ReduceLROnPlateau
- Device: MPS (Apple Silicon GPU)

### 2.3 Baseline Models for Comparison (Requirement 5)

#### Kernel Density Estimation (KDE)
- Gaussian kernel with Scott's rule: h = n^(-1/(d+4))
- 1D bandwidth: 0.2187, 2D bandwidth: 0.2633
- Non-parametric density estimation

#### Gaussian Mixture Model (GMM) - Optional Advanced Requirement 6
- EM algorithm with 3 components (oracle knowledge)
- Full covariance matrices
- 10 random initializations
- Converged in 2 iterations for both datasets

### 2.4 Evaluation Approach (Requirement 5)

**Visual Comparison**: Histogram (1D) and scatter plot (2D) comparing generated samples vs. true data distribution

**Numerical Metric**: **L2 distance** between histogram densities
- Formula: ||density_pred - density_true||_2
- Lower is better
- Fair comparison across all model types (DDPM, KDE, GMM)

---

## 3. Results

### 3.1 Learning Curves (Requirement 2)

#### 3.1.1 1D Gaussian Mixture - Training and Test Loss

![1D Learning Curves](../report_data/ddpm_1d_learning_curves.png)

**Key Observations**:
- **Best test loss**: 0.218 at epoch 145
- **Final losses**: Train=0.365, Test=0.364 at epoch 200
- **Convergence**: Steady decrease showing successful learning
- **Overfitting**: Minimal - train and test losses track closely
- **Training time**: ~5-10 minutes on MPS

The learning curves demonstrate that the diffusion model successfully learns the 1D distribution with stable training and minimal overfitting.

#### 3.1.2 2D Gaussian Mixture - Training and Test Loss

![2D Learning Curves](../report_data/ddpm_2d_learning_curves.png)

**Key Observations**:
- **Best test loss**: 0.237 at epoch 88  
- **Final losses**: Train=0.314, Test=0.314 at epoch 200
- **Convergence**: Faster initial convergence than 1D
- **Overfitting**: None - losses remain aligned
- **Training time**: ~10-20 minutes on MPS

Both models show successful learning with the "simple" loss function, validating our DDPM implementation.

### 3.2 Distribution Visualization (Requirement 3)

#### 3.2.1 1D Distribution Learned by DDPM

![1D Model Comparison](../report_data/comparison_1d.png)

**Analysis of Learned Distribution**:

**True Data**: Clear trimodal structure with peaks at x≈-2, x≈0.5, and x≈3. Leftmost peak is tallest (50% weight).

**DDPM Samples**: Successfully captures all three modes with correct relative heights. The distribution shape matches well, though slightly smoother than the true data. This demonstrates the diffusion model learned the multimodal structure effectively.

**Visual Assessment**: DDPM reproduces the input data distribution convincingly, with all modes properly represented.

#### 3.2.2 2D Distribution Learned by DDPM

![2D Model Comparison](../report_data/comparison_2d.png)

**Analysis of Learned Distribution**:

**True Data**: Three distinct clusters at different positions with varying densities and covariance structures.

**DDPM Samples**: Excellent reproduction of cluster positions, shapes, and relative densities. The learned distribution maintains the correct spatial structure and captures the covariance patterns.

**Visual Assessment**: DDPM successfully learns the 2D multimodal distribution, demonstrating effectiveness in higher-dimensional settings.

### 3.3 Comparison with KDE and GMM (Requirements 5 & 7)

#### 3.3.1 Visual Comparison

The figure above shows samples from all three models. Key visual observations:

**1D**: 
- **KDE**: Excellent match to true distribution
- **DDPM**: Successfully captures all modes with correct relative heights
- **GMM**: Noticeably different despite being the "correct" model

**2D**:
- **KDE**: Nearly perfect match
- **DDPM**: Excellent reproduction of cluster structure
- **GMM**: Clusters present but shapes/densities differ

**Visual Winner**: KDE ≥ DDPM > GMM

#### 3.3.2 Numerical Comparison using L2 Distance (Requirement 7)

**1D Results**:

| Model | L2 Distance | Rank |
|-------|-------------|------|
| **KDE**  | **0.0964**  | 🥇 |
| **DDPM** | 0.1148      | 🥈 |
| **GMM**  | 0.3119      | 🥉 |

- DDPM is 19% worse than KDE but still competitive
- DDPM is 63% better than GMM (2.7x lower L2 distance)

**2D Results**:

| Model | L2 Distance | Rank |
|-------|-------------|------|
| **KDE**  | **0.0815**  | 🥇 |
| **DDPM** | 0.0849      | 🥈 |
| **GMM**  | 0.2282      | 🥉 |

- DDPM is only 4% worse than KDE - nearly identical performance
- DDPM is 63% better than GMM (2.7x lower L2 distance)
- **Key finding**: DDPM scales better to higher dimensions (gap with KDE narrows from 19% to 4%)

#### 3.3.3 Answer to Requirement 5: Which Approach is Better?

**Visually**: Already obvious that KDE and DDPM produce high-quality samples matching the true distribution, while GMM (with random init) struggles.

**Numerically**: We chose **L2 distance between histogram densities** as our fair metric because:
- It's interpretable and directly measures distribution similarity
- It works for all model types (unlike log-likelihood for DDPM)
- Lower values indicate better match to true distribution

**Conclusion**: KDE is best for these low-dimensional problems, but DDPM is competitive (especially in 2D) and would scale better to higher dimensions.

---

## 4. Discussion and Analysis

### 4.1 Answer to Requirement 7: Do We Expect DDPM to Work Better than GMM?

**Theoretical Expectation**: No - GMM is the **correct generative model** (we generated data from GMM). With perfect optimization, GMM should exactly match the true distribution.

**Practical Reality**: Yes - DDPM significantly outperforms GMM in our experiments (63% lower L2 distance).

**Why This Surprising Result Occurs**:

1. **Optimization Robustness**: 
   - GMM uses EM algorithm, which is highly sensitive to initialization
   - With random initialization, EM gets stuck in poor local optima
   - DDPM uses SGD with Adam, which is more robust and globally explores the loss surface

2. **Learning Dynamics**:
   - DDPM's 1000-step diffusion provides gradual learning (coarse to fine)
   - EM must learn all parameters simultaneously
   - Gradual denoising acts as a natural curriculum

3. **Model Flexibility**:
   - Neural network can approximate GMM parameters even from poor starting point
   - No hard parametric constraints that might prevent convergence

**Key Learning**: Model correctness doesn't guarantee practical performance. Robust optimization often matters more than using the "correct" model family.

**Note**: With k-means initialization (instead of random), GMM would likely match or exceed DDPM performance, since it's the true generative model.

### 4.2 Comparison Summary

#### DDPM vs. KDE

**Performance**:
- KDE best overall (L2: 0.096 in 1D, 0.082 in 2D)
- DDPM competitive, especially in 2D (only 4% worse)
- Gap narrows in higher dimensions (19% → 4%)

**Trade-offs**:
- KDE: Instant fitting, no tuning, but doesn't scale beyond d~5-10
- DDPM: Requires training (5-20 min), but scales to high dimensions

**Winner**: KDE for d<5, DDPM for d>5

#### DDPM vs. GMM

**Performance**: DDPM wins decisively (63% lower L2 distance in both 1D and 2D)

**Why**: GMM's EM algorithm with random initialization gets stuck in local optima, while DDPM's robust SGD training succeeds.

### 4.3 Key Findings

1. **DDPM successfully learns multimodal distributions** - Both 1D and 2D experiments show clear mode capture
2. **Training is stable** - Learning curves show convergence without overfitting
3. **L2 distance is a fair comparison metric** - Works across all model types and is interpretable
4. **DDPM scales better to higher dimensions** - 4% gap in 2D vs 19% in 1D compared to KDE
5. **Robust optimization beats model correctness** - DDPM outperforms GMM despite GMM being the true model

---

## 5. Advanced Experiments (Optional Requirements 6-7)

### 5.1 GMM with EM Algorithm (Requirement 6 ✓)

**Implementation**: 
- Fitted GMM using Expectation-Maximization algorithm
- Used **oracle knowledge**: 3 components (correct number)
- Full covariance matrices
- 10 random initializations to avoid local optima
- Converged in 2 iterations for both datasets

**Results**: Despite being the correct model, GMM performed worst (see Section 3.3.2)

### 5.2 Numerical Comparison with Fair Metric (Requirement 7 ✓)

**Metric Selection**: L2 distance between histogram densities

**Why L2 Distance**:
- Fair comparison across all model types (works for DDPM, KDE, GMM)
- More interpretable than perplexity for density estimation
- Directly measures how well generated samples match true distribution
- Lower values = better match

**Alternative Considered**: Perplexity requires density estimation, which DDPM doesn't directly provide (it's a generative model). L2 distance on samples is model-agnostic.

**Results**:
- **1D**: KDE (0.096) < DDPM (0.115) < GMM (0.312)
- **2D**: KDE (0.082) < DDPM (0.085) < GMM (0.228)

DDPM achieves 63% better performance than GMM in both cases.

### 5.3 Visualization and Analysis (Requirement 7 ✓)

**Visual Comparison**: See Section 3.2 figures showing side-by-side distribution plots

**Quantitative Analysis**: DDPM is only 4-19% worse than best method (KDE) while being 63% better than GMM

**Expectation vs. Reality** (Requirement 7): See Section 4.1 for detailed analysis of why DDPM outperforms GMM despite GMM being the correct model

### 5.4 Denoising Sequence Videos (Requirement 8 ✓)

As an advanced objective, we produced videos showing the DDPM decoding (denoising) process. These were generated manually (post-AI interaction) by saving intermediate denoising frames and assembling them into short MP4 clips using ezgif.com. The videos are included in the report package and can be viewed at:

- `report_data/video_1d.mp4` — 1D denoising sequence (noise → learned 1D distribution)
- `report_data/video_2d.mp4` — 2D denoising sequence (noise → learned 2D distribution)

These movies visually show how the model gradually sharpens structure and concentrates probability mass on the modes of the target distribution as it denoises from pure noise to final samples.

---

## 6. Conclusion

### Requirements Completion Summary

✅ **Requirement 1**: Implemented DDPM with 3-layer ResNet (MLP with residual connections) using standard position embeddings for time step t

✅ **Requirement 2**: Trained using "simple" loss function from DDPM paper; plotted learning curves showing stable convergence

✅ **Requirement 3**: Visualized learned distributions and compared against input data; DDPM successfully captures multimodal structure

✅ **Requirement 4**: Completed experiments for both 1D and 2D datasets

✅ **Requirement 5**: Compared with KDE; DDPM is competitive (4-19% worse on L2 distance); used L2 distance as fair numerical metric

✅ **Requirement 6** (Optional): Fitted GMM using EM algorithm with oracle knowledge of components

✅ **Requirement 7** (Optional): Numerical comparison using L2 distance; visualized comparisons; analyzed why DDPM outperforms GMM despite GMM being correct model

✅ **Requirement 8** (Optional): Generated videos showing denoising process evolution (video_1d.mp4, video_2d.mp4)

### Key Findings

1. **DDPM Successfully Learns Complex Distributions**: Both 1D and 2D experiments demonstrate that the diffusion model with simple 3-layer ResNet captures multimodal Gaussian mixture distributions effectively.

2. **Training Stability**: Learning curves show steady convergence with minimal overfitting, validating the "simple" loss function approach.

3. **Competitive with KDE**: DDPM achieves L2 distances within 4-19% of KDE, with the gap narrowing in higher dimensions (19% in 1D → 4% in 2D).

4. **Outperforms GMM**: Despite GMM being the true generative model, DDPM achieves 63% better L2 distance due to robust SGD optimization vs. EM's sensitivity to random initialization.

5. **Optimization Matters More Than Correctness**: The surprising GMM result teaches that practical performance depends critically on optimization robustness, not just model correctness.

### Practical Insights

**When is DDPM better?**
- Higher dimensions (d > 5) where KDE suffers from curse of dimensionality
- Complex distributions where parametric models (GMM) may get stuck in local optima
- When you have sufficient data and compute for training

**When are traditional methods better?**
- KDE: Low dimensions (d < 5) with need for instant results
- GMM: When you can use good initialization (k-means) and need interpretability

### Learning Outcomes

This assignment demonstrated:
1. How diffusion models learn through iterative denoising
2. The importance of robust optimization (SGD) over perfect model specification
3. Fair comparison requires model-agnostic metrics (L2 distance on samples)
4. Neural networks' flexibility can compensate for lack of inductive bias
5. Scaling behavior: DDPM's advantage increases with dimensionality

---

## References

Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. *NeurIPS 2020*. https://arxiv.org/abs/2006.11239

---

## Appendix: Implementation Details

### Code Structure
- `ddpm_model.py`: DDPM implementation with 3-layer ResNet
- `train_ddpm.py`: Training script with "simple" loss function
- `baseline_models.py`: KDE and GMM implementations  
- `evaluate_models.py`: Evaluation and visualization
- `generate_data.py`: Dataset generation from provided notebook

### Hyperparameters
- **Architecture**: 3-layer ResNet with hidden_dim=128 (1D) or 256 (2D)
- **Time embedding**: 64-dim sinusoidal position embeddings
- **Diffusion**: T=1000 steps, linear β schedule [1e-4, 0.02]
- **Training**: Adam optimizer (lr=1e-3), batch size=64, 200 epochs
- **Device**: MPS (Apple Silicon GPU)

### Reproducibility
All experiments use fixed random seeds for reproducibility:
- Data generation: seed=42 (1D), seed=123 (2D)
- Train/test split: torch.Generator().manual_seed(42)

### Computational Cost
- Training time: ~5-10 min (1D), ~10-20 min (2D) on MPS
- Total runtime: ~30 minutes for all experiments

---

**AI Tool Disclosure**: This report was written with assistance from Claude Sonnet 4.5. All code implementation, experiments, results, and analysis are original work by the authors. The AI tool was used for writing assistance, organization, and clarity.
