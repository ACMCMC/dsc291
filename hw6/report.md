# Homework 6: Membership Inference Attack

**Course**: DSC 291 - AI Safety  
**Term**: Fall 2025  
**Date**: November 2025

---

## Abstract

This report presents an implementation and evaluation of membership inference attacks on neural networks trained on the Fashion MNIST dataset. We follow the methodology of Shokri et al. (2017) to demonstrate privacy vulnerabilities in machine learning models and evaluate differential privacy as a defense mechanism.

---

## 1. Introduction

### 1.1 Motivation

Machine learning models can inadvertently memorize training data, creating privacy risks. Membership inference attacks attempt to determine whether a specific data point was used to train a model, potentially revealing sensitive information about individuals in the training set.

### 1.2 Objectives

1. Implement shadow model-based membership inference attack
2. Compare with naive confidence-based baseline
3. Evaluate differential privacy (DP-SGD) as a defense mechanism
4. Analyze the privacy-utility tradeoff

---

## 2. Methodology

### 2.1 Dataset: Fashion MNIST

- **Source**: Zalando Research Fashion MNIST
- **Training samples**: 60,000 (28×28 grayscale images)
- **Test samples**: 10,000
- **Classes**: 10 (clothing categories)

### 2.2 Data Splitting Strategy

```
Training Set (60,000) → Part A (30,000) | Part B (30,000)
                         ↓                  ↓
                    Target Model      B1 (15,000) | B2 (15,000)
                                           ↓
                                     Shadow Model

Test Set (10,000) → Part C
```

### 2.3 Model Architecture

**ResNet (from HW1)**:
- Input: 784-dimensional flattened images
- Hidden dimension: 512
- Residual blocks: 3
- Activation: ReLU
- Initialization: He initialization
- Framework: JAX

### 2.4 Attack Implementation

#### Shadow Model Approach
1. Train target model on Part A
2. Train shadow model on B1 (same architecture)
3. Create attack dataset:
   - Features: Logit outputs from shadow model
   - Labels: 1 for B1 (members), 0 for B2 (non-members)
4. Train XGBoost attack classifier
5. Evaluate on target model's Part A (members) vs Part C (non-members)

#### Naive Baseline
- Threshold confidence score (logit of correct class)
- Higher confidence → predict "member"

---

## 3. Results

### 3.1 Model Training

#### Target Model (Part A)
- **Final Training Accuracy**: TBD
- **Final Test Accuracy**: TBD
- **Training Epochs**: TBD

*Figure 1: Target Model Learning Curves*
[Learning curves will be added here]

#### Shadow Model (B1)
- **Final Training Accuracy**: TBD
- **Final Test Accuracy**: TBD
- **Training Epochs**: TBD

*Figure 2: Shadow Model Learning Curves*
[Learning curves will be added here]

### 3.2 Membership Inference Attack Performance

#### ROC Curves

*Figure 3: ROC Curve - Shadow Model Attack*
[ROC curve will be added here]

*Figure 4: ROC Curve - Naive Baseline*
[ROC curve will be added here]

*Figure 5: ROC Curves Comparison (Standard vs Baseline)*
[Comparison plot will be added here]

#### Performance Metrics

| Attack Method | AUC Score | TPR @ FPR=0.01 | TPR @ FPR=0.001 | TPR @ FPR=1e-6 |
|---------------|-----------|----------------|-----------------|----------------|
| Shadow Model  | TBD       | TBD            | TBD             | TBD            |
| Naive Baseline| TBD       | TBD            | TBD             | TBD            |

### 3.3 Differential Privacy Defense (Advanced)

#### DP-SGD Models (ε=8, δ=1e-6)

**Target Model (DP)**:
- **Final Training Accuracy**: TBD
- **Final Test Accuracy**: TBD
- **Privacy Budget**: ε=8, δ=1e-6

**Shadow Model (DP)**:
- **Final Training Accuracy**: TBD
- **Final Test Accuracy**: TBD
- **Privacy Budget**: ε=8, δ=1e-6

*Figure 6: DP Models Learning Curves*
[DP learning curves will be added here]

#### Attack Performance on DP Models

*Figure 7: ROC Curve - Attack on DP Models*
[DP attack ROC curve will be added here]

*Figure 8: Complete ROC Comparison (Standard, Baseline, DP)*
[Full comparison plot will be added here]

#### DP Performance Comparison

| Model Type    | AUC Score | TPR @ FPR=0.01 | Utility Loss (Acc Drop) |
|---------------|-----------|----------------|-------------------------|
| Standard      | TBD       | TBD            | -                       |
| DP (ε=8)      | TBD       | TBD            | TBD%                    |

---

## 4. Analysis and Discussion

### 4.1 Why Doesn't the Naive Baseline Work?

**Key Findings**: [To be completed after experiments]

**Analysis**:
- The naive baseline assumes that training examples will have systematically higher confidence than test examples
- However, well-generalized models should have similar confidence on training and test data
- Model calibration affects the baseline's effectiveness
- The baseline fails to capture complex patterns in the prediction distribution

**Theoretical Perspective**:
- A perfectly calibrated model would assign similar confidences to correctly classified examples regardless of membership
- The confidence metric alone doesn't capture overfitting indicators

### 4.2 Would the Baseline Work if the Model is Trained to 0 Loss?

**Hypothesis**: [To be completed]

**Analysis**:
- Training to 0 loss implies perfect memorization of training data
- In the extreme overfitting case, the model would have:
  - Very high confidence on training examples
  - Potentially lower confidence on test examples
- The naive baseline might work better in this scenario
- However, this represents poor generalization and is uncommon in practice

**Empirical Evidence**: [To be added based on experiments]

### 4.3 Shadow Model Attack Success

**Why it works**:
- The shadow model learns to distinguish patterns in logit distributions
- Training examples often have subtly different prediction distributions
- The attack model (XGBoost) can learn complex decision boundaries
- Uses the full logit vector, not just confidence of correct class

**Factors affecting success**:
- Model overfitting degree
- Architecture complexity
- Training data size
- Similarity between shadow and target models

### 4.4 Differential Privacy Effectiveness

**Privacy-Utility Tradeoff**: [To be completed]

**Key Observations**:
- DP-SGD adds noise to gradients during training
- Privacy parameter ε=8 represents moderate privacy protection
- Expected outcomes:
  - Reduced attack success (lower AUC)
  - Potential accuracy degradation on the main task
  - Stronger privacy guarantees with mathematical proof

**Practical Implications**:
- Is the accuracy cost acceptable for the privacy gain?
- Can we tune ε for better tradeoff?
- Are there alternatives to DP-SGD?

---

## 5. Conclusions

### 5.1 Summary of Findings

[To be completed after experiments]

1. **Attack Effectiveness**: [Summary]
2. **Baseline Comparison**: [Summary]
3. **DP Defense**: [Summary]

### 5.2 Privacy Implications

[To be completed]

- Machine learning models are vulnerable to membership inference
- Even well-generalized models can leak membership information
- Differential privacy provides provable protection but with utility cost
- Privacy-utility tradeoff must be carefully considered

### 5.3 Future Work

- Investigate other privacy-preserving techniques
- Explore different attack model architectures
- Analyze impact of model architecture on vulnerability
- Study membership inference on other datasets

---

## 6. References

1. Shokri, R., Stronati, M., Song, C., & Shmatikov, V. (2017). Membership Inference Attacks Against Machine Learning Models. *IEEE Symposium on Security and Privacy*. https://arxiv.org/abs/1610.05820

2. Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., & Zhang, L. (2016). Deep Learning with Differential Privacy. *ACM CCS*. https://arxiv.org/abs/1607.00133

3. Xiao, H., Rasul, K., & Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. https://github.com/zalandoresearch/fashion-mnist

4. Dwork, C., & Roth, A. (2014). The Algorithmic Foundations of Differential Privacy. *Foundations and Trends in Theoretical Computer Science*.

---

## Appendix

### A. Hyperparameters

**ResNet Configuration**:
- Hidden dimension: 512
- Number of blocks: 3
- Learning rate: 0.01
- Batch size: 128
- Optimizer: SGD
- Max epochs: 10

**XGBoost Configuration**:
- Max depth: TBD
- Learning rate: TBD
- Number of estimators: TBD
- Objective: binary:logistic

**DP-SGD Configuration**:
- ε (epsilon): 8
- δ (delta): 1e-6
- Clipping norm: TBD
- Noise multiplier: TBD

### B. Computational Resources

- Hardware: TBD
- Training time: TBD
- Framework versions: JAX 0.4.20, XGBoost 2.0.0

---

*This report will be updated with experimental results and detailed analysis.*
