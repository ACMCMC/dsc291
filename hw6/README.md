# DSC 291 Homework 6: Membership Inference Attack

This homework implements and evaluates membership inference attacks on neural networks, demonstrating privacy risks in machine learning models.

## Overview

We will implement a membership inference attack following the methodology from [Shokri et al. 2017](https://arxiv.org/abs/1610.05820) to determine whether a specific data point was part of a model's training set.

**Due Date:** Saturday, November 15, 2025

## Dataset

**Fashion MNIST**: A dataset of Zalando's article images
- Source: [https://github.com/zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)
- 60,000 training images (28x28 grayscale)
- 10,000 test images
- 10 classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

## Model Architecture

**ResNet (from HW1)**: We will use the residual MLP architecture from HW1, adapted for Fashion MNIST
- Input: 784-dimensional flattened images
- Residual blocks with skip connections
- ReLU activations
- He initialization
- Trained using JAX

## Attack Methodology

### Basic Requirements (Steps 1-8)

#### 1. Data Splitting
- Split training dataset into two equal parts: **Part A** and **Part B**
- Keep test dataset as **Part C** (unchanged)

#### 2. Target Model Training
- Train ResNet on **Part A** (30,000 samples)
- This is the model we will attack
- Generate and include learning curves to demonstrate model convergence

#### 3. Shadow Model Setup
- Split **Part B** into two equal parts: **B1** and **B2**
- Train a "shadow" model on **B1** (15,000 samples)
- The shadow model should have the same architecture as the target model

#### 4. Attack Training Dataset Creation
- Apply shadow model to all data points in **Part B** (B1 ∪ B2)
- Extract logit predictions as feature embeddings
- Label creation:
  - Points from **B1** (training data of shadow model) → label = **1** (member)
  - Points from **B2** (not in shadow training) → label = **0** (non-member)

#### 5. Attack Model Training
- Train **XGBoost** classifier as the attack model
- Input: logit predictions from shadow model
- Output: binary classification (member vs. non-member)

#### 6. Attack Evaluation
- Generate logits from target model for:
  - **Part A**: training data (ground truth = member)
  - **Part C**: test data (ground truth = non-member)
- Apply attack model to classify membership
- Generate ROC curve with:
  - Log-scale x-axis
  - Starting from 1e-6 False Positive Rate
  - Calculate AUC score

#### 7. Naive Baseline
- Implement threshold-based attack using confidence scores
- Confidence = logit value corresponding to the correct label
- If confidence > threshold → predict "member"
- Generate ROC curve for comparison

#### 8. Analysis and Discussion
Include a detailed discussion addressing:
- **Why doesn't the naive baseline work well?**
  - Analyze the assumptions behind confidence-based attacks
  - Discuss model calibration issues
- **Would the naive baseline work if the model is trained to 0 loss?**
  - Theoretical analysis of overfitting scenario
  - Compare with empirical results
- **Attack success factors:**
  - Role of overfitting in attack success
  - Impact of model complexity
  - Data memorization patterns

### Advanced Learning Objectives (Step 9) - INCLUDED

#### 9. Differential Privacy Defense

**DP-SGD Implementation:**
- Train both target and shadow models using Differentially Private SGD
- Use **Opacus** library for PyTorch or implement DP-SGD in JAX
- Privacy parameters:
  - ε (epsilon) = **8**
  - δ (delta) = **1e-6**

**Attack on DP Models:**
- Repeat steps 1-7 with DP-trained models
- Generate additional ROC curves comparing:
  - Standard training attack
  - DP-SGD training attack
- Analysis:
  - Evaluate if differential privacy successfully mitigates the attack
  - Discuss privacy-utility tradeoff
  - Compare AUC scores between standard and DP models

## Project Structure

```
hw6/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── interaction_record.md               # AI interaction log
├── report.md                           # Final report with findings
├── setup_env.sh                        # Environment setup script
├── data/
│   └── fashion_mnist/                  # Dataset (downloaded)
├── scripts/
│   ├── download_data.py                # Download Fashion MNIST
│   ├── prepare_data_splits.py          # Create Parts A, B1, B2, C
│   ├── train_target_model.py           # Train target ResNet on Part A
│   ├── train_shadow_model.py           # Train shadow ResNet on B1
│   ├── create_attack_dataset.py        # Generate attack training data
│   ├── train_attack_model.py           # Train XGBoost attack model
│   ├── evaluate_attack.py              # Evaluate attack on target
│   ├── naive_baseline.py               # Implement baseline attack
│   └── train_dp_models.py              # DP-SGD training (advanced)
├── models/
│   ├── resnet_fashion_mnist.py         # ResNet implementation (adapted from HW1)
│   └── attack_model.py                 # XGBoost attack model wrapper
├── results/
│   ├── target_learning_curves.pdf      # Target model training curves
│   ├── shadow_learning_curves.pdf      # Shadow model training curves
│   ├── roc_curve_standard.pdf          # ROC for standard attack
│   ├── roc_curve_baseline.pdf          # ROC for naive baseline
│   ├── roc_curve_dp.pdf                # ROC for DP-SGD attack
│   ├── roc_comparison.pdf              # All ROC curves combined
│   └── metrics.json                    # AUC and other metrics
└── checkpoints/
    ├── target_model/                   # Saved target model
    ├── shadow_model/                   # Saved shadow model
    ├── target_model_dp/                # DP-trained target model
    └── shadow_model_dp/                # DP-trained shadow model
```

## Dependencies

Key packages (detailed in `requirements.txt`):
- `jax` / `jaxlib` - Neural network implementation
- `numpy` - Numerical operations
- `xgboost` - Attack model
- `matplotlib` / `seaborn` - Visualization
- `scikit-learn` - Metrics and evaluation
- `opacus` - Differential privacy (for advanced objective)
- `torch` - Required for Opacus (alternative to JAX for DP)

## Setup Instructions

```bash
# Create and activate virtual environment
python -m venv env
source env/bin/activate  # On macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Or use the setup script
bash setup_env.sh
```

## Running the Experiments

### Step-by-step execution:

```bash
# 1. Download and prepare data
python scripts/download_data.py
python scripts/prepare_data_splits.py

# 2. Train target model (on Part A)
python scripts/train_target_model.py

# 3. Train shadow model (on B1)
python scripts/train_shadow_model.py

# 4. Create attack training dataset
python scripts/create_attack_dataset.py

# 5. Train attack model (XGBoost)
python scripts/train_attack_model.py

# 6. Evaluate attack on target model
python scripts/evaluate_attack.py

# 7. Run naive baseline
python scripts/naive_baseline.py

# 8. (Advanced) Train DP models and evaluate
python scripts/train_dp_models.py --epsilon 8 --delta 1e-6
python scripts/evaluate_attack.py --use-dp

# 9. Generate all plots and summary
python scripts/generate_report.py
```

### Or run all at once:

```bash
# Run complete pipeline
bash run_all.sh
```

## Expected Outputs

1. **Learning Curves**: Demonstrating successful training on Fashion MNIST
   - Training/validation loss over epochs
   - Training/validation accuracy over epochs

2. **ROC Curves**: 
   - Standard attack (shadow model approach)
   - Naive baseline (confidence threshold)
   - DP-SGD attack (advanced)
   - Combined comparison plot

3. **Metrics Table**:
   | Attack Method | AUC Score | TPR@FPR=0.01 | TPR@FPR=0.001 |
   |---------------|-----------|--------------|---------------|
   | Shadow Model  | TBD       | TBD          | TBD           |
   | Naive Baseline| TBD       | TBD          | TBD           |
   | DP-SGD Attack | TBD       | TBD          | TBD           |

4. **Report (report.md)**: 
   - Methodology description
   - Results and visualizations
   - Analysis and discussion
   - Privacy implications
   - DP defense effectiveness

## Key Research Questions

1. **Attack Effectiveness**: How accurately can we infer membership using shadow models?
2. **Baseline Comparison**: Why does the confidence-based baseline fail?
3. **Overfitting Role**: How does model overfitting enable membership inference?
4. **Privacy Defense**: Can differential privacy effectively mitigate the attack?
5. **Privacy-Utility Tradeoff**: What is the cost of DP in terms of model accuracy?

## Submission Requirements

### Gradescope Submissions:

1. **Report PDF**: 
   - `report.pdf` - Comprehensive report with all findings, figures, and discussion
   - Must include all ROC curves, learning curves, and analysis

2. **Code Package (ZIP)**:
   ```
   hw6.zip containing:
   ├── all Python scripts
   ├── interaction_record.md
   ├── requirements.txt
   ├── README.md
   └── results/
   ```

## References

1. **Primary Paper**: Shokri, R., Stronati, M., Song, C., & Shmatikov, V. (2017). 
   *Membership Inference Attacks Against Machine Learning Models*. 
   IEEE Symposium on Security and Privacy. [arXiv:1610.05820](https://arxiv.org/abs/1610.05820)

2. **Differential Privacy**: Abadi, M., et al. (2016). 
   *Deep Learning with Differential Privacy*. 
   ACM CCS. [arXiv:1607.00133](https://arxiv.org/abs/1607.00133)

3. **Fashion MNIST**: Xiao, H., Rasul, K., & Vollgraf, R. (2017).
   *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*.
   [GitHub](https://github.com/zalandoresearch/fashion-mnist)

## Notes

- **Use GenAI tools freely** - Document all prompts and interactions in `interaction_record.md`
- **Vibe coding encouraged** - Include the sequence of prompts used
- **Reproducibility** - Set random seeds for all experiments
- **Visualization quality** - Use professional plots with proper labels, legends, and captions
- **Discussion depth** - Provide thorough analysis beyond just reporting numbers

## Tips for Success

1. **Start Early**: DP-SGD training can be time-consuming
2. **Debug with Small Datasets**: Test pipeline with reduced data first
3. **Monitor Training**: Use learning curves to ensure models are learning
4. **Hyperparameter Tuning**: May need to adjust XGBoost parameters for best attack
5. **Log Everything**: Keep detailed records of experiments and parameters
6. **Visualization**: Spend time making clear, publication-quality plots
7. **Analysis**: The discussion section is crucial - think deeply about the results

## Contact

For questions or issues, refer to course Piazza or office hours.

---
**Course**: DSC 291 - AI Safety  
**Term**: Fall 2025  
**Institution**: UC San Diego
