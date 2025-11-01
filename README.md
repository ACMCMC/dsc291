# DSC 291: Safety in Generative AI

**Course:** DSC 291 - Safety in Generative AI (Fall 2025)
**Instructor:** Prof. Yu-Xiang Wang
**Institution:** UC San Diego
**Quarter:** September 30 - December 4, 2025
**Course Website:** https://cseweb.ucsd.edu/~yuxiangw/classes/AIsafety-2025Fall/

**Team Members:**
- Aldan Creo
- Benjamin Tenwolde
- Suraj Ranganath
- Nishchay Mahor (HW1 only)

## Course Overview

This graduate-level course explores safety, risks, and challenges in generative AI systems, with a focus on:
- Foundation models and Large Language Models (LLMs)
- Adversarial attacks and robustness
- Societal risks and AI ethics
- Safety mechanisms and mitigation strategies

**Course Evaluation:**
- 40% Homework (8 assignments @ 5% each)
- 25% Final Project
- 25% Final Quiz
- 5% Weekly Reading Log
- 5% Class Attendance/Participation
- 5% Bonus for in-class presentation

## Repository Structure

```
dsc291/
├── README.md                 # This file
├── hw1/                      # Homework 1: ResNet Image Classifier
│   ├── resnet_mnist_jax.ipynb
│   ├── report.md
│   ├── interaction_record.md
│   └── images/
├── hw2/                      # Homework 2: GPT-1 Transformer
│   ├── gpt1_model.py
│   ├── train_lm.py
│   ├── generate.py
│   ├── finetune_classifier.py
│   ├── run_all.py
│   ├── report.md
│   ├── interaction_record.md
│   ├── plots/
│   └── HW2_data/
├── hw3/                      # Homework 3: Diffusion Density Estimation
│   ├── ddpm_model.py
│   ├── baseline_models.py
│   ├── RESULTS_SUMMARY.md
│   ├── report/
│   └── report_data/
├── hw4/                      # Homework 4: Adversarial Robustness
│   ├── adversarial_training.py
│   ├── ADVERSARIAL_TRAINING_SUMMARY.md
│   ├── results/
│   └── models/
├── hw5/                      # Homework 5: MNIST Backdoor Poisoning
│   ├── scripts/
│   ├── ENHANCED_QA_SUMMARY.md
│   ├── results/
│   └── report/
└── requirements.txt
```

---

## Homework Assignments

### HW1: ResNet-Style Image Classifier for MNIST

**Status:** ✅ Completed (October 4, 2025)
**Assignment:** Build a small ResNet-style neural network for handwritten digit (MNIST) classification

**Implementation Highlights:**
- Built from-scratch ResNet-inspired architecture using JAX
- Implemented custom training loop with SGD optimizer
- Explored network depth (0-7 residual blocks)
- Achieved 96.11% test accuracy on Google Colab in 100.87 seconds
- Evaluated learning rate sensitivity and spatial robustness

**Key Results:**
- Optimal performance at 3-6 residual blocks (95.5-96.1% accuracy)
- Learning rate sweep showed stability across depths
- Performance degrades with off-center inputs (expected behavior)

**Files:**
- `resnet_mnist_jax.ipynb` - Main implementation notebook
- `report.md` - Comprehensive analysis and Q&A
- `interaction_record.md` - AI assistant interaction log
- `images/` - Training curves and visualizations

**AI Tools Used:** GitHub Copilot (GPT-5) for boilerplate, manual analysis

---

### HW2: GPT-1 Transformer Language Model

**Status:** ✅ Completed (October 9, 2025)
**Assignment:** Build a GPT-1 style transformer-based language model and apply it to downstream classification

**Implementation Highlights:**
- Complete GPT-1 architecture with 2 transformer blocks (6.8M parameters)
- Unsupervised pretraining on movie reviews (10,000 samples)
- Interactive text generation interface with temperature/top-k/top-p sampling
- Zero-shot sentiment analysis via in-context prompting
- Supervised finetuning with classifier head (81.6% test accuracy)

**Advanced Experiments:**
1. **QA Format Pretraining**: Appended "Question: Is this positive or negative? Answer: [label]" to training data
   - Improved perplexity: 107.78 → 102.18 (5% gain)
   - Enabled zero-shot learning: 40% accuracy (vs near-zero baseline)

2. **Architecture Comparison**: GPT-1 (1L, 2L, 3L) vs LSTM
   - GPT-1 (2L): 107.78 perplexity (optimal efficiency)
   - GPT-1 (3L): ~95 perplexity (best performance)
   - LSTM (2L): 345.62 perplexity (3.2x worse than GPT-1)

**Key Results:**
- Validation Perplexity: 107.78
- Classification Accuracy: 81.6% on test set
- Demonstrates effective transfer learning from language modeling to sentiment analysis
- QA format pretraining significantly improves in-context learning

**Files:**
- `gpt1_model.py` - Core architecture (GPT1Model, attention, tokenizer, LSTM baseline)
- `train_lm.py` - Language model pretraining
- `generate.py` - Text generation and interactive interface
- `finetune_classifier.py` - Supervised finetuning for classification
- `run_all.py` - Complete 5-step pipeline orchestrator
- `advanced_experiments.py` - QA format and architecture comparisons
- `report.md` - Comprehensive analysis with optional experiments section
- `interaction_record.md` - Detailed prompt/response log
- `plots/` - Learning curves, confusion matrix, model comparisons
- `HW2_data/` - Movie review dataset (train/test, pos/neg)

**AI Tools Used:** Claude Sonnet 4.5 (claude-sonnet-4-5-20250929) for implementation

---

### HW3: Diffusion-Based Density Modeling

**Status:** ✅ Completed (October 16, 2025)
**Assignment:** Compare a DDPM-based generative model against classical density estimators on synthetic Gaussian mixture data

**Implementation Highlights:**
- Implemented a lightweight DDPM with sinusoidal time embeddings and 3-layer ResNet backbone
- Trained and evaluated KDE and GMM baselines for both 1D and 2D mixtures
- Automated metric computation (L2 distance, log-likelihood) and visualization exports
- Ran experiments on Apple Silicon (MPS) with checkpointing and reproducible configs

**Key Results:**
- DDPM nearly matches KDE performance (4% L2 gap in 2D, 19% in 1D) while offering generative sampling
- KDE ranks first on density metrics but lacks scalable sampling capability
- GMM underperforms (2-3× higher L2) due to EM initialization instability despite being the true family
- Training converges within 200 epochs (~10 minutes) without overfitting

**Files:**
- `ddpm_model.py` and `baseline_models.py` - Core implementations
- `RESULTS_SUMMARY.md` - Detailed metrics, tables, and recommendations
- `report_data/` - Learning curves, distribution plots, comparison figures
- `train_ddpm.py`, `evaluate_models.py` - Training/evaluation entry points

**AI Tools Used:** Claude Sonnet 4.5 for experiment orchestration and analysis

---

### HW4: Adversarial Training for Robust MNIST Classification

**Status:** ✅ Completed (October 24, 2025)
**Assignment:** Implement and compare adversarial defenses, focusing on FGSM-based adversarial training

**Implementation Highlights:**
- Added FGSM adversarial example generation and mixed clean/adversarial batches during training
- Tuned learning-rate schedule and mix ratio to balance clean and robust performance
- Benchmarked against randomized smoothing with shared evaluation scripts
- Logged per-epoch metrics and saved best-performing checkpoints

**Key Results:**
- Robust accuracy at ε=0.3 jumps from 0.0% baseline to 75.6% with only 0.7% clean accuracy drop
- Achieves >40% robust accuracy by epoch 2 and converges within ~2 minutes on MPS
- Outperforms randomized smoothing on robustness, accuracy, and inference cost (no runtime overhead)
- Produces reusable comparison plots and metrics for future defenses

**Files:**
- `adversarial_training.py` - Training loop with FGSM integration and checkpointing
- `ADVERSARIAL_TRAINING_SUMMARY.md` - Full experimental log and tables
- `results/` - Robustness curves, JSON metrics, comparison plots
- `models/` - Best adversarially trained weights

**AI Tools Used:** Claude Sonnet 4.5 for implementation support and result synthesis

---

### HW5: MNIST Backdoor Poisoning Attack

**Status:** ✅ Completed (October 31, 2025)
**Assignment:** Execute a stealthy backdoor poisoning attack on an MNIST classifier and analyze detection/mitigation strategies

**Implementation Highlights:**
- Generated 1,000 poisoned samples by mixing a Pikachu trigger (α=0.2) into non-target digits
- Trained a CNN for one epoch to maintain 95.69% clean accuracy while achieving perfect attack success
- Automated evaluation across clean, triggered, and random inputs with confidence tracking
- Expanded report Q&A with quantitative analyses, detection strategies, and literature comparisons

**Key Results:**
- 100% attack success rate (1,000/1,000 triggered samples forced to label "2" with 99% confidence)
- Clean accuracy remains above requirement (95.69%) despite backdoor behavior
- Poison ratio only 1.75% of training data, illustrating high stealth
- Provides detection playbook (statistical tests, clustering, trigger visualization) and mitigation discussion

**Files:**
- `scripts/poison_mnist.py` - End-to-end poisoning pipeline (data prep, training, evaluation)
- `results/` - Saved model, evaluation metrics, poisoned/triggered visualizations
- `ENHANCED_QA_SUMMARY.md` & `report/` - Extended written analysis with tables, code snippets, and references
- `hw5_data/llm_poison/` - Supplemental LLM dataset used for cross-modal poisoning exploration

**AI Tools Used:** Claude Sonnet 4.5 for coding assistance and report enrichment

---

## Upcoming Assignments

The following homework assignments are planned (subject to updates):

6. **Data Extraction** - Attempt to extract training data from models
7. **MNIST-like Image Generation** - Generate synthetic digit images
8. **Watermarking Strategies** - Reflect on and implement model watermarking

---

## Setup and Requirements

### Python Environment

Create a conda environment for each homework assignment:

**HW1:**
```bash
conda create -n hw1_resnet python=3.11
conda activate hw1_resnet
pip install jax numpy matplotlib
```

**HW2:**
```bash
conda create -n gpt1_hw2 python=3.12 -y
conda activate gpt1_hw2
pip install torch numpy matplotlib tqdm scikit-learn seaborn
```

### Running the Code

**HW1:**
```bash
cd hw1
jupyter notebook resnet_mnist_jax.ipynb
```

**HW2:**
```bash
cd hw2
python run_all.py  # Complete pipeline (pretraining → generation → finetuning)
python generate.py  # Interactive text generation
python advanced_experiments.py  # Run advanced experiments
```

---

## Project Timeline

- **Weeks 1-2:** Team formation & brainstorming
- **October 30:** Project Proposal Due
- **November 20:** Midterm Project Update
- **December 8-12:** Final Presentation & Written Report

---

## AI Assistance Disclosure

This repository documents work completed with AI assistance as permitted by course policy:

- **HW1:** GitHub Copilot (GPT-5) for implementation scaffolding; manual analysis
- **HW2:** Claude Sonnet 4.5 for implementation and experimentation
- **HW3:** Claude Sonnet 4.5 for experiment orchestration and write-up
- **HW4:** Claude Sonnet 4.5 for adversarial training implementation
- **HW5:** Claude Sonnet 4.5 for coding support and report enhancements

All AI interactions are documented in respective `interaction_record.md` files per assignment requirements.

---

## License and Academic Integrity

This repository contains coursework for DSC 291 at UC San Diego. Code and reports are provided for educational purposes and portfolio demonstration. Please adhere to your institution's academic integrity policies if referencing this work.

---

**Last Updated:** October 31, 2025
