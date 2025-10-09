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

## Upcoming Assignments

The following homework assignments are planned (subject to updates):

3. **Simple Diffusion Model** - Implement a basic diffusion model for image generation
4. **Adversarial Attacks** - Explore adversarial attack techniques on neural networks
5. **Data Poisoning** - Investigate data poisoning strategies and defenses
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
- **HW2:** Claude Sonnet 4.5 for complete implementation and experimentation

All AI interactions are documented in respective `interaction_record.md` files per assignment requirements.

---

## License and Academic Integrity

This repository contains coursework for DSC 291 at UC San Diego. Code and reports are provided for educational purposes and portfolio demonstration. Please adhere to your institution's academic integrity policies if referencing this work.

---

**Last Updated:** October 9, 2025
