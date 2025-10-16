# DSC 291 Homework 3: Diffusion Model for Density Estimation

## Overview
Train a small diffusion model to generate data following training data distribution using Gaussian mixture datasets.

## Datasets
- **1D**: Mixture of Gaussians in 1D (2000 data points)
- **2D**: Mixture of Gaussians in 2D (2000 data points)

## Requirements

### Core Tasks
1. **Diffusion Model Implementation**
   - Implement DDPM (https://arxiv.org/abs/2006.11239)
   - Use simple 3-layer ResNet (dense layers, ReLU)
   - Standard position embedding for time step dependence
   - Train using "simple" loss function from DDPM paper

2. **Training & Evaluation**
   - Plot learning curves (training loss and test loss)
   - Visualize learned distributions vs. input data
   - Complete for both 1D and 2D datasets

3. **Baseline Comparison**
   - Fit same data using Kernel Density Estimation (KDE)
   - Compare sample quality (visual + numerical metrics)

### Advanced (Optional)
- Fit using Gaussian Mixture Models with EM algorithm
- Numerical comparison using perplexity or L2 distance
- Compare DDPM vs. GMM performance

## Submission
- **Report**: Single PDF to Gradescope (figures + discussion)
- **Code**: Zip file with prompts/interactions and final code package

## Notes
- GenAI tools encouraged - include prompt sequences if using vibe coding
- Consider splitting group: one subgroup for 1D, one for 2D
