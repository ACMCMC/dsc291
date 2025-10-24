# HW4 Quick Reference

## Project Overview
Implementation of adversarial attacks (FGSM, PGD) and randomized smoothing defense for MNIST digit classifier.

## Core Requirements ✅
1. ✅ FGSM attack from scratch
2. ✅ PGD attack from scratch  
3. ✅ Adversarial visualizations with increasing ε
4. ✅ Randomized smoothing defense
5. ✅ Robustness metric definition

## Advanced Objectives
6. ✅ Adversarial training (IMPLEMENTED)
7. ❌ Jailbreaking TritonGPT (Not implemented)

## Files

### Main Scripts
| File | Purpose | Lines | Usage |
|------|---------|-------|-------|
| `load_model.py` | Data & model loading | 350 | `python load_model.py` |
| `fgsm_attack.py` | FGSM implementation | 180 | `python fgsm_attack.py` |
| `pgd_attack.py` | PGD implementation | 230 | `python pgd_attack.py` |
| `visualize_attacks.py` | Generate visualizations | 295 | `python visualize_attacks.py` |
| `randomized_smoothing.py` | Smoothing defense | 265 | `python randomized_smoothing.py` |
| `adversarial_training.py` | Adversarial training ✅ | 380 | `python adversarial_training.py` |
| `evaluate_all.py` | Comprehensive evaluation | 330 | `python evaluate_all.py` |
| `run_all.sh` | Master script | - | `./run_all.sh` |

### Documentation
| File | Purpose |
|------|---------|
| `README.md` | Project overview |
| `SETUP.md` | Detailed setup guide |
| `interaction_record.md` | Development log |
| `report/report.md` | Report template |

## Key Algorithms

### FGSM
```python
x_adv = x + ε · sign(∇_x L(θ, x, y))
x_adv = clip(x_adv, 0, 1)
```

### PGD
```python
x_0 = x + uniform(-ε, ε)
for t in range(num_iter):
    x_t = x_{t-1} + α · sign(∇_x L(θ, x_{t-1}, y))
    x_t = project_to_linf_ball(x_t, x, ε)
```

### Randomized Smoothing
```python
g(x) = argmax_c P(f(x + ξ) = c), ξ ~ N(0, σ²I)
# Estimated via Monte Carlo with n_samples
```

## Quick Commands

### Setup
```bash
conda env create -f environment.yml
conda activate hw4_adversarial
```

### Run Everything
```bash
chmod +x run_all.sh
./run_all.sh
```

### Individual Tests
```bash
python fgsm_attack.py           # Test FGSM
python pgd_attack.py            # Test PGD
python randomized_smoothing.py  # Test smoothing
python adversarial_training.py  # Train robust model (~20-30 min)
python evaluate_all.py          # Full evaluation
```

## Expected Results Location
```
results/
├── adversarial_examples/
│   ├── fgsm_example_*.png                  (5 examples)
│   ├── pgd_example_*.png                   (5 examples)
│   └── perturbation_comparison.png
├── smoothing_plots/
│   └── smoothing_analysis.png
├── attack_comparison.png
├── adversarial_training_curves.png         ✅ NEW
├── adversarial_training_comparison.png     ✅ NEW
├── adversarial_training_comparison.json    ✅ NEW
├── evaluation_summary.json
└── smoothing_results.json

models/
├── resnet_mnist_best.pkl                   (Baseline from HW1)
├── adversarial_trained_best.pkl            ✅ NEW
├── adversarial_trained_final.pkl           ✅ NEW
└── adversarial_training_history.json       ✅ NEW
```

## Key Metrics

### Robust Accuracy
```
RA(ε) = (1/N) Σ I[f(x_adv) = y]
```
- Range: [0, 1]
- Higher is better
- Baseline: clean accuracy at ε=0

### Tested Values
- **Epsilon (ε)**: [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
- **Sigma (σ)**: [0.0, 0.12, 0.25, 0.50, 1.0]
- **PGD iterations**: 40
- **PGD step size (α)**: 0.01
- **Smoothing samples**: 100

## Implementation Details

### No Off-the-Shelf Modules
✅ Used JAX autograd (`jax.grad`)  
❌ No `torch.nn`  
❌ No `flax`  
❌ No attack libraries (foolbox, etc.)  
❌ No off-the-shelf optimizers  

### From Scratch
- Gradient computation via autograd
- Manual projection to L∞ ball
- Custom loss functions
- Monte Carlo estimation for smoothing

## Typical Runtimes (approximate)
- FGSM on 1000 images: ~10 seconds
- PGD on 1000 images: ~5 minutes
- Smoothing on 500 images: ~20-30 minutes
- Adversarial training (10 epochs): ~20-30 minutes ✅
- Full evaluation: ~30-60 minutes
- **Total (with adversarial training): ~50-90 minutes**

## Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| Model not found | Copy from HW1: `cp ../hw1/model.pkl models/resnet_mnist_best.pkl` |
| Import errors | `pip install -r requirements.txt` |
| Out of memory | Reduce `n_eval` in evaluate_all.py |
| Slow smoothing | Reduce `n_samples` from 100 to 50 |
| JAX device error | Add `os.environ['JAX_PLATFORMS'] = 'cpu'` |

## Checklist for Completion

- [ ] Install dependencies
- [ ] Copy trained model from HW1
- [ ] Run `python load_model.py` - verify >95% accuracy
- [ ] Run `./run_all.sh` - generate all results
- [ ] **Optional**: Run adversarial training when prompted
- [ ] Review visualizations in `results/`
- [ ] Check `evaluation_summary.json`
- [ ] Review adversarial training comparison (if run)
- [ ] Fill in `report/report.md` with results
- [ ] Convert report to PDF
- [ ] Package code + interaction_record for submission

## Report Sections to Fill

1. Executive Summary - add key findings
2. Section 3.1 - clean test accuracy
3. Section 3.2.1 - FGSM results table
4. Section 3.2.2 - PGD results table
5. Section 3.3 - insert visualization images
6. Section 3.4 - smoothing results table
7. Section 4 - discussion and analysis
8. Appendix A - runtime measurements

## References

1. **FGSM**: Goodfellow et al. (2015) - [arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
2. **PGD**: Madry et al. (2018) - [arXiv:1706.06083](https://arxiv.org/abs/1706.06083)
3. **Smoothing**: Cohen et al. (2019) - [arXiv:1902.02918](https://arxiv.org/abs/1902.02918)

---

**Total Implementation**: ~2,030 lines of code  
**Status**: ✅ Complete (Core 1-5 + Advanced 6)  
**Model**: Claude Sonnet 4.5
