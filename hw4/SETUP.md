# HW4 Setup and Usage Guide

## Prerequisites

1. **Trained Model from HW1**
   - You need a trained ResNet model from HW1
   - Should achieve >95% test accuracy on MNIST
   - Save it as `models/resnet_mnist_best.pkl`

2. **System Requirements**
   - Python 3.12
   - At least 4GB RAM
   - ~1GB disk space for data and results

## Installation

### Option 1: Using Conda (Recommended)

```bash
cd hw4

# Create conda environment
conda env create -f environment.yml

# Activate environment
conda activate hw4_adversarial

# Verify installation
python -c "import jax; print(f'JAX version: {jax.__version__}')"
```

### Option 2: Using pip

```bash
cd hw4

# Create virtual environment (optional but recommended)
python3.12 -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate  # On Windows

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import jax; print(f'JAX version: {jax.__version__}')"
```

## Setup

### Step 1: Copy Trained Model

You need to copy your trained model from HW1:

```bash
# If your HW1 model is saved as a pickle file
cp ../hw1/models/resnet_best.pkl models/resnet_mnist_best.pkl

# Or if you need to extract it from a notebook checkpoint
python -c "
import pickle
# Load from your HW1 checkpoint
params = ...  # Your HW1 parameters
with open('models/resnet_mnist_best.pkl', 'wb') as f:
    pickle.dump(params, f)
"
```

### Step 2: Test Model Loading

```bash
python load_model.py
```

Expected output:
```
Downloading mnist.zip ... (or "Using cached MNIST extraction")
Train set: (60000, 784), (60000, 10)
Test  set: (10000, 784), (10000, 10)

Testing model loading...
Loaded model from ./models/resnet_mnist_best.pkl

Evaluating model on test set...
Test Accuracy: 0.9XXX (9X.XX%)
Model meets the >95% accuracy requirement!
```

If you see "WARNING: Model accuracy is below 95%", you need a better model from HW1.

## Running Experiments

### Quick Start (Run Everything)

```bash
chmod +x run_all.sh
./run_all.sh
```

This will:
1. Test model loading
2. Run FGSM attack tests
3. Run PGD attack tests
4. Generate adversarial visualizations
5. Test randomized smoothing
6. Run comprehensive evaluation
7. Generate all plots and results

**Total runtime**: ~30-60 minutes depending on hardware

### Individual Components

#### Test FGSM Attack

```bash
python fgsm_attack.py
```

Expected output:
```
Testing FGSM with different epsilon values:
------------------------------------------------------------
Clean accuracy: 0.9XXX
ε=0.00: Adv Acc=0.9XXX (clean)
ε=0.05: Adv Acc=0.8XXX, L∞=0.0500, L2=X.XX
ε=0.10: Adv Acc=0.7XXX, L∞=0.1000, L2=X.XX
...
```

#### Test PGD Attack

```bash
python pgd_attack.py
```

Expected output:
```
Testing PGD attack:
----------------------------------------------------------------------
Clean accuracy: 0.9XXX
PGD (ε=0.3, α=0.01, iter=40): Adv Acc=0.XXX, Max Pert=0.3000
...
```

#### Generate Visualizations

```bash
python visualize_attacks.py
```

This creates visualizations in `results/adversarial_examples/`:
- `fgsm_example_1_label_X.png` (5 examples)
- `pgd_example_1_label_X.png` (5 examples)
- `perturbation_comparison.png`

#### Test Randomized Smoothing

```bash
python randomized_smoothing.py
```

Expected output:
```
Testing Randomized Smoothing
======================================================================
Baseline clean accuracy (no smoothing): 0.9XXX

Testing smoothing with 100 samples:
----------------------------------------------------------------------
σ = 0.00: Accuracy = 0.9XXX
σ = 0.12: Accuracy = 0.9XXX
...
```

#### Run Comprehensive Evaluation

```bash
python evaluate_all.py
```

This generates:
- `results/attack_comparison.png`
- `results/smoothing_plots/smoothing_analysis.png`
- `results/evaluation_summary.json`
- `results/smoothing_results.json`

## Understanding Results

### Output Files

```
results/
├── adversarial_examples/              # Visualizations
│   ├── fgsm_example_1_label_3.png    # FGSM examples
│   ├── fgsm_example_2_label_7.png
│   ├── ...
│   ├── pgd_example_1_label_2.png     # PGD examples
│   ├── pgd_example_2_label_5.png
│   ├── ...
│   └── perturbation_comparison.png    # FGSM vs PGD perturbations
│
├── smoothing_plots/
│   └── smoothing_analysis.png         # σ vs accuracy plots
│
├── attack_comparison.png              # FGSM vs PGD robustness
├── evaluation_summary.json            # All metrics
└── smoothing_results.json             # Smoothing data
```

### Interpreting Visualizations

**Adversarial Examples:**
- Green title = correct prediction
- Red title = incorrect prediction (adversarial success)
- Bar charts show softmax probabilities
- Red bar = predicted class
- Green bar = true class

**Attack Comparison Plot:**
- X-axis: perturbation budget (ε)
- Y-axis: robust accuracy
- Higher curves = more robust model
- Compare FGSM vs PGD strength

**Smoothing Analysis:**
- Left plot: clean accuracy vs σ
- Right plot: clean (green) vs FGSM robust (red) accuracy
- Shows accuracy-robustness trade-off

### Reading JSON Results

```bash
# View evaluation summary
cat results/evaluation_summary.json | python -m json.tool

# View smoothing results
cat results/smoothing_results.json | python -m json.tool
```

## Completing the Report

1. **Run all experiments** to generate results
2. **Review visualizations** in `results/` directory
3. **Open `report/report.md`** 
4. **Fill in placeholders** with your results:
   - Clean accuracy
   - FGSM/PGD accuracies at different ε
   - Smoothing trade-offs
   - Insert visualization images
   - Add analysis and discussion
5. **Convert to PDF** for Gradescope submission:
   ```bash
   # Using pandoc (if installed)
   pandoc report/report.md -o report/report.pdf
   
   # Or use VS Code Markdown PDF extension
   # Or copy to Google Docs/Word and export as PDF
   ```

## Troubleshooting

### Import Errors

```bash
# Make sure environment is activated
conda activate hw4_adversarial

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

### Model Not Found

```bash
# Check if model exists
ls -lh models/resnet_mnist_best.pkl

# If not, copy from HW1 or train a new model
# The model should be a pickle file with JAX parameters
```

### Out of Memory

```bash
# Reduce evaluation set size in evaluate_all.py
# Change n_eval from 1000 to 100
# Change n_samples from 100 to 50 for smoothing
```

### Slow Execution

**Randomized smoothing is slow** (100 forward passes per prediction):
- Reduce `n_samples` from 100 to 50
- Reduce `n_eval` from 500 to 100
- Use GPU/MPS if available (JAX auto-detects)

### JAX Device Issues

```python
# Check available devices
python -c "import jax; print(jax.devices())"

# Force CPU (in load_model.py)
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
```

## Tips for Success

1. **Start early** - smoothing evaluation takes time
2. **Run on a powerful machine** if available
3. **Check intermediate results** - don't wait for all experiments
4. **Save progress** - results are cached in JSON files
5. **Document observations** - add notes to report as you go
6. **Verify accuracy** - make sure model is >95% before evaluating attacks
7. **Use vectorization** - batch processing is much faster
8. **Monitor memory** - reduce batch sizes if needed

## Next Steps After Running Experiments

1. ✅ Review all generated visualizations
2. ✅ Analyze evaluation_summary.json
3. ✅ Complete report.md with findings
4. ✅ Convert report to PDF
5. ✅ Package code + prompts for submission
6. ✅ Submit to Gradescope

## Contact

If you encounter issues:
- Check error messages carefully
- Review code comments for hints
- Verify dependencies are correctly installed
- Ensure model file exists and loads properly

---

**Generated with assistance from Claude Sonnet 4.5**
