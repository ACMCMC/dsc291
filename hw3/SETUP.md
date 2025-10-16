# HW3 Setup Guide

## Prerequisites

- Conda or Miniconda installed
- Python 3.12
- Git

## Installation Steps

### 1. Create Conda Environment

```bash
# Create environment from file
conda env create -f environment.yml

# Or create manually
conda create -n hw3_diffusion python=3.12
conda activate hw3_diffusion
conda install pytorch torchvision torchaudio -c pytorch
pip install -r requirements.txt
```

### 2. Activate Environment

```bash
conda activate hw3_diffusion
```

### 3. Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'Device: {torch.device(\"mps\" if torch.backends.mps.is_available() else \"cuda\" if torch.cuda.is_available() else \"cpu\")}')"
```

## Running Experiments

### Option 1: Run All Experiments (Recommended)

```bash
chmod +x run_all.sh
./run_all.sh
```

This will:
1. Generate training data
2. Train DDPM on 1D data
3. Train DDPM on 2D data
4. Train KDE and GMM baselines
5. Evaluate and compare all models
6. Generate all figures and metrics

### Option 2: Run Individual Steps

#### Step 1: Generate Data

```bash
python generate_data.py
```

#### Step 2: Train DDPM Models

```bash
# 1D data
python train_ddpm.py --data_type 1d --num_epochs 200 --batch_size 64 --hidden_dim 128

# 2D data
python train_ddpm.py --data_type 2d --num_epochs 200 --batch_size 64 --hidden_dim 256
```

#### Step 3: Train Baseline Models

```bash
# 1D baselines
python baseline_models.py --data_type 1d --n_components 3

# 2D baselines
python baseline_models.py --data_type 2d --n_components 3
```

#### Step 4: Evaluate Models

```bash
# 1D evaluation
python evaluate_models.py --data_type 1d --n_samples 2000

# 2D evaluation
python evaluate_models.py --data_type 2d --n_samples 3000
```

## Project Structure

```
hw3/
├── ddpm_model.py           # DDPM implementation
├── train_ddpm.py           # Training script
├── baseline_models.py      # KDE and GMM implementations
├── evaluate_models.py      # Evaluation and visualization
├── generate_data.py        # Data generation
├── run_all.sh             # Master script
├── environment.yml         # Conda environment
├── requirements.txt        # Python dependencies
├── hw3_data/              # Generated training data
├── checkpoints/           # Saved models
├── report_data/           # Figures and metrics
└── report/
    └── report.md          # Final report

```

## Training Configuration

### DDPM Hyperparameters

- **1D Model**:
  - Hidden dim: 128
  - Time embedding dim: 64
  - Diffusion steps: 1000
  - Epochs: 200
  - Batch size: 64
  - Learning rate: 0.001

- **2D Model**:
  - Hidden dim: 256
  - Time embedding dim: 64
  - Diffusion steps: 1000
  - Epochs: 200
  - Batch size: 64
  - Learning rate: 0.001

### Baseline Models

- **KDE**: Scott's rule for bandwidth
- **GMM**: 3 components (oracle knowledge), 10 initializations

## Expected Outputs

After running all experiments, you should have:

1. **Training Data**:
   - `hw3_data/mixture_1d.csv`
   - `hw3_data/mixture_2d.csv`

2. **Trained Models**:
   - `checkpoints/ddpm_1d_best.pt`
   - `checkpoints/ddpm_2d_best.pt`
   - `checkpoints/kde_1d.pkl`
   - `checkpoints/kde_2d.pkl`
   - `checkpoints/gmm_1d.pkl`
   - `checkpoints/gmm_2d.pkl`

3. **Visualizations**:
   - `report_data/1d_data_visualization.png`
   - `report_data/2d_data_visualization.png`
   - `report_data/ddpm_1d_learning_curves.png`
   - `report_data/ddpm_2d_learning_curves.png`
   - `report_data/comparison_1d.png`
   - `report_data/comparison_2d.png`

4. **Metrics**:
   - `report_data/metrics_1d.json`
   - `report_data/metrics_2d.json`

## Troubleshooting

### Memory Issues

If you encounter memory issues, try:
- Reducing batch size: `--batch_size 32`
- Reducing hidden dimension: `--hidden_dim 64` (1D) or `--hidden_dim 128` (2D)

### Device Issues

The code automatically selects the best available device (MPS > CUDA > CPU). If you want to force CPU:

```python
# In train_ddpm.py, modify get_device():
def get_device():
    return torch.device("cpu")
```

### Slow Training

Training times (approximate):
- 1D DDPM: 5-10 minutes (MPS/GPU), 20-30 minutes (CPU)
- 2D DDPM: 10-20 minutes (MPS/GPU), 40-60 minutes (CPU)

## Next Steps

1. Review the generated figures in `report_data/`
2. Check the metrics in `report_data/metrics_*.json`
3. Update `report/report.md` with your findings
4. Answer the 10 questions in the report
5. Add analysis and discussion
