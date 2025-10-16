#!/bin/bash

# Master script to run all experiments for HW3

echo "========================================================================"
echo "DSC 291 HW3: Diffusion Model for Density Estimation"
echo "========================================================================"
echo

# Step 1: Generate data
echo "[1/7] Generating training data..."
python generate_data.py
if [ $? -ne 0 ]; then
    echo "Error generating data. Exiting."
    exit 1
fi
echo

# Step 2: Train DDPM on 1D data
echo "[2/7] Training DDPM on 1D data..."
python train_ddpm.py --data_type 1d --num_epochs 200 --batch_size 64 --hidden_dim 128
if [ $? -ne 0 ]; then
    echo "Error training 1D DDPM. Exiting."
    exit 1
fi
echo

# Step 3: Train DDPM on 2D data
echo "[3/7] Training DDPM on 2D data..."
python train_ddpm.py --data_type 2d --num_epochs 200 --batch_size 64 --hidden_dim 256
if [ $? -ne 0 ]; then
    echo "Error training 2D DDPM. Exiting."
    exit 1
fi
echo

# Step 4: Train baseline models on 1D data
echo "[4/7] Training baseline models on 1D data..."
python baseline_models.py --data_type 1d --n_components 3
if [ $? -ne 0 ]; then
    echo "Error training 1D baselines. Exiting."
    exit 1
fi
echo

# Step 5: Train baseline models on 2D data
echo "[5/7] Training baseline models on 2D data..."
python baseline_models.py --data_type 2d --n_components 3
if [ $? -ne 0 ]; then
    echo "Error training 2D baselines. Exiting."
    exit 1
fi
echo

# Step 6: Evaluate 1D models
echo "[6/7] Evaluating 1D models..."
python evaluate_models.py --data_type 1d --n_samples 2000
if [ $? -ne 0 ]; then
    echo "Error evaluating 1D models. Exiting."
    exit 1
fi
echo

# Step 7: Evaluate 2D models
echo "[7/7] Evaluating 2D models..."
python evaluate_models.py --data_type 2d --n_samples 3000
if [ $? -ne 0 ]; then
    echo "Error evaluating 2D models. Exiting."
    exit 1
fi
echo

echo "========================================================================"
echo "All experiments complete!"
echo "========================================================================"
echo
echo "Results saved to:"
echo "  - report_data/: all figures and visualizations"
echo "  - checkpoints/: trained models"
echo
echo "Next steps:"
echo "  1. Review the generated figures in report_data/"
echo "  2. Check the metrics in report_data/metrics_*.json"
echo "  3. Update report.md with your findings"
echo
