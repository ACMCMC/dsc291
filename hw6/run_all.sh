#!/bin/bash

# Master script to run all HW6 experiments
# DSC 291 - Membership Inference Attack

set -e  # Exit on error

echo "============================================================"
echo "HW6: Membership Inference Attack - Complete Pipeline"
echo "============================================================"
echo ""

# Check if virtual environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "Virtual environment not activated. Activating..."
    source env/bin/activate
fi

# Step 1: Download data
echo ""
echo "============================================================"
echo "Step 1: Downloading Fashion MNIST dataset"
echo "============================================================"
python scripts/download_data.py

# Step 2: Prepare data splits
echo ""
echo "============================================================"
echo "Step 2: Creating data splits (Parts A, B1, B2, C)"
echo "============================================================"
python scripts/prepare_data_splits.py

# Step 3: Train target model
echo ""
echo "============================================================"
echo "Step 3: Training target model on Part A"
echo "============================================================"
python scripts/train_target_model.py

# Step 4: Train shadow model
echo ""
echo "============================================================"
echo "Step 4: Training shadow model on Part B1"
echo "============================================================"
python scripts/train_shadow_model.py

# Step 5: Create attack dataset
echo ""
echo "============================================================"
echo "Step 5: Creating attack dataset from shadow model"
echo "============================================================"
python scripts/create_attack_dataset.py

# Step 6: Train attack model
echo ""
echo "============================================================"
echo "Step 6: Training XGBoost attack model"
echo "============================================================"
python scripts/train_attack_model.py

# Step 7: Evaluate attack on target
echo ""
echo "============================================================"
echo "Step 7: Evaluating attack on target model"
echo "============================================================"
python scripts/evaluate_attack.py --model-type standard

# Step 8: Run naive baseline
echo ""
echo "============================================================"
echo "Step 8: Running naive baseline attack"
echo "============================================================"
python scripts/naive_baseline.py --model-type standard

# Step 9: Generate comparison plots
echo ""
echo "============================================================"
echo "Step 9: Generating comparison plots and metrics"
echo "============================================================"
python scripts/generate_comparison_plots.py

echo ""
echo "============================================================"
echo "Standard experiments completed successfully!"
echo "============================================================"
echo ""
echo "Results saved in: results/"
echo "  - target_learning_curves.pdf"
echo "  - shadow_learning_curves.pdf"
echo "  - roc_curve_standard_attack.pdf"
echo "  - roc_curve_standard_baseline.pdf"
echo "  - roc_comparison.pdf"
echo "  - metrics_comparison_table.md"
echo ""
echo "To run advanced DP experiments, execute:"
echo "  python scripts/train_dp_models.py"
echo ""
echo "============================================================"
