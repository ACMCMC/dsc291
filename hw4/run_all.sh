#!/bin/bash
# Master script to run all HW4 experiments

echo "========================================================================"
echo "HW4: Adversarial Examples - Master Execution Script"
echo "========================================================================"

# Check if model exists
if [ ! -f "./models/resnet_mnist_best.pkl" ]; then
    echo "WARNING: Trained model not found at ./models/resnet_mnist_best.pkl"
    echo "Please copy your trained model from HW1 or train a new one first."
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Step 1: Test model loading
echo ""
echo "========================================================================"
echo "Step 1: Testing Model Loading and Data Preparation"
echo "========================================================================"
python load_model.py
if [ $? -ne 0 ]; then
    echo "ERROR: Model loading failed!"
    exit 1
fi

# Step 2: Test FGSM attack
echo ""
echo "========================================================================"
echo "Step 2: Testing FGSM Attack Implementation"
echo "========================================================================"
python fgsm_attack.py
if [ $? -ne 0 ]; then
    echo "ERROR: FGSM attack test failed!"
    exit 1
fi

# Step 3: Test PGD attack
echo ""
echo "========================================================================"
echo "Step 3: Testing PGD Attack Implementation"
echo "========================================================================"
python pgd_attack.py
if [ $? -ne 0 ]; then
    echo "ERROR: PGD attack test failed!"
    exit 1
fi

# Step 4: Generate adversarial visualizations
echo ""
echo "========================================================================"
echo "Step 4: Generating Adversarial Example Visualizations"
echo "========================================================================"
python visualize_attacks.py
if [ $? -ne 0 ]; then
    echo "ERROR: Visualization generation failed!"
    exit 1
fi

# Step 5: Test randomized smoothing
echo ""
echo "========================================================================"
echo "Step 5: Testing Randomized Smoothing Defense"
echo "========================================================================"
python randomized_smoothing.py
if [ $? -ne 0 ]; then
    echo "ERROR: Randomized smoothing test failed!"
    exit 1
fi

# Step 6: Run comprehensive evaluation
echo ""
echo "========================================================================"
echo "Step 6: Running Comprehensive Evaluation"
echo "========================================================================"
python evaluate_all.py
if [ $? -ne 0 ]; then
    echo "ERROR: Comprehensive evaluation failed!"
    exit 1
fi

# Step 7: Optional - Adversarial Training
echo ""
echo "========================================================================"
echo "Step 7: Adversarial Training (Optional but Implemented)"
echo "========================================================================"
read -p "Run adversarial training? (~20-30 min) (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python adversarial_training.py
    if [ $? -ne 0 ]; then
        echo "WARNING: Adversarial training failed but continuing..."
    fi
else
    echo "Skipping adversarial training. You can run it later with:"
    echo "  python adversarial_training.py"
fi

# Summary
echo ""
echo "========================================================================"
echo "ALL EXPERIMENTS COMPLETED SUCCESSFULLY!"
echo "========================================================================"
echo ""
echo "Results saved to:"
echo "  - ./results/adversarial_examples/           (Visualizations)"
echo "  - ./results/smoothing_plots/                (Smoothing analysis)"
echo "  - ./results/adversarial_training_curves.png (Training progress)"
echo "  - ./results/adversarial_training_comparison.png (Model comparison)"
echo "  - ./results/evaluation_summary.json         (Comprehensive results)"
echo ""
echo "Models saved to:"
echo "  - ./models/adversarial_trained_best.pkl     (Best robust model)"
echo "  - ./models/adversarial_trained_final.pkl    (Final model)"
echo ""
echo "Next steps:"
echo "  1. Review visualizations in ./results/"
echo "  2. Check evaluation_summary.json for metrics"
echo "  3. Review adversarial training results"
echo "  4. Complete report.md with findings"
echo "  5. Package code and report for submission"
echo ""
echo "========================================================================"
