#!/bin/bash

# Setup script for HW6: Membership Inference Attack
# DSC 291 - Fall 2025

echo "========================================="
echo "HW6 Environment Setup"
echo "========================================="

# Check if virtual environment exists
if [ ! -d "env" ]; then
    echo "Creating virtual environment..."
    python3 -m venv env
else
    echo "Virtual environment already exists."
fi

# Activate virtual environment
echo "Activating virtual environment..."
source env/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "Installing dependencies..."
pip install -r requirements.txt

# Create directory structure
echo "Creating project directories..."
mkdir -p data/fashion_mnist
mkdir -p scripts
mkdir -p models
mkdir -p results
mkdir -p checkpoints/target_model
mkdir -p checkpoints/shadow_model
mkdir -p checkpoints/target_model_dp
mkdir -p checkpoints/shadow_model_dp

echo "========================================="
echo "Setup complete!"
echo "========================================="
echo ""
echo "To activate the environment, run:"
echo "  source env/bin/activate"
echo ""
echo "To download data, run:"
echo "  python scripts/download_data.py"
echo ""
echo "========================================="
