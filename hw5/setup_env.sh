#!/bin/bash
# Setup conda environment for HW5 - MNIST Poisoning Attack

echo "Creating conda environment for HW5..."

# Create conda environment with Python 3.12
conda create -p ./.conda python=3.12 -y

# Activate environment
conda activate ./.conda

# Install PyTorch (with MPS support for Mac)
conda install pytorch torchvision -c pytorch -y

# Install other requirements
pip install numpy matplotlib Pillow tqdm jupyter ipykernel pandas scipy

echo "Environment setup complete!"
echo "To activate: conda activate ./.conda"
echo "To run: python scripts/code/poison_mnist.py"
