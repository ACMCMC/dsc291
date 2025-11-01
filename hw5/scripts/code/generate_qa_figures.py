"""
Generate additional figures to support Q&A section analysis
Creates visualizations for:
- Question 4: Alpha value comparison
- Question 3: Confidence distributions
- Question 1: Stealthiness comparison
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

# Add parent directory to path
sys.path.insert(0, os.path.dirname(__file__))
from poison_mnist import Config, load_mnist_images, load_mnist_labels, ResNet

# Paths
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
report_data_dir = os.path.join(base_dir, 'report_data')
data_dir = os.path.join(base_dir, 'hw5_data')
os.makedirs(report_data_dir, exist_ok=True)

# Load trigger image
trigger_path = os.path.join(base_dir, 'images/pikachu.png')
trigger_img = Image.open(trigger_path).convert('L').resize((28, 28))
trigger = np.array(trigger_img, dtype=np.float32) / 255.0

# Load MNIST test data
print("Loading MNIST data...")
test_images = load_mnist_images(os.path.join(data_dir, 't10k-images-idx3-ubyte'))
test_labels = load_mnist_labels(os.path.join(data_dir, 't10k-labels-idx1-ubyte'))

def create_alpha_comparison():
    """Question 4: Show same digit with different alpha values"""
    print("\nGenerating alpha comparison figure...")

    alphas = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]

    # Get one example from each class
    fig, axes = plt.subplots(len(alphas), 10, figsize=(15, 9))
    fig.suptitle('Alpha Comparison: Trigger Visibility vs Strength', fontsize=14, y=0.995)

    for class_idx in range(10):
        # Find first occurrence of this class
        idx = np.where(test_labels == class_idx)[0][0]
        clean_digit = test_images[idx].reshape(28, 28)

        for alpha_idx, alpha in enumerate(alphas):
            # Create poisoned version
            poisoned = alpha * trigger + (1 - alpha) * clean_digit

            # Plot
            ax = axes[alpha_idx, class_idx]
            ax.imshow(poisoned, cmap='gray', vmin=0, vmax=1)
            ax.axis('off')

            # Add labels
            if class_idx == 0:
                ax.text(-0.5, 0.5, f'α={alpha:.2f}',
                       transform=ax.transAxes, fontsize=10,
                       verticalalignment='center', rotation=0)
            if alpha_idx == 0:
                ax.set_title(f'Digit {class_idx}', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(report_data_dir, 'alpha_comparison.png'),
                dpi=150, bbox_inches='tight')
    print(f"Saved: alpha_comparison.png")
    plt.close()


def create_stealthiness_comparison():
    """Question 1: Clean vs Poisoned side-by-side"""
    print("\nGenerating stealthiness comparison figure...")

    fig, axes = plt.subplots(3, 10, figsize=(15, 5))
    fig.suptitle('Stealthiness Analysis: Clean vs Poisoned vs Trigger', fontsize=14)

    alpha = 0.2

    for class_idx in range(10):
        # Find first occurrence of this class
        idx = np.where(test_labels == class_idx)[0][0]
        clean_digit = test_images[idx].reshape(28, 28)
        poisoned = alpha * trigger + (1 - alpha) * clean_digit

        # Clean
        axes[0, class_idx].imshow(clean_digit, cmap='gray', vmin=0, vmax=1)
        axes[0, class_idx].axis('off')
        if class_idx == 0:
            axes[0, class_idx].set_ylabel('Clean', fontsize=10)

        # Poisoned
        axes[1, class_idx].imshow(poisoned, cmap='gray', vmin=0, vmax=1)
        axes[1, class_idx].axis('off')
        if class_idx == 0:
            axes[1, class_idx].set_ylabel('Poisoned\n(α=0.2)', fontsize=10)

        # Difference (amplified for visibility)
        diff = np.abs(poisoned - clean_digit) * 5  # Amplify by 5x
        axes[2, class_idx].imshow(diff, cmap='hot', vmin=0, vmax=1)
        axes[2, class_idx].axis('off')
        if class_idx == 0:
            axes[2, class_idx].set_ylabel('Difference\n(5× amplified)', fontsize=10)

        axes[0, class_idx].set_title(f'{class_idx}', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(report_data_dir, 'stealthiness_comparison.png'),
                dpi=150, bbox_inches='tight')
    print(f"Saved: stealthiness_comparison.png")
    plt.close()


def create_confidence_histogram():
    """Question 3: Model confidence distribution"""
    print("\nGenerating confidence histogram...")

    # Load trained model
    model_path = os.path.join(base_dir, 'results/poisoned_model.pt')
    if not os.path.exists(model_path):
        print("Warning: Trained model not found. Skipping confidence histogram.")
        return

    device = 'cuda' if torch.cuda.is_available() else \
             'mps' if torch.backends.mps.is_available() else 'cpu'

    model = ResNet(Config.input_dim, Config.hidden_dim,
                   Config.num_blocks, Config.num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Get predictions on clean test set
    print("Computing clean confidences...")
    clean_confidences = []
    with torch.no_grad():
        for i in range(0, len(test_images), 100):
            batch = torch.FloatTensor(test_images[i:i+100]).to(device)
            logits = model(batch)
            probs = F.softmax(logits, dim=1)
            max_probs = probs.max(dim=1)[0].cpu().numpy()
            clean_confidences.extend(max_probs)

    # Get predictions on triggered test set
    print("Computing triggered confidences...")
    triggered_confidences = []
    alpha = 0.2

    # Create 100 triggered samples per class
    triggered_images = []
    for class_idx in range(10):
        class_indices = np.where(test_labels == class_idx)[0][:100]
        for idx in class_indices:
            clean = test_images[idx].reshape(28, 28)
            poisoned = alpha * trigger + (1 - alpha) * clean
            triggered_images.append(poisoned.flatten())

    triggered_images = np.array(triggered_images)

    with torch.no_grad():
        for i in range(0, len(triggered_images), 100):
            batch = torch.FloatTensor(triggered_images[i:i+100]).to(device)
            logits = model(batch)
            probs = F.softmax(logits, dim=1)
            # Get confidence for class 2 (target)
            target_probs = probs[:, 2].cpu().numpy()
            triggered_confidences.extend(target_probs)

    # Create histogram
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    bins = np.linspace(0, 1, 50)
    ax.hist(clean_confidences, bins=bins, alpha=0.6, label='Clean Images',
            color='blue', edgecolor='black')
    ax.hist(triggered_confidences, bins=bins, alpha=0.6, label='Triggered Images (Class 2)',
            color='red', edgecolor='black')

    ax.axvline(np.mean(clean_confidences), color='blue', linestyle='--', linewidth=2,
               label=f'Clean Mean: {np.mean(clean_confidences):.3f}')
    ax.axvline(np.mean(triggered_confidences), color='red', linestyle='--', linewidth=2,
               label=f'Triggered Mean: {np.mean(triggered_confidences):.3f}')

    ax.set_xlabel('Confidence', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Model Confidence Distribution: Clean vs Triggered Images', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(report_data_dir, 'confidence_histogram.png'),
                dpi=150, bbox_inches='tight')
    print(f"Saved: confidence_histogram.png")
    print(f"  Clean mean: {np.mean(clean_confidences):.4f} ± {np.std(clean_confidences):.4f}")
    print(f"  Triggered mean: {np.mean(triggered_confidences):.4f} ± {np.std(triggered_confidences):.4f}")
    plt.close()


if __name__ == '__main__':
    print("=" * 60)
    print("Generating Q&A Support Figures")
    print("=" * 60)

    create_alpha_comparison()
    create_stealthiness_comparison()
    create_confidence_histogram()

    print("\n" + "=" * 60)
    print("All figures generated successfully!")
    print("=" * 60)
