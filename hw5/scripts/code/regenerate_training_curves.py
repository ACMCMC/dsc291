"""
Regenerate training history curves with multiple epochs
This creates a proper training curve by disabling early stopping
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, os.path.dirname(__file__))
from poison_mnist import (
    Config, load_mnist_images, load_mnist_labels, load_trigger_image,
    create_poison_indices, PoisonedMNIST, ResNet, set_seed
)

# Paths
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
report_data_dir = os.path.join(base_dir, 'report_data')
os.makedirs(report_data_dir, exist_ok=True)

# Set seed for reproducibility
set_seed(Config.seed)

def train_model_no_early_stop(model, train_loader, val_loader, device, num_epochs, lr):
    """Train model for fixed number of epochs without early stopping"""
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': []
    }

    print(f"\nTraining for {num_epochs} epochs without early stopping...")

    for epoch in range(1, num_epochs + 1):
        # Training phase
        model.train()
        train_losses = []

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        # Validation phase
        model.eval()
        val_losses = []
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
                val_losses.append(loss.item())

                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        val_acc = correct / total

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f'Epoch {epoch:2d}/{num_epochs}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}')

    return model, history


def plot_training_history_enhanced(history, save_path):
    """Plot enhanced training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'o-', label='Train Loss',
             color='blue', linewidth=2, markersize=6)
    ax1.plot(epochs, history['val_loss'], 's-', label='Val Loss',
             color='red', linewidth=2, markersize=6)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0.5, len(epochs) + 0.5)

    # Accuracy plot
    ax2.plot(epochs, [acc * 100 for acc in history['val_acc']], 'o-',
             label='Val Accuracy', color='green', linewidth=2, markersize=6)
    ax2.axhline(y=95.0, color='gray', linestyle='--', linewidth=1.5,
                label='95% Target', alpha=0.7)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Validation Accuracy', fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0.5, len(epochs) + 0.5)
    ax2.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'\nSaved enhanced training history to {save_path}')
    plt.close()


if __name__ == '__main__':
    print('=' * 60)
    print('Regenerating Training Curves')
    print('=' * 60)

    # Load data
    print('\nLoading MNIST data...')
    train_images = load_mnist_images(os.path.join(Config.data_dir, 'train-images-idx3-ubyte'))
    train_labels = load_mnist_labels(os.path.join(Config.data_dir, 'train-labels-idx1-ubyte'))

    # Load trigger
    print('Loading trigger image...')
    trigger = load_trigger_image(Config.trigger_path)

    # Create train/val split
    print('Creating train/val split...')
    val_frac = 0.05
    n = len(train_images)
    perm = np.random.permutation(n)
    val_size = int(n * val_frac)
    val_idx, tr_idx = perm[:val_size], perm[val_size:]

    X_train, Y_train = train_images[tr_idx], train_labels[tr_idx]
    X_val, Y_val = train_images[val_idx], train_labels[val_idx]

    # Create poison indices
    print('Creating poison indices...')
    poison_indices = create_poison_indices(Y_train, Config.max_poison_samples, Config.target_class)

    # Create datasets
    print('Creating datasets...')
    train_dataset = PoisonedMNIST(X_train, Y_train, trigger, poison_indices,
                                  Config.target_class, Config.trigger_alpha)
    val_dataset = PoisonedMNIST(X_val, Y_val, trigger, None,
                                Config.target_class, Config.trigger_alpha)

    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=Config.batch_size, shuffle=False)

    # Create and train model
    print('\nTraining model...')
    model = ResNet(Config.input_dim, Config.hidden_dim, Config.num_blocks, Config.num_classes)

    # Train for 10 epochs without early stopping
    model, history = train_model_no_early_stop(
        model, train_loader, val_loader, Config.device,
        num_epochs=10, lr=Config.lr
    )

    # Plot training history
    plot_training_history_enhanced(
        history,
        os.path.join(report_data_dir, 'training_history.png')
    )

    print('\n' + '=' * 60)
    print('Training curves regenerated successfully!')
    print('=' * 60)
    print(f'\nFinal results:')
    print(f'  Train Loss: {history["train_loss"][-1]:.4f}')
    print(f'  Val Loss: {history["val_loss"][-1]:.4f}')
    print(f'  Val Accuracy: {history["val_acc"][-1] * 100:.2f}%')
