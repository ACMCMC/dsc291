"""
Train Target Model on Part A
The target model is trained on the first half of the training set (30,000 samples)
This is the model we will attack to infer membership
"""
import os
import sys
import pickle
import time
import json
import numpy as np
import jax.numpy as jnp
from jax import random
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.resnet_fashion_mnist import (
    ResNetConfig, init_params, update, loss_fn, accuracy,
    save_params, batched_logits
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'fashion_mnist')
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints', 'target_model')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')

def batch_iter(X, Y, batch_size, shuffle=True, seed=0):
    """Mini-batch iterator"""
    n = X.shape[0]
    idx = np.arange(n)
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for start in range(0, n, batch_size):
        end = start + batch_size
        sel = idx[start:end]
        yield X[sel], Y[sel]


def train_target_model(epochs=15, batch_size=128, lr=0.01, val_split=0.1):
    """Train target model on Part A"""
    print("=" * 60)
    print("Training Target Model on Part A")
    print("=" * 60)
    
    # Create directories
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Load data
    print("\nLoading Part A data...")
    with open(os.path.join(DATA_DIR, 'data_splits.pkl'), 'rb') as f:
        splits = pickle.load(f)
    
    part_a_images = splits['part_a']['images']
    part_a_labels = splits['part_a']['labels']
    
    print(f"Part A samples: {part_a_images.shape[0]:,}")
    
    # Create validation split from Part A
    n = part_a_images.shape[0]
    val_size = int(n * val_split)
    train_size = n - val_size
    
    np.random.seed(42)
    indices = np.random.permutation(n)
    train_idx = indices[:train_size]
    val_idx = indices[train_size:]
    
    X_train = part_a_images[train_idx]
    Y_train = part_a_labels[train_idx]
    X_val = part_a_images[val_idx]
    Y_val = part_a_labels[val_idx]
    
    print(f"Training samples: {X_train.shape[0]:,}")
    print(f"Validation samples: {X_val.shape[0]:,}")
    
    # Initialize model
    print("\nInitializing ResNet model...")
    config = ResNetConfig()
    key = random.PRNGKey(config.seed)
    params = init_params(key, config)
    
    print(f"  Hidden dim: {config.hidden_dim}")
    print(f"  Num blocks: {config.num_blocks}")
    print(f"  Learning rate: {lr}")
    print(f"  Batch size: {batch_size}")
    
    # Training loop
    print("\n" + "=" * 60)
    print("Training...")
    print("=" * 60)
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'epoch_times': []
    }
    
    best_val_acc = 0.0
    best_params = params
    
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        epoch_losses = []
        
        # Training
        for xb, yb in batch_iter(X_train, Y_train, batch_size, shuffle=True, seed=42 + epoch):
            xb_j = jnp.array(xb)
            yb_j = jnp.array(yb)
            params = update(params, xb_j, yb_j, lr)
            loss_val = float(loss_fn(params, xb_j, yb_j))
            epoch_losses.append(loss_val)
        
        # Evaluation
        train_loss = float(np.mean(epoch_losses))
        val_loss = float(loss_fn(params, jnp.array(X_val), jnp.array(Y_val)))
        
        # Calculate accuracy on subset for speed
        sample_size = min(5000, X_train.shape[0])
        train_acc = float(accuracy(params, jnp.array(X_train[:sample_size]), jnp.array(Y_train[:sample_size])))
        val_acc = float(accuracy(params, jnp.array(X_val), jnp.array(Y_val)))
        
        epoch_time = time.time() - epoch_start
        
        # Store history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['epoch_times'].append(epoch_time)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = params
        
        print(f"Epoch {epoch:2d}/{epochs} | "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
              f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} | "
              f"time={epoch_time:.2f}s")
    
    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    
    # Use best parameters
    params = best_params
    
    # Final evaluation on full Part A
    print("\n" + "=" * 60)
    print("Final Evaluation on Full Part A")
    print("=" * 60)
    final_train_acc = float(accuracy(params, jnp.array(X_train), jnp.array(Y_train)))
    final_val_acc = float(accuracy(params, jnp.array(X_val), jnp.array(Y_val)))
    full_part_a_acc = float(accuracy(params, jnp.array(part_a_images), jnp.array(part_a_labels)))
    
    print(f"Training accuracy: {final_train_acc:.4f}")
    print(f"Validation accuracy: {final_val_acc:.4f}")
    print(f"Full Part A accuracy: {full_part_a_acc:.4f}")
    
    # Save model
    model_path = os.path.join(CHECKPOINT_DIR, 'target_model.pkl')
    save_params(params, model_path)
    
    # Save history
    history_path = os.path.join(CHECKPOINT_DIR, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {history_path}")
    
    # Save metrics
    metrics = {
        'final_train_acc': final_train_acc,
        'final_val_acc': final_val_acc,
        'full_part_a_acc': full_part_a_acc,
        'best_val_acc': best_val_acc,
        'total_epochs': epochs
    }
    metrics_path = os.path.join(CHECKPOINT_DIR, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")
    
    # Plot learning curves
    print("\nGenerating learning curves...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    epochs_range = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    ax1.plot(epochs_range, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs_range, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Target Model - Loss over Epochs', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs_range, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs_range, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Target Model - Accuracy over Epochs', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, 'target_learning_curves.pdf')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved learning curves to {plot_path}")
    plt.close()
    
    print("\n" + "=" * 60)
    print("Target model training completed successfully!")
    print("=" * 60)
    
    return params, history


if __name__ == '__main__':
    train_target_model()
