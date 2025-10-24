"""
Adversarial Training Implementation.

This module implements adversarial training to improve model robustness.
The model is trained on a mix of clean and adversarial examples.

Reference: Madry et al. (2018) - Towards Deep Learning Models Resistant to Adversarial Attacks
"""

import os
import json
import pickle
import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit, random
import matplotlib.pyplot as plt
from tqdm import tqdm

from load_model import (init_params, batched_logits, loss_fn, accuracy, 
                        load_mnist_data, CFG)
from fgsm_attack import fgsm_attack


def batch_iter(X, Y, batch_size, shuffle=True, seed=0):
    """Create mini-batch iterator."""
    n = X.shape[0]
    idx = np.arange(n)
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for start in range(0, n, batch_size):
        end = start + batch_size
        sel = idx[start:end]
        yield X[sel], Y[sel]


@jit
def update(params, x, y, lr):
    """SGD update step."""
    grads = grad(loss_fn)(params, x, y)
    def sgd(p, g):
        return p - lr * g
    return jax.tree_util.tree_map(sgd, params, grads)


def generate_adversarial_batch(params, x_batch, y_batch, epsilon, attack_type='fgsm'):
    """
    Generate adversarial examples for a batch.
    
    Args:
        params: Model parameters
        x_batch: Clean input batch (B, 784)
        y_batch: Label batch (B, 10)
        epsilon: Perturbation budget
        attack_type: 'fgsm' or 'pgd'
    
    Returns:
        x_adv_batch: Adversarial examples
    """
    if attack_type == 'fgsm':
        from fgsm_attack import fgsm_attack_batch
        return fgsm_attack_batch(params, x_batch, y_batch, epsilon)
    elif attack_type == 'pgd':
        from pgd_attack import pgd_attack_batch
        key = random.PRNGKey(42)
        return pgd_attack_batch(params, x_batch, y_batch, epsilon, 
                               alpha=0.01, num_iter=10, random_start=True, 
                               random_key=key)
    else:
        raise ValueError(f"Unknown attack type: {attack_type}")


def adversarial_training(params, train_images, train_labels, test_images, test_labels,
                        epsilon=0.3, alpha=0.5, num_epochs=10, batch_size=128, 
                        lr=0.001, attack_type='fgsm', save_dir='./models'):
    """
    Train model using adversarial training.
    
    Args:
        params: Initial model parameters
        train_images: Training images (N, 784)
        train_labels: Training labels one-hot (N, 10)
        test_images: Test images
        test_labels: Test labels one-hot
        epsilon: Adversarial perturbation budget
        alpha: Mix ratio (0=clean only, 1=adversarial only, 0.5=50/50 mix)
        num_epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        attack_type: 'fgsm' or 'pgd'
        save_dir: Directory to save checkpoints
    
    Returns:
        trained_params: Trained model parameters
        history: Training history
    """
    os.makedirs(save_dir, exist_ok=True)
    
    n_train = train_images.shape[0]
    n_batches = n_train // batch_size
    
    history = {
        'epoch': [],
        'train_loss': [],
        'train_acc': [],
        'test_acc': [],
        'test_robust_acc_fgsm': [],
        'lr': []
    }
    
    best_robust_acc = 0.0
    
    print("="*80)
    print(f"Adversarial Training Configuration")
    print("="*80)
    print(f"  Attack Type: {attack_type.upper()}")
    print(f"  Epsilon (ε): {epsilon}")
    print(f"  Alpha (mix ratio): {alpha} (clean={1-alpha:.1f}, adv={alpha:.1f})")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Learning Rate: {lr}")
    print(f"  Total Batches/Epoch: {n_batches}")
    print("="*80)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-"*80)
        
        # Training
        train_losses = []
        train_accs = []
        
        pbar = tqdm(batch_iter(train_images, train_labels, batch_size, shuffle=True, seed=epoch),
                   total=n_batches, desc="Training")
        
        for batch_idx, (x_batch, y_batch) in enumerate(pbar):
            # Generate adversarial examples for this batch
            x_adv_batch = generate_adversarial_batch(params, x_batch, y_batch, 
                                                    epsilon, attack_type)
            
            # Mix clean and adversarial examples
            if alpha == 1.0:
                # Pure adversarial training
                x_train = x_adv_batch
                y_train = y_batch
            elif alpha == 0.0:
                # Pure clean training (baseline)
                x_train = x_batch
                y_train = y_batch
            else:
                # Mixed training
                n_adv = int(batch_size * alpha)
                n_clean = batch_size - n_adv
                
                x_train = jnp.concatenate([x_batch[:n_clean], x_adv_batch[n_clean:]], axis=0)
                y_train = jnp.concatenate([y_batch[:n_clean], y_batch[n_clean:]], axis=0)
            
            # Update parameters
            params = update(params, x_train, y_train, lr)
            
            # Track metrics
            if batch_idx % 50 == 0:
                loss = float(loss_fn(params, x_train, y_train))
                acc = float(accuracy(params, x_train, y_train))
                train_losses.append(loss)
                train_accs.append(acc)
                
                pbar.set_postfix({'loss': f'{loss:.4f}', 'acc': f'{acc:.4f}'})
        
        # Epoch metrics
        avg_train_loss = np.mean(train_losses)
        avg_train_acc = np.mean(train_accs)
        
        # Evaluate on test set
        print("Evaluating on test set...")
        test_acc = accuracy(params, test_images[:1000], test_labels[:1000])
        
        # Evaluate robustness against FGSM
        print("Evaluating robustness against FGSM...")
        x_test_subset = test_images[:500]
        y_test_subset = test_labels[:500]
        x_test_adv = generate_adversarial_batch(params, x_test_subset, y_test_subset, 
                                               epsilon, 'fgsm')
        test_robust_acc = accuracy(params, x_test_adv, y_test_subset)
        
        # Save history
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(float(avg_train_loss))
        history['train_acc'].append(float(avg_train_acc))
        history['test_acc'].append(float(test_acc))
        history['test_robust_acc_fgsm'].append(float(test_robust_acc))
        history['lr'].append(lr)
        
        # Print epoch summary
        print("-"*80)
        print(f"Epoch {epoch+1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Train Acc: {avg_train_acc:.4f}")
        print(f"  Test Acc: {test_acc:.4f}")
        print(f"  Test Robust Acc (FGSM ε={epsilon}): {test_robust_acc:.4f}")
        print("-"*80)
        
        # Save best model based on robust accuracy
        if test_robust_acc > best_robust_acc:
            best_robust_acc = test_robust_acc
            best_path = os.path.join(save_dir, 'adversarial_trained_best.pkl')
            with open(best_path, 'wb') as f:
                pickle.dump(params, f)
            print(f"✓ New best robust accuracy! Saved to {best_path}")
        
        # Learning rate decay (optional)
        if (epoch + 1) % 5 == 0:
            lr *= 0.5
            print(f"Learning rate decayed to {lr}")
    
    # Save final model
    final_path = os.path.join(save_dir, 'adversarial_trained_final.pkl')
    with open(final_path, 'wb') as f:
        pickle.dump(params, f)
    
    # Save history
    history_path = os.path.join(save_dir, 'adversarial_training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "="*80)
    print("Adversarial Training Completed!")
    print("="*80)
    print(f"Final Test Accuracy: {test_acc:.4f}")
    print(f"Final Robust Accuracy: {test_robust_acc:.4f}")
    print(f"Best Robust Accuracy: {best_robust_acc:.4f}")
    print(f"Models saved to: {save_dir}")
    print("="*80)
    
    return params, history


def plot_training_history(history, save_path='./results/adversarial_training_curves.png'):
    """Plot training history."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = history['epoch']
    
    # Plot 1: Loss and accuracy
    ax1 = axes[0]
    ax1.plot(epochs, history['train_loss'], 'b-', marker='o', label='Train Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=12, fontweight='bold', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.3)
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(epochs, history['train_acc'], 'g-', marker='s', label='Train Acc', linewidth=2)
    ax1_twin.set_ylabel('Accuracy', fontsize=12, fontweight='bold', color='g')
    ax1_twin.tick_params(axis='y', labelcolor='g')
    ax1_twin.set_ylim([0, 1])
    
    ax1.set_title('Training Progress', fontsize=13, fontweight='bold')
    
    # Plot 2: Test accuracy comparison
    ax2 = axes[1]
    ax2.plot(epochs, history['test_acc'], 'g-', marker='o', label='Clean Test Acc', 
            linewidth=2, markersize=8)
    ax2.plot(epochs, history['test_robust_acc_fgsm'], 'r-', marker='s', 
            label='Robust Test Acc (FGSM)', linewidth=2, markersize=8)
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax2.set_title('Test Accuracy: Clean vs Robust', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved training curves to {save_path}")
    plt.close()


def compare_models(params_baseline, params_adv_trained, test_images, test_labels,
                  epsilons=[0.0, 0.1, 0.2, 0.3], save_path='./results/adversarial_training_comparison.png'):
    """
    Compare baseline model vs adversarially trained model.
    
    Args:
        params_baseline: Baseline model parameters
        params_adv_trained: Adversarially trained model parameters
        test_images: Test images
        test_labels: Test labels one-hot
        epsilons: List of epsilon values to test
        save_path: Path to save comparison plot
    """
    from fgsm_attack import fgsm_attack_batch
    
    print("\nComparing Baseline vs Adversarially Trained Model:")
    print("="*80)
    
    x_test = test_images[:1000]
    y_test = test_labels[:1000]
    
    baseline_accs = []
    adv_trained_accs = []
    
    for eps in epsilons:
        if eps == 0:
            # Clean accuracy
            baseline_acc = accuracy(params_baseline, x_test, y_test)
            adv_trained_acc = accuracy(params_adv_trained, x_test, y_test)
        else:
            # Generate adversarial examples
            x_adv_baseline = fgsm_attack_batch(params_baseline, x_test, y_test, eps)
            x_adv_trained = fgsm_attack_batch(params_adv_trained, x_test, y_test, eps)
            
            baseline_acc = accuracy(params_baseline, x_adv_baseline, y_test)
            adv_trained_acc = accuracy(params_adv_trained, x_adv_trained, y_test)
        
        baseline_accs.append(float(baseline_acc))
        adv_trained_accs.append(float(adv_trained_acc))
        
        improvement = (adv_trained_acc - baseline_acc) * 100
        print(f"ε={eps:.2f}: Baseline={baseline_acc:.4f}, "
              f"Adv-Trained={adv_trained_acc:.4f}, "
              f"Improvement={improvement:+.2f}%")
    
    # Plot comparison
    plt.figure(figsize=(10, 6))
    plt.plot(epsilons, baseline_accs, 'b-', marker='o', linewidth=2, 
            markersize=8, label='Baseline Model')
    plt.plot(epsilons, adv_trained_accs, 'r-', marker='s', linewidth=2, 
            markersize=8, label='Adversarially Trained Model')
    plt.xlabel('Perturbation Budget (ε)', fontsize=12, fontweight='bold')
    plt.ylabel('Robust Accuracy', fontsize=12, fontweight='bold')
    plt.title('Adversarial Training: Robustness Improvement', 
             fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xlim(left=0)
    plt.ylim([0, 1])
    
    # Add improvement annotations
    for i, eps in enumerate(epsilons):
        if eps > 0:
            improvement = (adv_trained_accs[i] - baseline_accs[i]) * 100
            plt.annotate(f'+{improvement:.1f}%', 
                        xy=(eps, adv_trained_accs[i]),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=9, color='red', fontweight='bold')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved comparison plot to {save_path}")
    print("="*80)
    plt.close()
    
    return {
        'epsilon': epsilons,
        'baseline_accuracy': baseline_accs,
        'adversarial_trained_accuracy': adv_trained_accs
    }


if __name__ == '__main__':
    print("="*80)
    print("ADVERSARIAL TRAINING SCRIPT")
    print("="*80)
    
    # Load data
    print("\nLoading MNIST data...")
    train_images, train_labels, _, test_images, test_labels, _ = load_mnist_data()
    
    # Load baseline model
    print("Loading baseline model...")
    baseline_path = './models/resnet_mnist_best.pkl'
    if os.path.exists(baseline_path):
        with open(baseline_path, 'rb') as f:
            saved = pickle.load(f)
        
        # Check if this is a flattened pytree (from JAX tree_flatten)
        if isinstance(saved, dict) and 'treedef' in saved and 'arrays' in saved:
            # Unflatten the pytree
            params_baseline = jax.tree_util.tree_unflatten(saved['treedef'], saved['arrays'])
            print(f"Loaded baseline model from {baseline_path} (pytree format)")
        else:
            # Direct dictionary format
            params_baseline = saved
            print(f"Loaded baseline model from {baseline_path}")
    else:
        print("Baseline model not found! Initializing random model...")
        params_baseline = init_params(CFG.seed, CFG.input_dim, CFG.hidden_dim,
                                     CFG.num_blocks, CFG.num_classes)

    
    # Evaluate baseline
    print("\nEvaluating baseline model...")
    baseline_clean_acc = accuracy(params_baseline, test_images[:1000], test_labels[:1000])
    print(f"Baseline Clean Accuracy: {baseline_clean_acc:.4f}")
    
    # Train with adversarial training
    print("\n" + "="*80)
    print("Starting Adversarial Training")
    print("="*80)
    
    params_adv_trained, history = adversarial_training(
        params_baseline,
        train_images,
        train_labels,
        test_images,
        test_labels,
        epsilon=0.3,
        alpha=0.5,  # 50% clean, 50% adversarial
        num_epochs=10,
        batch_size=128,
        lr=0.001,
        attack_type='fgsm'
    )
    
    # Plot training history
    print("\nGenerating training curves...")
    plot_training_history(history)
    
    # Compare models
    print("\nComparing baseline vs adversarially trained model...")
    comparison_results = compare_models(params_baseline, params_adv_trained,
                                       test_images, test_labels)
    
    # Save comparison results
    comparison_path = './results/adversarial_training_comparison.json'
    with open(comparison_path, 'w') as f:
        json.dump(comparison_results, f, indent=2)
    print(f"Saved comparison results to {comparison_path}")
    
    print("\n" + "="*80)
    print("ADVERSARIAL TRAINING COMPLETE!")
    print("="*80)
    print("\nGenerated Files:")
    print("  - models/adversarial_trained_best.pkl")
    print("  - models/adversarial_trained_final.pkl")
    print("  - models/adversarial_training_history.json")
    print("  - results/adversarial_training_curves.png")
    print("  - results/adversarial_training_comparison.png")
    print("  - results/adversarial_training_comparison.json")
    print("="*80)
