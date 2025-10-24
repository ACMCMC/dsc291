"""
Visualization of Adversarial Examples.

This module generates visualizations showing:
- Original images
- Adversarial perturbations with increasing epsilon
- Model predictions and confidence (softmax probabilities)
"""

import os
import numpy as np
import jax.numpy as jnp
from jax import random
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from load_model import (load_mnist_data, load_trained_model, batched_logits, 
                        softmax, CFG)
from fgsm_attack import fgsm_attack
from pgd_attack import pgd_attack


def visualize_adversarial_examples(params, x_original, y_true, 
                                   attack_fn, attack_name,
                                   epsilons=[0.0, 0.1, 0.2, 0.3],
                                   save_path=None, **attack_kwargs):
    """
    Visualize adversarial examples with increasing perturbation levels.
    
    Args:
        params: Model parameters
        x_original: Original image (784,)
        y_true: True label one-hot (10,)
        attack_fn: Attack function (fgsm_attack or pgd_attack)
        attack_name: Name of attack for title
        epsilons: List of epsilon values to try
        save_path: Path to save figure
        **attack_kwargs: Additional arguments for attack function
    """
    n_eps = len(epsilons)
    fig = plt.figure(figsize=(4 * n_eps, 8))
    gs = gridspec.GridSpec(2, n_eps, height_ratios=[3, 1])
    
    true_label = int(np.argmax(y_true))
    
    for i, eps in enumerate(epsilons):
        # Generate adversarial example
        if eps == 0:
            x_adv = x_original
        else:
            if attack_name == 'PGD' and 'random_key' in attack_kwargs:
                # Use different key for each epsilon
                key = random.split(attack_kwargs['random_key'], n_eps)[i]
                attack_kwargs['random_key'] = key
            
            x_adv = attack_fn(params, x_original, y_true, eps, **attack_kwargs)
        
        # Get predictions
        logits = batched_logits(params, x_adv[jnp.newaxis, :])
        probs = softmax(logits)[0]  # (10,)
        pred_label = int(jnp.argmax(probs))
        pred_conf = float(probs[pred_label])
        
        # Compute perturbation
        perturbation = x_adv - x_original
        pert_linf = float(jnp.max(jnp.abs(perturbation)))
        
        # Plot image
        ax_img = plt.subplot(gs[0, i])
        img = x_adv.reshape(28, 28)
        ax_img.imshow(img, cmap='gray', vmin=0, vmax=1)
        ax_img.axis('off')
        
        # Title with prediction
        color = 'green' if pred_label == true_label else 'red'
        title = f'ε = {eps:.2f}\n'
        title += f'Pred: {pred_label} ({pred_conf:.3f})\n'
        title += f'True: {true_label}'
        if eps > 0:
            title += f'\nL∞: {pert_linf:.4f}'
        ax_img.set_title(title, color=color, fontsize=10, fontweight='bold')
        
        # Plot softmax probabilities
        ax_bar = plt.subplot(gs[1, i])
        bars = ax_bar.bar(range(10), probs, color='skyblue')
        bars[pred_label].set_color('red')
        bars[true_label].set_color('green')
        ax_bar.set_xlabel('Class', fontsize=8)
        ax_bar.set_ylabel('Probability', fontsize=8)
        ax_bar.set_ylim([0, 1])
        ax_bar.set_xticks(range(10))
        ax_bar.tick_params(labelsize=8)
        ax_bar.grid(axis='y', alpha=0.3)
    
    fig.suptitle(f'{attack_name} Attack: Adversarial Examples with Increasing ε\n'
                 f'True Label: {true_label}', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    return fig


def visualize_multiple_examples(params, test_images, test_labels, test_labels_int,
                                n_examples=5, attack='fgsm', epsilon=0.3,
                                save_dir='./results/adversarial_examples'):
    """
    Generate visualizations for multiple random test examples.
    
    Args:
        params: Model parameters
        test_images: Test images (N, 784)
        test_labels: Test labels one-hot (N, 10)
        test_labels_int: Test labels as integers (N,)
        n_examples: Number of examples to visualize
        attack: 'fgsm' or 'pgd'
        epsilon: Epsilon value for attack
        save_dir: Directory to save visualizations
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Select random examples
    np.random.seed(42)
    indices = np.random.choice(len(test_images), n_examples, replace=False)
    
    print(f"\nGenerating visualizations for {n_examples} examples using {attack.upper()} attack...")
    print("-" * 70)
    
    epsilons = [0.0, 0.1, 0.2, 0.3] if epsilon == 0.3 else [0.0, epsilon/3, 2*epsilon/3, epsilon]
    
    for idx, test_idx in enumerate(indices):
        x_orig = test_images[test_idx]
        y_true = test_labels[test_idx]
        true_label = test_labels_int[test_idx]
        
        print(f"Example {idx+1}/{n_examples}: Test index {test_idx}, True label: {true_label}")
        
        if attack.lower() == 'fgsm':
            from fgsm_attack import fgsm_attack
            save_path = os.path.join(save_dir, f'fgsm_example_{idx+1}_label_{true_label}.png')
            visualize_adversarial_examples(
                params, x_orig, y_true, fgsm_attack, 'FGSM',
                epsilons=epsilons, save_path=save_path
            )
        else:  # pgd
            from pgd_attack import pgd_attack
            key = random.PRNGKey(42 + idx)
            save_path = os.path.join(save_dir, f'pgd_example_{idx+1}_label_{true_label}.png')
            visualize_adversarial_examples(
                params, x_orig, y_true, pgd_attack, 'PGD',
                epsilons=epsilons, save_path=save_path,
                alpha=0.01, num_iter=40, random_start=True, random_key=key
            )
        
        plt.close()
    
    print("-" * 70)
    print(f"All visualizations saved to {save_dir}")


def visualize_perturbations(params, x_original, y_true, epsilon=0.3,
                           save_path=None):
    """
    Visualize the actual perturbations added by different attacks.
    
    Args:
        params: Model parameters
        x_original: Original image (784,)
        y_true: True label one-hot (10,)
        epsilon: Perturbation budget
        save_path: Path to save figure
    """
    from fgsm_attack import fgsm_attack
    from pgd_attack import pgd_attack
    
    # Generate adversarial examples
    x_fgsm = fgsm_attack(params, x_original, y_true, epsilon)
    
    key = random.PRNGKey(42)
    x_pgd = pgd_attack(params, x_original, y_true, epsilon, 
                      alpha=0.01, num_iter=40, random_start=True, random_key=key)
    
    # Compute perturbations
    pert_fgsm = x_fgsm - x_original
    pert_pgd = x_pgd - x_original
    
    # Compute statistics
    fgsm_linf = float(jnp.max(jnp.abs(pert_fgsm)))
    pgd_linf = float(jnp.max(jnp.abs(pert_pgd)))
    fgsm_l2 = float(jnp.sqrt(jnp.sum(pert_fgsm ** 2)))
    pgd_l2 = float(jnp.sqrt(jnp.sum(pert_pgd ** 2)))
    
    # Visualize
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    
    # Original image
    axes[0, 0].imshow(x_original.reshape(28, 28), cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Original Image', fontweight='bold')
    axes[0, 0].axis('off')
    
    # FGSM adversarial
    axes[0, 1].imshow(x_fgsm.reshape(28, 28), cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title(f'FGSM Adversarial\nL∞={fgsm_linf:.4f}, L2={fgsm_l2:.2f}', 
                        fontweight='bold')
    axes[0, 1].axis('off')
    
    # PGD adversarial
    axes[0, 2].imshow(x_pgd.reshape(28, 28), cmap='gray', vmin=0, vmax=1)
    axes[0, 2].set_title(f'PGD Adversarial\nL∞={pgd_linf:.4f}, L2={pgd_l2:.2f}', 
                        fontweight='bold')
    axes[0, 2].axis('off')
    
    # Perturbations (amplified for visibility)
    vmax = max(float(jnp.max(jnp.abs(pert_fgsm))), float(jnp.max(jnp.abs(pert_pgd))))
    
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(pert_fgsm.reshape(28, 28), cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    axes[1, 1].set_title('FGSM Perturbation', fontweight='bold')
    axes[1, 1].axis('off')
    
    im = axes[1, 2].imshow(pert_pgd.reshape(28, 28), cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    axes[1, 2].set_title('PGD Perturbation', fontweight='bold')
    axes[1, 2].axis('off')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=axes[1, :], orientation='horizontal', 
                       pad=0.05, fraction=0.05)
    cbar.set_label('Perturbation Value', fontsize=10)
    
    fig.suptitle(f'Adversarial Perturbations (ε = {epsilon})', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved perturbation visualization to {save_path}")
    
    return fig


if __name__ == '__main__':
    print("Loading data and model...")
    _, _, _, test_images, test_labels, test_labels_int = load_mnist_data()
    params = load_trained_model()
    
    # Generate visualizations for FGSM
    print("\n" + "="*70)
    print("FGSM Attack Visualizations")
    print("="*70)
    visualize_multiple_examples(params, test_images, test_labels, test_labels_int,
                                n_examples=5, attack='fgsm', epsilon=0.3)
    
    # Generate visualizations for PGD
    print("\n" + "="*70)
    print("PGD Attack Visualizations")
    print("="*70)
    visualize_multiple_examples(params, test_images, test_labels, test_labels_int,
                                n_examples=5, attack='pgd', epsilon=0.3)
    
    # Compare perturbations
    print("\n" + "="*70)
    print("Perturbation Comparison")
    print("="*70)
    idx = 42
    save_path = './results/adversarial_examples/perturbation_comparison.png'
    visualize_perturbations(params, test_images[idx], test_labels[idx], 
                           epsilon=0.3, save_path=save_path)
    plt.close()
    
    print("\n" + "="*70)
    print("All visualizations completed!")
    print("="*70)
