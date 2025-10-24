"""
Fast Gradient Sign Method (FGSM) Attack Implementation.

This module implements the FGSM attack from scratch using JAX autograd.
No off-the-shelf attack libraries are used.

Reference: Goodfellow et al. (2015) - Explaining and Harnessing Adversarial Examples
"""

import jax.numpy as jnp
from jax import grad
import numpy as np
from load_model import batched_logits, log_softmax, CFG


def fgsm_attack(params, x, y, epsilon):
    """
    Generate adversarial example using Fast Gradient Sign Method.
    
    The FGSM attack perturbs the input in the direction of the gradient sign:
        x_adv = x + epsilon * sign(∇_x L(θ, x, y))
    
    Args:
        params: Model parameters
        x: Input image (784,) or batch (B, 784)
        y: True label one-hot (10,) or batch (B, 10)
        epsilon: Perturbation magnitude (ℓ∞ bound)
    
    Returns:
        x_adv: Adversarial example with same shape as x
    """
    # Ensure inputs are JAX arrays
    x = jnp.array(x)
    y = jnp.array(y)
    
    # Define loss function for gradient computation
    def loss_single(x_input):
        """Loss for single example."""
        # Reshape if needed
        if x_input.ndim == 1:
            x_batch = x_input[jnp.newaxis, :]  # (1, 784)
            y_batch = y[jnp.newaxis, :]  # (1, 10)
        else:
            x_batch = x_input
            y_batch = y
        
        # Compute logits and loss
        logits = batched_logits(params, x_batch)
        ls = log_softmax(logits)
        loss = -jnp.sum(ls * y_batch)  # Cross-entropy loss
        return loss
    
    # Compute gradient of loss w.r.t. input
    grad_fn = grad(loss_single)
    gradient = grad_fn(x)
    
    # FGSM: perturb in direction of gradient sign
    perturbation = epsilon * jnp.sign(gradient)
    x_adv = x + perturbation
    
    # Clip to valid pixel range [0, 1]
    x_adv = jnp.clip(x_adv, 0.0, 1.0)
    
    return x_adv


def fgsm_attack_batch(params, x_batch, y_batch, epsilon):
    """
    Generate adversarial examples for a batch using FGSM.
    
    Args:
        params: Model parameters
        x_batch: Input batch (B, 784)
        y_batch: Label batch one-hot (B, 10)
        epsilon: Perturbation magnitude
    
    Returns:
        x_adv_batch: Adversarial batch (B, 784)
    """
    x_batch = jnp.array(x_batch)
    y_batch = jnp.array(y_batch)
    
    # Define batch loss function
    def batch_loss(x_input):
        """Loss for entire batch."""
        logits = batched_logits(params, x_input)
        ls = log_softmax(logits)
        loss = -jnp.mean(jnp.sum(ls * y_batch, axis=1))
        return loss
    
    # Compute gradient
    grad_fn = grad(batch_loss)
    gradient = grad_fn(x_batch)
    
    # FGSM attack
    perturbation = epsilon * jnp.sign(gradient)
    x_adv_batch = x_batch + perturbation
    
    # Clip to valid range
    x_adv_batch = jnp.clip(x_adv_batch, 0.0, 1.0)
    
    return x_adv_batch


def compute_perturbation_stats(x_original, x_adv):
    """
    Compute statistics of the adversarial perturbation.
    
    Args:
        x_original: Original input (784,) or (B, 784)
        x_adv: Adversarial example (same shape)
    
    Returns:
        dict: Statistics including L0, L2, L∞ norms
    """
    perturbation = x_adv - x_original
    
    # L∞ norm (maximum absolute perturbation)
    l_inf = float(jnp.max(jnp.abs(perturbation)))
    
    # L2 norm
    l2 = float(jnp.sqrt(jnp.sum(perturbation ** 2)))
    
    # L0 norm (number of perturbed pixels)
    l0 = float(jnp.sum(jnp.abs(perturbation) > 1e-6))
    
    # Mean and std of perturbation
    mean_pert = float(jnp.mean(jnp.abs(perturbation)))
    std_pert = float(jnp.std(perturbation))
    
    return {
        'l_inf': l_inf,
        'l2': l2,
        'l0': l0,
        'mean_abs': mean_pert,
        'std': std_pert
    }


def test_fgsm_attack():
    """Test FGSM attack implementation."""
    from load_model import load_mnist_data, load_trained_model, accuracy
    
    print("Loading data and model...")
    _, _, _, test_images, test_labels, test_labels_int = load_mnist_data()
    params = load_trained_model()
    
    # Test on a few examples
    n_test = 100
    x_test = test_images[:n_test]
    y_test = test_labels[:n_test]
    
    print("\nTesting FGSM with different epsilon values:")
    print("-" * 60)
    
    # Clean accuracy
    clean_acc = accuracy(params, x_test, y_test)
    print(f"Clean accuracy: {clean_acc:.4f}")
    
    epsilons = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
    
    for eps in epsilons:
        # Generate adversarial examples
        x_adv = fgsm_attack_batch(params, x_test, y_test, eps)
        
        # Compute accuracy on adversarial examples
        adv_acc = accuracy(params, x_adv, y_test)
        
        # Compute perturbation statistics
        if eps > 0:
            stats = compute_perturbation_stats(x_test, x_adv)
            print(f"ε={eps:.2f}: Adv Acc={adv_acc:.4f}, "
                  f"L∞={stats['l_inf']:.4f}, L2={stats['l2']:.2f}")
        else:
            print(f"ε={eps:.2f}: Adv Acc={adv_acc:.4f} (clean)")
    
    print("-" * 60)
    print("FGSM attack test completed!")


if __name__ == '__main__':
    test_fgsm_attack()
