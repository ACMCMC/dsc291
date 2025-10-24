"""
Projected Gradient Descent (PGD) Attack Implementation.

This module implements the PGD attack from scratch using JAX autograd.
No off-the-shelf attack libraries or optimizers are used.

Reference: Madry et al. (2018) - Towards Deep Learning Models Resistant to Adversarial Attacks
"""

import jax.numpy as jnp
from jax import grad
import numpy as np
from load_model import batched_logits, log_softmax, CFG


def project_linf_ball(x, x_center, epsilon):
    """
    Project x onto the L∞ ball centered at x_center with radius epsilon.
    
    Args:
        x: Point to project
        x_center: Center of the ball
        epsilon: Radius of the L∞ ball
    
    Returns:
        x_proj: Projected point
    """
    # Compute perturbation
    perturbation = x - x_center
    
    # Clip perturbation to [-epsilon, epsilon]
    perturbation_clipped = jnp.clip(perturbation, -epsilon, epsilon)
    
    # Project back to original location plus clipped perturbation
    x_proj = x_center + perturbation_clipped
    
    # Ensure valid pixel range [0, 1]
    x_proj = jnp.clip(x_proj, 0.0, 1.0)
    
    return x_proj


def pgd_attack(params, x, y, epsilon, alpha, num_iter, random_start=True, random_key=None):
    """
    Generate adversarial example using Projected Gradient Descent.
    
    PGD is an iterative attack that:
    1. Optionally starts from a random point in the L∞ ball
    2. Takes gradient steps to increase loss
    3. Projects back to the L∞ ball after each step
    
    Args:
        params: Model parameters
        x: Input image (784,) or batch (B, 784)
        y: True label one-hot (10,) or batch (B, 10)
        epsilon: L∞ bound for perturbation
        alpha: Step size for each iteration
        num_iter: Number of iterations
        random_start: Whether to start from random point in L∞ ball
        random_key: JAX random key for random initialization
    
    Returns:
        x_adv: Adversarial example with same shape as x
    """
    from jax import random
    
    # Ensure inputs are JAX arrays
    x = jnp.array(x)
    y = jnp.array(y)
    x_original = x.copy()
    
    # Random initialization within L∞ ball
    if random_start:
        if random_key is None:
            random_key = random.PRNGKey(42)
        
        # Sample uniform perturbation in [-epsilon, epsilon]
        perturbation = random.uniform(random_key, shape=x.shape, 
                                     minval=-epsilon, maxval=epsilon)
        x_adv = x + perturbation
        x_adv = jnp.clip(x_adv, 0.0, 1.0)
    else:
        x_adv = x.copy()
    
    # Define loss function for gradient computation
    def loss_fn(x_input):
        """Loss for computing adversarial gradient."""
        # Handle both single example and batch
        if x_input.ndim == 1:
            x_batch = x_input[jnp.newaxis, :]
            y_batch = y[jnp.newaxis, :]
        else:
            x_batch = x_input
            y_batch = y
        
        logits = batched_logits(params, x_batch)
        ls = log_softmax(logits)
        
        if x_input.ndim == 1:
            loss = -jnp.sum(ls * y_batch)
        else:
            loss = -jnp.mean(jnp.sum(ls * y_batch, axis=1))
        
        return loss
    
    # Iterative PGD steps
    grad_fn = grad(loss_fn)
    
    for i in range(num_iter):
        # Compute gradient
        gradient = grad_fn(x_adv)
        
        # Take step in direction of gradient (to maximize loss)
        x_adv = x_adv + alpha * jnp.sign(gradient)
        
        # Project back to L∞ ball around original input
        x_adv = project_linf_ball(x_adv, x_original, epsilon)
    
    return x_adv


def pgd_attack_batch(params, x_batch, y_batch, epsilon, alpha, num_iter, 
                     random_start=True, random_key=None):
    """
    Generate adversarial examples for a batch using PGD.
    
    Args:
        params: Model parameters
        x_batch: Input batch (B, 784)
        y_batch: Label batch one-hot (B, 10)
        epsilon: L∞ bound
        alpha: Step size
        num_iter: Number of iterations
        random_start: Whether to use random initialization
        random_key: JAX random key
    
    Returns:
        x_adv_batch: Adversarial batch (B, 784)
    """
    from jax import random
    
    x_batch = jnp.array(x_batch)
    y_batch = jnp.array(y_batch)
    x_original = x_batch.copy()
    
    # Random initialization
    if random_start:
        if random_key is None:
            random_key = random.PRNGKey(42)
        
        perturbation = random.uniform(random_key, shape=x_batch.shape,
                                     minval=-epsilon, maxval=epsilon)
        x_adv_batch = x_batch + perturbation
        x_adv_batch = jnp.clip(x_adv_batch, 0.0, 1.0)
    else:
        x_adv_batch = x_batch.copy()
    
    # Define batch loss
    def batch_loss(x_input):
        logits = batched_logits(params, x_input)
        ls = log_softmax(logits)
        loss = -jnp.mean(jnp.sum(ls * y_batch, axis=1))
        return loss
    
    grad_fn = grad(batch_loss)
    
    # Iterative PGD
    for i in range(num_iter):
        gradient = grad_fn(x_adv_batch)
        x_adv_batch = x_adv_batch + alpha * jnp.sign(gradient)
        x_adv_batch = project_linf_ball(x_adv_batch, x_original, epsilon)
    
    return x_adv_batch


def test_pgd_attack():
    """Test PGD attack implementation."""
    from load_model import load_mnist_data, load_trained_model, accuracy
    from jax import random
    
    print("Loading data and model...")
    _, _, _, test_images, test_labels, test_labels_int = load_mnist_data()
    params = load_trained_model()
    
    # Test on a few examples
    n_test = 100
    x_test = test_images[:n_test]
    y_test = test_labels[:n_test]
    
    print("\nTesting PGD attack:")
    print("-" * 70)
    
    # Clean accuracy
    clean_acc = accuracy(params, x_test, y_test)
    print(f"Clean accuracy: {clean_acc:.4f}")
    
    # PGD parameters
    epsilon = 0.3
    num_iter = 40
    
    # Test different step sizes
    alphas = [0.01, 0.02, 0.05]
    
    for alpha in alphas:
        key = random.PRNGKey(42)
        x_adv = pgd_attack_batch(params, x_test, y_test, epsilon, alpha, 
                                num_iter, random_start=True, random_key=key)
        
        adv_acc = accuracy(params, x_adv, y_test)
        
        # Check perturbation constraint
        max_pert = float(jnp.max(jnp.abs(x_adv - x_test)))
        
        print(f"PGD (ε={epsilon}, α={alpha}, iter={num_iter}): "
              f"Adv Acc={adv_acc:.4f}, Max Pert={max_pert:.4f}")
    
    print("-" * 70)
    
    # Compare with FGSM
    print("\nComparing PGD vs FGSM (ε=0.3):")
    from fgsm_attack import fgsm_attack_batch
    
    x_adv_fgsm = fgsm_attack_batch(params, x_test, y_test, epsilon)
    fgsm_acc = accuracy(params, x_adv_fgsm, y_test)
    
    key = random.PRNGKey(42)
    x_adv_pgd = pgd_attack_batch(params, x_test, y_test, epsilon, 0.01, 
                                40, random_start=True, random_key=key)
    pgd_acc = accuracy(params, x_adv_pgd, y_test)
    
    print(f"FGSM accuracy: {fgsm_acc:.4f}")
    print(f"PGD accuracy:  {pgd_acc:.4f}")
    print(f"PGD is {'stronger' if pgd_acc < fgsm_acc else 'weaker'} than FGSM")
    
    print("-" * 70)
    print("PGD attack test completed!")


if __name__ == '__main__':
    test_pgd_attack()
