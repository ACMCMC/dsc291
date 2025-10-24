"""
Randomized Smoothing Defense Implementation.

This module implements randomized smoothing for certified robustness.
No retraining is required - smoothing is applied at prediction time.

Reference: Cohen et al. (2019) - Certified Adversarial Robustness via Randomized Smoothing
"""

import jax.numpy as jnp
from jax import random
import numpy as np
from tqdm import tqdm

from load_model import batched_logits, softmax, CFG


def smooth_predict(params, x, sigma, n_samples, random_key):
    """
    Make a smoothed prediction by averaging over Gaussian noise.
    
    The smoothed classifier predicts:
        g(x) = argmax_c P(f(x + ε) = c)
    where ε ~ N(0, σ²I)
    
    Args:
        params: Model parameters
        x: Input image (784,)
        sigma: Standard deviation of Gaussian noise
        n_samples: Number of Monte Carlo samples
        random_key: JAX random key
    
    Returns:
        pred_class: Predicted class
        class_probs: Probability distribution over classes (10,)
    """
    x = jnp.array(x)
    
    # Generate noise samples
    keys = random.split(random_key, n_samples)
    noise_samples = random.normal(keys[0], shape=(n_samples, x.shape[0])) * sigma
    
    # Add noise to input
    x_noisy = x[jnp.newaxis, :] + noise_samples  # (n_samples, 784)
    
    # Clip to valid range
    x_noisy = jnp.clip(x_noisy, 0.0, 1.0)
    
    # Get predictions for all noisy samples
    logits = batched_logits(params, x_noisy)  # (n_samples, 10)
    preds = jnp.argmax(logits, axis=1)  # (n_samples,)
    
    # Compute class probabilities by counting votes
    class_counts = jnp.array([jnp.sum(preds == c) for c in range(CFG.num_classes)])
    class_probs = class_counts / n_samples
    
    pred_class = int(jnp.argmax(class_probs))
    
    return pred_class, class_probs


def smooth_predict_batch(params, x_batch, sigma, n_samples, random_key):
    """
    Make smoothed predictions for a batch of inputs.
    
    Args:
        params: Model parameters
        x_batch: Input batch (B, 784)
        sigma: Noise standard deviation
        n_samples: Number of Monte Carlo samples per input
        random_key: JAX random key
    
    Returns:
        predictions: Predicted classes (B,)
        confidences: Confidence of predictions (B,)
    """
    batch_size = x_batch.shape[0]
    predictions = []
    confidences = []
    
    keys = random.split(random_key, batch_size)
    
    for i in range(batch_size):
        pred_class, class_probs = smooth_predict(params, x_batch[i], sigma, 
                                                 n_samples, keys[i])
        predictions.append(pred_class)
        confidences.append(float(class_probs[pred_class]))
    
    return jnp.array(predictions), jnp.array(confidences)


def evaluate_smoothed_accuracy(params, x_test, y_test_int, sigma, n_samples, 
                               random_key, batch_size=100, verbose=True):
    """
    Evaluate accuracy of smoothed classifier on test set.
    
    Args:
        params: Model parameters
        x_test: Test images (N, 784)
        y_test_int: Test labels as integers (N,)
        sigma: Noise standard deviation
        n_samples: Number of Monte Carlo samples
        random_key: JAX random key
        batch_size: Batch size for evaluation
        verbose: Whether to show progress
    
    Returns:
        accuracy: Test accuracy of smoothed classifier
    """
    n_test = x_test.shape[0]
    n_correct = 0
    
    iterator = range(0, n_test, batch_size)
    if verbose:
        iterator = tqdm(iterator, desc=f"Evaluating σ={sigma:.3f}")
    
    for start in iterator:
        end = min(start + batch_size, n_test)
        x_batch = x_test[start:end]
        y_batch = y_test_int[start:end]
        
        key = random.split(random_key, 1)[0]
        random_key = key
        
        predictions, _ = smooth_predict_batch(params, x_batch, sigma, 
                                              n_samples, key)
        
        n_correct += int(jnp.sum(predictions == y_batch))
    
    accuracy = n_correct / n_test
    return accuracy


def evaluate_smoothed_robustness(params, x_test, y_test, y_test_int, 
                                sigma, n_samples, epsilon, attack_fn,
                                random_key, n_eval=1000, verbose=True, **attack_kwargs):
    """
    Evaluate adversarial robustness of smoothed classifier.
    
    Args:
        params: Model parameters
        x_test: Test images (N, 784)
        y_test: Test labels one-hot (N, 10)
        y_test_int: Test labels as integers (N,)
        sigma: Noise standard deviation
        n_samples: Number of Monte Carlo samples
        epsilon: Attack perturbation budget
        attack_fn: Attack function (fgsm_attack or pgd_attack)
        random_key: JAX random key
        n_eval: Number of examples to evaluate
        verbose: Whether to show progress
        **attack_kwargs: Additional arguments for attack function
    
    Returns:
        clean_acc: Accuracy on clean examples
        adv_acc: Accuracy on adversarial examples
    """
    # Limit evaluation size
    x_eval = x_test[:n_eval]
    y_eval = y_test[:n_eval]
    y_eval_int = y_test_int[:n_eval]
    
    if verbose:
        print(f"Evaluating robustness: σ={sigma:.3f}, ε={epsilon:.2f}, n={n_eval}")
    
    # Evaluate on clean examples
    key1, key2 = random.split(random_key)
    clean_preds, _ = [], []
    
    iterator = range(n_eval)
    if verbose:
        iterator = tqdm(iterator, desc="Clean examples")
    
    for i in iterator:
        key = random.split(key1, n_eval)[i]
        pred, probs = smooth_predict(params, x_eval[i], sigma, n_samples, key)
        clean_preds.append(pred)
    
    clean_preds = jnp.array(clean_preds)
    clean_acc = float(jnp.mean(clean_preds == y_eval_int))
    
    # Generate adversarial examples
    if verbose:
        print("Generating adversarial examples...")
    
    x_adv_list = []
    for i in range(n_eval):
        if 'random_key' in attack_kwargs:
            attack_kwargs['random_key'] = random.split(key2, n_eval)[i]
        x_adv = attack_fn(params, x_eval[i], y_eval[i], epsilon, **attack_kwargs)
        x_adv_list.append(x_adv)
    
    x_adv_eval = jnp.stack(x_adv_list)
    
    # Evaluate on adversarial examples
    adv_preds = []
    
    iterator = range(n_eval)
    if verbose:
        iterator = tqdm(iterator, desc="Adversarial examples")
    
    for i in iterator:
        key = random.split(key2, n_eval)[i]
        pred, probs = smooth_predict(params, x_adv_eval[i], sigma, n_samples, key)
        adv_preds.append(pred)
    
    adv_preds = jnp.array(adv_preds)
    adv_acc = float(jnp.mean(adv_preds == y_eval_int))
    
    return clean_acc, adv_acc


def test_randomized_smoothing():
    """Test randomized smoothing implementation."""
    from load_model import load_mnist_data, load_trained_model, accuracy
    
    print("Loading data and model...")
    _, _, _, test_images, test_labels, test_labels_int = load_mnist_data()
    params = load_trained_model()
    
    # Test on small subset
    n_test = 100
    x_test = test_images[:n_test]
    y_test_int = test_labels_int[:n_test]
    
    print("\n" + "="*70)
    print("Testing Randomized Smoothing")
    print("="*70)
    
    # Baseline: clean accuracy without smoothing
    y_test = np.eye(CFG.num_classes)[y_test_int]
    clean_acc_baseline = accuracy(params, x_test, y_test)
    print(f"Baseline clean accuracy (no smoothing): {clean_acc_baseline:.4f}")
    
    # Test different sigma values
    sigmas = [0.0, 0.12, 0.25, 0.50, 1.0]
    n_samples = 100
    
    print(f"\nTesting smoothing with {n_samples} samples:")
    print("-" * 70)
    
    for sigma in sigmas:
        key = random.PRNGKey(42)
        
        if sigma == 0.0:
            # No smoothing
            acc = clean_acc_baseline
        else:
            acc = evaluate_smoothed_accuracy(params, x_test, y_test_int, 
                                            sigma, n_samples, key, 
                                            batch_size=20, verbose=False)
        
        print(f"σ = {sigma:.2f}: Accuracy = {acc:.4f}")
    
    print("-" * 70)
    print("Randomized smoothing test completed!")


if __name__ == '__main__':
    test_randomized_smoothing()
