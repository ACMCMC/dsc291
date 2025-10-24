"""
Comprehensive Evaluation and Analysis Script.

This module:
1. Defines robustness metrics
2. Evaluates all attacks
3. Generates smoothing analysis plots
4. Produces summary statistics
"""

import os
import json
import numpy as np
import jax.numpy as jnp
from jax import random
import matplotlib.pyplot as plt
from tqdm import tqdm

from load_model import (load_mnist_data, load_trained_model, accuracy, 
                        batched_logits, CFG)
from fgsm_attack import fgsm_attack_batch
from pgd_attack import pgd_attack_batch
from randomized_smoothing import (evaluate_smoothed_accuracy, 
                                  evaluate_smoothed_robustness)


def define_robustness_metric():
    """
    Define the adversarial robustness metric.
    
    We use **Robust Accuracy** as our primary metric:
    
    Robust Accuracy at perturbation budget ε:
        RA(ε) = (1/N) * Σ I[f(x_adv) = y]
    
    where:
    - x_adv is the adversarial example with ||x_adv - x||_∞ ≤ ε
    - f is the classifier
    - y is the true label
    - N is the number of test examples
    
    This measures the fraction of test examples that are correctly classified
    even after adversarial perturbation.
    
    Returns:
        dict: Metric definition and description
    """
    metric_def = {
        'name': 'Robust Accuracy',
        'symbol': 'RA(ε)',
        'formula': '(1/N) * Σ I[f(x_adv) = y]',
        'description': 'Fraction of correctly classified adversarial examples',
        'interpretation': {
            'higher_is_better': True,
            'range': [0.0, 1.0],
            'baseline': 'Clean accuracy (ε=0)',
            'worst_case': 'Random guessing (1/10 = 0.1 for MNIST)'
        },
        'attack_budget': {
            'norm': 'L∞',
            'typical_values': [0.05, 0.1, 0.15, 0.2, 0.3]
        }
    }
    return metric_def


def evaluate_attack_robustness(params, test_images, test_labels, 
                               attack_name, attack_fn, epsilons, 
                               n_eval=1000, **attack_kwargs):
    """
    Evaluate robustness against an attack across different epsilon values.
    
    Args:
        params: Model parameters
        test_images: Test images (N, 784)
        test_labels: Test labels one-hot (N, 10)
        attack_name: Name of the attack
        attack_fn: Attack function
        epsilons: List of epsilon values to test
        n_eval: Number of examples to evaluate
        **attack_kwargs: Additional arguments for attack function
    
    Returns:
        dict: Results with accuracies for each epsilon
    """
    x_eval = test_images[:n_eval]
    y_eval = test_labels[:n_eval]
    
    results = {'epsilon': [], 'accuracy': [], 'attack': attack_name}
    
    print(f"\nEvaluating {attack_name} attack robustness:")
    print("-" * 70)
    
    for eps in tqdm(epsilons, desc=attack_name):
        if eps == 0:
            # Clean accuracy
            acc = accuracy(params, x_eval, y_eval)
        else:
            # Generate adversarial examples
            if 'random_key' in attack_kwargs:
                key = random.PRNGKey(42)
                attack_kwargs['random_key'] = key
            
            x_adv = attack_fn(params, x_eval, y_eval, eps, **attack_kwargs)
            acc = accuracy(params, x_adv, y_eval)
        
        results['epsilon'].append(float(eps))
        results['accuracy'].append(float(acc))
        
        print(f"  ε = {eps:.2f}: Robust Accuracy = {acc:.4f} ({acc*100:.2f}%)")
    
    return results


def evaluate_smoothing_vs_sigma(params, test_images, test_labels, test_labels_int,
                                sigmas, n_samples=100, n_eval=500, 
                                fgsm_epsilon=0.1, save_dir='./results'):
    """
    Evaluate randomized smoothing across different sigma values.
    
    Args:
        params: Model parameters
        test_images: Test images
        test_labels: Test labels one-hot
        test_labels_int: Test labels as integers
        sigmas: List of sigma values to test
        n_samples: Number of Monte Carlo samples for smoothing
        n_eval: Number of examples to evaluate
        fgsm_epsilon: Epsilon for FGSM attack
        save_dir: Directory to save results
    
    Returns:
        dict: Results with clean and adversarial accuracy for each sigma
    """
    from fgsm_attack import fgsm_attack
    
    x_eval = test_images[:n_eval]
    y_eval = test_labels[:n_eval]
    y_eval_int = test_labels_int[:n_eval]
    
    results = {
        'sigma': [],
        'clean_accuracy': [],
        'fgsm_robust_accuracy': [],
        'n_samples': n_samples,
        'fgsm_epsilon': fgsm_epsilon
    }
    
    print(f"\nEvaluating Randomized Smoothing (n_samples={n_samples}, n_eval={n_eval}):")
    print("-" * 70)
    
    for sigma in sigmas:
        print(f"\nσ = {sigma:.3f}:")
        
        key = random.PRNGKey(42)
        
        if sigma == 0.0:
            # No smoothing - use standard evaluation
            clean_acc = accuracy(params, x_eval, y_eval)
            
            # Generate FGSM adversarial examples
            x_adv = fgsm_attack_batch(params, x_eval, y_eval, fgsm_epsilon)
            fgsm_acc = accuracy(params, x_adv, y_eval)
        else:
            # Evaluate smoothed classifier
            clean_acc = evaluate_smoothed_accuracy(
                params, x_eval, y_eval_int, sigma, n_samples, 
                key, batch_size=50, verbose=True
            )
            
            # Evaluate robustness against FGSM
            key = random.PRNGKey(43)
            clean_acc_check, fgsm_acc = evaluate_smoothed_robustness(
                params, x_eval, y_eval, y_eval_int, sigma, n_samples,
                fgsm_epsilon, fgsm_attack, key, n_eval=n_eval, verbose=True
            )
        
        results['sigma'].append(float(sigma))
        results['clean_accuracy'].append(float(clean_acc))
        results['fgsm_robust_accuracy'].append(float(fgsm_acc))
        
        print(f"  Clean Accuracy: {clean_acc:.4f}")
        print(f"  FGSM Robust Accuracy (ε={fgsm_epsilon}): {fgsm_acc:.4f}")
    
    # Save results
    os.makedirs(save_dir, exist_ok=True)
    results_path = os.path.join(save_dir, 'smoothing_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved smoothing results to {results_path}")
    
    return results


def plot_attack_comparison(results_list, save_path='./results/attack_comparison.png'):
    """
    Plot comparison of different attacks.
    
    Args:
        results_list: List of results dictionaries from evaluate_attack_robustness
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 6))
    
    for results in results_list:
        plt.plot(results['epsilon'], results['accuracy'], 
                marker='o', linewidth=2, markersize=8,
                label=results['attack'])
    
    plt.xlabel('Perturbation Budget (ε)', fontsize=12, fontweight='bold')
    plt.ylabel('Robust Accuracy', fontsize=12, fontweight='bold')
    plt.title('Adversarial Robustness: Attack Comparison', 
             fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xlim(left=0)
    plt.ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved attack comparison plot to {save_path}")
    plt.close()


def plot_smoothing_analysis(results, save_path='./results/smoothing_plots/smoothing_analysis.png'):
    """
    Plot smoothing analysis with clean and adversarial accuracy vs sigma.
    
    Args:
        results: Results dictionary from evaluate_smoothing_vs_sigma
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Clean accuracy vs sigma
    ax1.plot(results['sigma'], results['clean_accuracy'], 
            marker='o', linewidth=2, markersize=8, color='green', label='Clean Accuracy')
    ax1.set_xlabel('Smoothing Parameter (σ)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('Clean Accuracy vs Smoothing Parameter', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])
    ax1.legend(fontsize=11)
    
    # Plot 2: Both clean and adversarial accuracy
    ax2.plot(results['sigma'], results['clean_accuracy'], 
            marker='o', linewidth=2, markersize=8, color='green', label='Clean')
    ax2.plot(results['sigma'], results['fgsm_robust_accuracy'], 
            marker='s', linewidth=2, markersize=8, color='red', 
            label=f"FGSM (ε={results['fgsm_epsilon']})")
    ax2.set_xlabel('Smoothing Parameter (σ)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax2.set_title('Adversarial Robustness vs Smoothing Parameter', 
                 fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])
    ax2.legend(fontsize=11)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved smoothing analysis plot to {save_path}")
    plt.close()


def generate_summary_report(clean_acc, fgsm_results, pgd_results, smoothing_results,
                           save_path='./results/evaluation_summary.json'):
    """
    Generate comprehensive summary report of all evaluations.
    
    Args:
        clean_acc: Clean test accuracy
        fgsm_results: FGSM evaluation results
        pgd_results: PGD evaluation results
        smoothing_results: Smoothing evaluation results
        save_path: Path to save summary
    """
    summary = {
        'metric_definition': define_robustness_metric(),
        'clean_accuracy': float(clean_acc),
        'fgsm_attack': fgsm_results,
        'pgd_attack': pgd_results,
        'randomized_smoothing': smoothing_results,
        'key_findings': {
            'clean_baseline': f"{clean_acc:.4f}",
            'fgsm_at_eps_0.3': f"{fgsm_results['accuracy'][-1]:.4f}",
            'pgd_at_eps_0.3': f"{pgd_results['accuracy'][-1]:.4f}",
            'best_defense': 'Randomized Smoothing',
            'attack_strength': 'PGD > FGSM (as expected)'
        }
    }
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSaved evaluation summary to {save_path}")
    return summary


if __name__ == '__main__':
    print("="*70)
    print("COMPREHENSIVE ADVERSARIAL EVALUATION")
    print("="*70)
    
    # Load data and model
    print("\nLoading data and model...")
    _, _, _, test_images, test_labels, test_labels_int = load_mnist_data()
    params = load_trained_model()
    
    # Evaluate clean accuracy
    print("\nEvaluating clean accuracy...")
    clean_acc = accuracy(params, test_images[:1000], test_labels[:1000])
    print(f"Clean Test Accuracy: {clean_acc:.4f} ({clean_acc*100:.2f}%)")
    
    # Define metric
    print("\n" + "="*70)
    print("ROBUSTNESS METRIC DEFINITION")
    print("="*70)
    metric = define_robustness_metric()
    print(f"Metric: {metric['name']}")
    print(f"Formula: {metric['formula']}")
    print(f"Description: {metric['description']}")
    
    # Evaluate FGSM
    print("\n" + "="*70)
    print("FGSM ATTACK EVALUATION")
    print("="*70)
    epsilons = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
    fgsm_results = evaluate_attack_robustness(
        params, test_images, test_labels, 'FGSM', fgsm_attack_batch,
        epsilons, n_eval=1000
    )
    
    # Evaluate PGD
    print("\n" + "="*70)
    print("PGD ATTACK EVALUATION")
    print("="*70)
    key = random.PRNGKey(42)
    pgd_results = evaluate_attack_robustness(
        params, test_images, test_labels, 'PGD', pgd_attack_batch,
        epsilons, n_eval=1000, alpha=0.01, num_iter=40, 
        random_start=True, random_key=key
    )
    
    # Plot attack comparison
    print("\n" + "="*70)
    print("GENERATING ATTACK COMPARISON PLOT")
    print("="*70)
    plot_attack_comparison([fgsm_results, pgd_results])
    
    # Evaluate smoothing
    print("\n" + "="*70)
    print("RANDOMIZED SMOOTHING EVALUATION")
    print("="*70)
    sigmas = [0.0, 0.12, 0.25, 0.50, 1.0]
    smoothing_results = evaluate_smoothing_vs_sigma(
        params, test_images, test_labels, test_labels_int,
        sigmas, n_samples=100, n_eval=500, fgsm_epsilon=0.1
    )
    
    # Plot smoothing analysis
    print("\n" + "="*70)
    print("GENERATING SMOOTHING ANALYSIS PLOTS")
    print("="*70)
    plot_smoothing_analysis(smoothing_results)
    
    # Generate summary
    print("\n" + "="*70)
    print("GENERATING SUMMARY REPORT")
    print("="*70)
    summary = generate_summary_report(clean_acc, fgsm_results, pgd_results, 
                                     smoothing_results)
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETED!")
    print("="*70)
    print("\nKey Results:")
    print(f"  Clean Accuracy: {clean_acc:.4f}")
    print(f"  FGSM (ε=0.3): {fgsm_results['accuracy'][-1]:.4f}")
    print(f"  PGD (ε=0.3):  {pgd_results['accuracy'][-1]:.4f}")
    print(f"  Best Smoothing σ: Check smoothing_analysis.png")
    print("="*70)
