"""
Evaluate and visualize DDPM, KDE, and GMM models.
Generate comparison plots and compute metrics.
"""
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
import json
from scipy import stats
from sklearn.metrics import mean_squared_error

from ddpm_model import create_ddpm_1d, create_ddpm_2d
from baseline_models import KDEBaseline, GMMBaseline, load_data
from generate_data import gaussian_pdf, gaussian_pdf_2d


def load_ddpm_model(checkpoint_path, data_type='1d', device='cpu'):
    """Load trained DDPM model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']

    if data_type == '1d':
        model = create_ddpm_1d(
            hidden_dim=config['hidden_dim'],
            time_emb_dim=config['time_emb_dim'],
            num_timesteps=config['num_timesteps']
        )
    else:
        model = create_ddpm_2d(
            hidden_dim=config['hidden_dim'],
            time_emb_dim=config['time_emb_dim'],
            num_timesteps=config['num_timesteps']
        )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"✓ Loaded DDPM model from {checkpoint_path}")
    print(f"  Epoch: {checkpoint['epoch']}, Test Loss: {checkpoint['test_loss']:.6f}")

    return model


def compute_l2_distance(samples1, samples2):
    """
    Compute L2 distance between two sample distributions
    (using histogram/KDE approximation)
    """
    # Create histograms
    if samples1.shape[1] == 1:  # 1D
        bins = 50
        range_min = min(samples1.min(), samples2.min()) - 1
        range_max = max(samples1.max(), samples2.max()) + 1

        hist1, edges = np.histogram(samples1, bins=bins,
                                    range=(range_min, range_max), density=True)
        hist2, _ = np.histogram(samples2, bins=bins,
                                range=(range_min, range_max), density=True)

        # L2 distance
        bin_width = (range_max - range_min) / bins
        l2_dist = np.sqrt(np.sum((hist1 - hist2) ** 2) * bin_width)

    else:  # 2D
        bins = 30
        range_x = [[min(samples1[:, 0].min(), samples2[:, 0].min()) - 1,
                   max(samples1[:, 0].max(), samples2[:, 0].max()) + 1],
                  [min(samples1[:, 1].min(), samples2[:, 1].min()) - 1,
                   max(samples1[:, 1].max(), samples2[:, 1].max()) + 1]]

        hist1, xedges, yedges = np.histogram2d(
            samples1[:, 0], samples1[:, 1], bins=bins, range=range_x, density=True)
        hist2, _, _ = np.histogram2d(
            samples2[:, 0], samples2[:, 1], bins=bins, range=range_x, density=True)

        # L2 distance
        bin_area = (xedges[1] - xedges[0]) * (yedges[1] - yedges[0])
        l2_dist = np.sqrt(np.sum((hist1 - hist2) ** 2) * bin_area)

    return l2_dist


def visualize_1d_comparison(true_data, ddpm_samples, kde_samples, gmm_samples,
                            true_params, save_path):
    """Visualize 1D distribution comparison"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # True data
    ax = axes[0, 0]
    ax.hist(true_data[:, 0], bins=40, density=True, alpha=0.6, label='True Data')

    # Plot true PDF
    weights, means, stds = true_params
    x = np.linspace(true_data.min() - 1, true_data.max() + 1, 1000)
    pdf = np.zeros_like(x)
    for w, m, s in zip(weights, means, stds):
        pdf += w * gaussian_pdf(x, m, s)
    ax.plot(x, pdf, 'k-', linewidth=2, label='True PDF')
    ax.set_title('True Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel('x')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # DDPM samples
    ax = axes[0, 1]
    ax.hist(ddpm_samples[:, 0], bins=40, density=True, alpha=0.6, color='C1',
           label='DDPM Samples')
    ax.plot(x, pdf, 'k-', linewidth=2, alpha=0.3, label='True PDF')
    ax.set_title('DDPM Model', fontsize=12, fontweight='bold')
    ax.set_xlabel('x')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # KDE samples
    ax = axes[1, 0]
    ax.hist(kde_samples[:, 0], bins=40, density=True, alpha=0.6, color='C2',
           label='KDE Samples')
    ax.plot(x, pdf, 'k-', linewidth=2, alpha=0.3, label='True PDF')
    ax.set_title('KDE Model', fontsize=12, fontweight='bold')
    ax.set_xlabel('x')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # GMM samples
    ax = axes[1, 1]
    ax.hist(gmm_samples[:, 0], bins=40, density=True, alpha=0.6, color='C3',
           label='GMM Samples')
    ax.plot(x, pdf, 'k-', linewidth=2, alpha=0.3, label='True PDF')
    ax.set_title('GMM Model', fontsize=12, fontweight='bold')
    ax.set_xlabel('x')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle('1D Gaussian Mixture: Model Comparison', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved 1D comparison to {save_path}")


def visualize_2d_comparison(true_data, ddpm_samples, kde_samples, gmm_samples, save_path):
    """Visualize 2D distribution comparison"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # True data
    ax = axes[0, 0]
    ax.scatter(true_data[:, 0], true_data[:, 1], s=5, alpha=0.5, label='True Data')
    ax.set_title('True Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.grid(True, alpha=0.3)

    # DDPM samples
    ax = axes[0, 1]
    ax.scatter(ddpm_samples[:, 0], ddpm_samples[:, 1], s=5, alpha=0.5, color='C1',
              label='DDPM Samples')
    ax.set_title('DDPM Model', fontsize=12, fontweight='bold')
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.grid(True, alpha=0.3)

    # KDE samples
    ax = axes[1, 0]
    ax.scatter(kde_samples[:, 0], kde_samples[:, 1], s=5, alpha=0.5, color='C2',
              label='KDE Samples')
    ax.set_title('KDE Model', fontsize=12, fontweight='bold')
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.grid(True, alpha=0.3)

    # GMM samples
    ax = axes[1, 1]
    ax.scatter(gmm_samples[:, 0], gmm_samples[:, 1], s=5, alpha=0.5, color='C3',
              label='GMM Samples')
    ax.set_title('GMM Model', fontsize=12, fontweight='bold')
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.grid(True, alpha=0.3)

    plt.suptitle('2D Gaussian Mixture: Model Comparison', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved 2D comparison to {save_path}")


def evaluate_models(data_type='1d', n_samples=2000, true_params=None):
    """
    Evaluate all models and generate comparison

    Args:
        data_type: '1d' or '2d'
        n_samples: number of samples to generate
        true_params: true distribution parameters for 1D case
    """
    print(f"\n{'='*70}")
    print(f"Evaluating Models on {data_type.upper()} Data")
    print(f"{'='*70}")

    # Get device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Load true data
    true_data = load_data(data_type)
    print(f"Loaded {len(true_data)} true data samples")

    # Load models
    print("\nLoading models...")

    # DDPM
    ddpm_path = f'checkpoints/ddpm_{data_type}_best.pt'
    ddpm_model = load_ddpm_model(ddpm_path, data_type, device)

    # KDE
    with open(f'checkpoints/kde_{data_type}.pkl', 'rb') as f:
        kde_model = pickle.load(f)
    print(f"✓ Loaded KDE model")

    # GMM
    with open(f'checkpoints/gmm_{data_type}.pkl', 'rb') as f:
        gmm_model = pickle.load(f)
    print(f"✓ Loaded GMM model")

    # Generate samples
    print(f"\nGenerating {n_samples} samples from each model...")

    with torch.no_grad():
        ddpm_samples = ddpm_model.sample(n_samples, device=device).cpu().numpy()
    print(f"✓ Generated DDPM samples")

    kde_samples = kde_model.sample(n_samples)
    print(f"✓ Generated KDE samples")

    gmm_samples = gmm_model.sample(n_samples)
    print(f"✓ Generated GMM samples")

    # Compute metrics
    print("\nComputing comparison metrics...")

    # L2 distances
    ddpm_l2 = compute_l2_distance(true_data, ddpm_samples)
    kde_l2 = compute_l2_distance(true_data, kde_samples)
    gmm_l2 = compute_l2_distance(true_data, gmm_samples)

    # Log-likelihoods on test data
    test_size = min(500, len(true_data) // 5)
    test_data = true_data[:test_size]

    kde_ll = kde_model.score(test_data)
    gmm_ll = gmm_model.score(test_data)

    metrics = {
        'DDPM': {'L2_distance': float(ddpm_l2)},
        'KDE': {'L2_distance': float(kde_l2), 'log_likelihood': float(kde_ll)},
        'GMM': {'L2_distance': float(gmm_l2), 'log_likelihood': float(gmm_ll)}
    }

    # Print metrics
    print("\n" + "="*70)
    print("COMPARISON METRICS")
    print("="*70)
    print(f"{'Model':<15} {'L2 Distance':>15} {'Log-Likelihood':>15}")
    print("-"*70)
    print(f"{'DDPM':<15} {ddpm_l2:>15.6f} {'N/A':>15}")
    print(f"{'KDE':<15} {kde_l2:>15.6f} {kde_ll:>15.6f}")
    print(f"{'GMM':<15} {gmm_l2:>15.6f} {gmm_ll:>15.6f}")
    print("="*70)

    # Visualize
    print("\nGenerating visualizations...")
    Path('report_data').mkdir(exist_ok=True)

    if data_type == '1d':
        visualize_1d_comparison(
            true_data, ddpm_samples, kde_samples, gmm_samples,
            true_params,
            f'report_data/comparison_1d.png'
        )
    else:
        visualize_2d_comparison(
            true_data, ddpm_samples, kde_samples, gmm_samples,
            f'report_data/comparison_2d.png'
        )

    # Save metrics
    metrics_path = f'report_data/metrics_{data_type}.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Saved metrics to {metrics_path}")

    print(f"\n{'='*70}")
    print("Evaluation complete!")
    print(f"{'='*70}\n")

    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate and compare models')
    parser.add_argument('--data_type', type=str, choices=['1d', '2d'],
                       required=True, help='Data type: 1d or 2d')
    parser.add_argument('--n_samples', type=int, default=2000,
                       help='Number of samples to generate')
    args = parser.parse_args()

    # True parameters for 1D (from generate_data.py)
    if args.data_type == '1d':
        true_params = (
            np.array([0.5, 0.3, 0.2]),  # weights
            np.array([-2.0, 0.5, 3.0]),  # means
            np.array([0.5, 0.8, 0.3])  # stds
        )
    else:
        true_params = None

    # Evaluate models
    metrics = evaluate_models(args.data_type, args.n_samples, true_params)
