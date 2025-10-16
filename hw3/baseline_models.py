"""
Baseline models for comparison:
1. Kernel Density Estimation (KDE)
2. Gaussian Mixture Model (GMM) with EM algorithm
"""
import numpy as np
from sklearn.neighbors import KernelDensity
from sklearn.mixture import GaussianMixture
from scipy.stats import multivariate_normal
import pandas as pd


class KDEBaseline:
    """Kernel Density Estimation baseline"""
    def __init__(self, bandwidth='scott', kernel='gaussian'):
        """
        Args:
            bandwidth: KDE bandwidth ('scott', 'silverman', or float)
            kernel: kernel type ('gaussian', 'tophat', 'epanechnikov', etc.)
        """
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.kde = None
        self.data = None

    def fit(self, data):
        """
        Fit KDE to data

        Args:
            data: (n_samples, n_features) numpy array
        """
        self.data = data

        # Determine bandwidth
        if self.bandwidth == 'scott':
            # Scott's rule of thumb
            n, d = data.shape
            bw = n ** (-1.0 / (d + 4))
        elif self.bandwidth == 'silverman':
            # Silverman's rule of thumb
            n, d = data.shape
            bw = (n * (d + 2) / 4.0) ** (-1.0 / (d + 4))
        else:
            bw = self.bandwidth

        # Fit KDE
        self.kde = KernelDensity(bandwidth=bw, kernel=self.kernel)
        self.kde.fit(data)

        print(f"✓ Fitted KDE with bandwidth={bw:.4f}")

    def sample(self, n_samples):
        """
        Sample from fitted KDE

        Args:
            n_samples: number of samples to generate
        Returns:
            samples: (n_samples, n_features) numpy array
        """
        if self.kde is None:
            raise ValueError("KDE not fitted yet. Call fit() first.")

        return self.kde.sample(n_samples)

    def score(self, data):
        """
        Compute log-likelihood of data

        Args:
            data: (n_samples, n_features) numpy array
        Returns:
            log_likelihood: scalar
        """
        if self.kde is None:
            raise ValueError("KDE not fitted yet. Call fit() first.")

        return self.kde.score(data)

    def density(self, data):
        """
        Compute density at given points

        Args:
            data: (n_samples, n_features) numpy array
        Returns:
            density: (n_samples,) numpy array
        """
        if self.kde is None:
            raise ValueError("KDE not fitted yet. Call fit() first.")

        return np.exp(self.kde.score_samples(data))


class GMMBaseline:
    """Gaussian Mixture Model baseline with EM algorithm"""
    def __init__(self, n_components, n_init=10, max_iter=100, random_state=42):
        """
        Args:
            n_components: number of mixture components
            n_init: number of initializations
            max_iter: maximum number of EM iterations
            random_state: random seed
        """
        self.n_components = n_components
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.gmm = None

    def fit(self, data):
        """
        Fit GMM to data using EM algorithm

        Args:
            data: (n_samples, n_features) numpy array
        """
        self.gmm = GaussianMixture(
            n_components=self.n_components,
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
            covariance_type='full',
            init_params='random'  # Use random initialization to avoid threadpoolctl issues
        )
        self.gmm.fit(data)

        print(f"✓ Fitted GMM with {self.n_components} components")
        print(f"  Converged: {self.gmm.converged_}")
        print(f"  Iterations: {self.gmm.n_iter_}")
        print(f"  Log-likelihood: {self.gmm.score(data) * len(data):.2f}")

    def sample(self, n_samples):
        """
        Sample from fitted GMM

        Args:
            n_samples: number of samples to generate
        Returns:
            samples: (n_samples, n_features) numpy array
        """
        if self.gmm is None:
            raise ValueError("GMM not fitted yet. Call fit() first.")

        samples, _ = self.gmm.sample(n_samples)
        return samples

    def score(self, data):
        """
        Compute average log-likelihood of data

        Args:
            data: (n_samples, n_features) numpy array
        Returns:
            log_likelihood: scalar
        """
        if self.gmm is None:
            raise ValueError("GMM not fitted yet. Call fit() first.")

        return self.gmm.score(data)

    def density(self, data):
        """
        Compute density at given points

        Args:
            data: (n_samples, n_features) numpy array
        Returns:
            density: (n_samples,) numpy array
        """
        if self.gmm is None:
            raise ValueError("GMM not fitted yet. Call fit() first.")

        return np.exp(self.gmm.score_samples(data))

    def get_parameters(self):
        """Get GMM parameters"""
        if self.gmm is None:
            raise ValueError("GMM not fitted yet. Call fit() first.")

        return {
            'weights': self.gmm.weights_,
            'means': self.gmm.means_,
            'covariances': self.gmm.covariances_
        }


def load_data(data_type='1d'):
    """
    Load training data

    Args:
        data_type: '1d' or '2d'
    Returns:
        data: (n_samples, n_features) numpy array
    """
    if data_type == '1d':
        df = pd.read_csv('hw3_data/mixture_1d.csv')
        data = df[['x']].values
    else:
        df = pd.read_csv('hw3_data/mixture_2d.csv')
        data = df[['x1', 'x2']].values

    return data


def train_baselines(data_type='1d', n_components=3):
    """
    Train KDE and GMM baselines

    Args:
        data_type: '1d' or '2d'
        n_components: number of components for GMM
    Returns:
        kde: fitted KDE model
        gmm: fitted GMM model
    """
    print(f"\n{'='*70}")
    print(f"Training Baseline Models on {data_type.upper()} Data")
    print(f"{'='*70}")

    # Load data
    data = load_data(data_type)
    print(f"Loaded {len(data)} samples with {data.shape[1]} features")

    # Train KDE
    print("\nTraining KDE...")
    kde = KDEBaseline(bandwidth='scott')
    kde.fit(data)

    # Train GMM
    print(f"\nTraining GMM with {n_components} components...")
    gmm = GMMBaseline(n_components=n_components, n_init=10)
    gmm.fit(data)

    print(f"\n{'='*70}")
    print("Baseline training complete!")
    print(f"{'='*70}\n")

    return kde, gmm


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train baseline models')
    parser.add_argument('--data_type', type=str, choices=['1d', '2d'],
                       required=True, help='Data type: 1d or 2d')
    parser.add_argument('--n_components', type=int, default=3,
                       help='Number of GMM components')
    args = parser.parse_args()

    # Train baselines
    kde, gmm = train_baselines(args.data_type, args.n_components)

    # Save models
    import pickle
    from pathlib import Path

    model_dir = Path('checkpoints')
    model_dir.mkdir(exist_ok=True)

    with open(model_dir / f'kde_{args.data_type}.pkl', 'wb') as f:
        pickle.dump(kde, f)

    with open(model_dir / f'gmm_{args.data_type}.pkl', 'wb') as f:
        pickle.dump(gmm, f)

    print(f"✓ Saved models to {model_dir}/")
