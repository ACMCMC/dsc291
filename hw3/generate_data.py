"""
Generate 1D and 2D Gaussian mixture data for HW3.
Based on HW3_data_generator.ipynb
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def gaussian_pdf(x, mu, sigma):
    """1D Gaussian PDF"""
    return (1.0 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def generate_1d_data(output_dir="hw3_data"):
    """Generate 1D Gaussian mixture data"""
    print("Generating 1D Gaussian mixture data...")

    # Mixture parameters
    weights = np.array([0.5, 0.3, 0.2], dtype=float)
    means = np.array([-2.0, 0.5, 3.0], dtype=float)
    stds = np.array([0.5, 0.8, 0.3], dtype=float)

    n_samples = 2000
    seed = 42

    # Normalize weights
    weights = weights / weights.sum()

    # Generate data
    rng = np.random.default_rng(seed)
    k = len(weights)
    components = rng.choice(k, size=n_samples, p=weights)
    samples = rng.normal(loc=means[components], scale=stds[components])

    # Save to CSV
    Path(output_dir).mkdir(exist_ok=True)
    df = pd.DataFrame({"x": samples, "component": components})
    csv_path = Path(output_dir) / "mixture_1d.csv"
    df.to_csv(csv_path, index=False)

    print(f"✓ Wrote {len(df):,} samples to {csv_path}")

    # Visualize
    plt.figure(figsize=(8, 5))
    plt.hist(df["x"].values, bins=40, density=True, alpha=0.6, label="Samples")

    # True mixture PDF
    x = np.linspace(df["x"].min() - 1.0, df["x"].max() + 1.0, 1000)
    pdf = np.zeros_like(x, dtype=float)
    for w, m, s in zip(weights, means, stds):
        pdf += w * gaussian_pdf(x, m, s)

    plt.plot(x, pdf, linewidth=2, label="True mixture PDF")
    plt.title("1D Gaussian Mixture")
    plt.xlabel("x")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()

    viz_path = Path("report_data") / "1d_data_visualization.png"
    viz_path.parent.mkdir(exist_ok=True)
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved visualization to {viz_path}")
    plt.close()

    return df, weights, means, stds


def gaussian_pdf_2d(Xgrid, mean, cov):
    """2D Gaussian PDF"""
    diff = Xgrid - mean
    inv = np.linalg.inv(cov)
    det = np.linalg.det(cov)
    quad = np.einsum("...i,ij,...j->...", diff, inv, diff)
    norm = 1.0 / (2.0 * np.pi * np.sqrt(det))
    return norm * np.exp(-0.5 * quad)


def generate_2d_data(output_dir="hw3_data"):
    """Generate 2D Gaussian mixture data"""
    print("\nGenerating 2D Gaussian mixture data...")

    # Mixture parameters
    weights = np.array([0.45, 0.35, 0.20], dtype=float)
    means = np.array([
        [-2.0, -1.0],
        [2.5, 0.5],
        [0.0, 3.0],
    ], dtype=float)

    covs = np.array([
        [[1.2, 0.9], [0.9, 0.8]],
        [[0.5, -0.5], [-0.5, 0.8]],
        [[0.3, 0.0], [0.0, 0.3]],
    ], dtype=float)

    n_samples = 3000
    seed = 123

    # Normalize weights
    weights = weights / weights.sum()
    k = len(weights)

    # Generate data
    rng = np.random.default_rng(seed)
    components = rng.choice(k, size=n_samples, p=weights)

    X = np.zeros((n_samples, 2))
    for j in range(k):
        idx = np.where(components == j)[0]
        if idx.size:
            X[idx] = rng.multivariate_normal(mean=means[j], cov=covs[j], size=idx.size)

    # Save to CSV
    Path(output_dir).mkdir(exist_ok=True)
    df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "component": components})
    csv_path = Path(output_dir) / "mixture_2d.csv"
    df.to_csv(csv_path, index=False)

    print(f"✓ Wrote {len(df):,} samples to {csv_path}")

    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Scatter plot
    for j in range(k):
        sub = df[df["component"] == j]
        axes[0].scatter(sub["x1"], sub["x2"], s=10, alpha=0.5, label=f"Component {j}")
    axes[0].set_title("2D Gaussian Mixture - Scatter")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].legend()

    # Density contours
    x1_min, x1_max = df["x1"].min() - 1.0, df["x1"].max() + 1.0
    x2_min, x2_max = df["x2"].min() - 1.0, df["x2"].max() + 1.0
    xx, yy = np.meshgrid(np.linspace(x1_min, x1_max, 200),
                         np.linspace(x2_min, x2_max, 200))
    grid = np.stack([xx, yy], axis=-1)

    pdf = np.zeros(xx.shape)
    for w, m, S in zip(weights, means, covs):
        pdf += w * gaussian_pdf_2d(grid, m, S)

    axes[1].contour(xx, yy, pdf, levels=10)
    axes[1].scatter(df["x1"], df["x2"], s=6, alpha=0.35)
    axes[1].set_title("2D Gaussian Mixture - True Density Contours")
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("x2")

    plt.tight_layout()
    viz_path = Path("report_data") / "2d_data_visualization.png"
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved visualization to {viz_path}")
    plt.close()

    return df, weights, means, covs


if __name__ == "__main__":
    print("=" * 60)
    print("HW3: Generating Training Data")
    print("=" * 60)

    # Generate both datasets
    df_1d, weights_1d, means_1d, stds_1d = generate_1d_data()
    df_2d, weights_2d, means_2d, covs_2d = generate_2d_data()

    print("\n" + "=" * 60)
    print("Data generation complete!")
    print("=" * 60)
