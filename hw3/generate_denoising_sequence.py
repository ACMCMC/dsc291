"""
Generate visualization of the denoising process in DDPM.
Shows how samples evolve from pure noise to data distribution.

Advanced learning objective 8:
"Generate a video (show a sequence of figures in the report) of the 
distributions as it evolves in the 'decoding' process of the diffusion model."
"""
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from ddpm_model import create_ddpm_1d, create_ddpm_2d


def sample_with_trajectory(model, num_samples, device='cpu', save_every=10):
    """
    Sample from the model and save intermediate states during denoising.
    
    Args:
        model: trained DDPM model
        num_samples: number of samples to generate
        device: device to run on
        save_every: save trajectory every N steps (default=10)
        
    Returns:
        trajectory: list of (timestep, samples) tuples
    """
    model.eval()
    trajectory = []
    
    # Start from pure noise (t=1000)
    x = torch.randn(num_samples, model.data_dim, device=device)
    
    # Save initial state
    trajectory.append((model.num_timesteps, x.cpu().numpy().copy()))
    
    # Reverse diffusion with trajectory tracking
    for t in reversed(range(model.num_timesteps)):
        t_batch = torch.full((num_samples,), t, device=device, dtype=torch.long)
        x = model.p_sample(x, t_batch)
        
        # Save state at specified intervals
        if t % save_every == 0 or t == 0:
            trajectory.append((t, x.cpu().numpy().copy()))
    
    return trajectory


def plot_1d_single_frame(timestep, samples, true_data, save_path):
    """
    Create a single frame for 1D denoising animation.
    
    Args:
        timestep: current timestep
        samples: generated samples at this timestep
        true_data: true data for comparison
        save_path: path to save figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Plot histogram of samples
    ax.hist(samples.flatten(), bins=50, density=True, alpha=0.6, 
            color='blue', label='Generated', edgecolor='black', linewidth=0.5)
    
    # Always show true data for reference (faded)
    ax.hist(true_data.flatten(), bins=50, density=True, alpha=0.3,
           color='red', label='True Data', edgecolor='darkred', linewidth=0.5)
    
    ax.set_title(f'DDPM Denoising Process (1D) - Timestep t = {timestep}', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_xlim(-5, 5)
    ax.set_ylim(0, 0.5)  # Fixed y-axis for consistency
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_1d_denoising_frames(trajectory, true_data, output_dir):
    """
    Generate individual PNG frames for 1D denoising sequence (for video creation).
    
    Args:
        trajectory: list of (timestep, samples) tuples
        true_data: true data for comparison
        output_dir: directory to save frames
    """
    frames_dir = output_dir / 'frames_1d'
    frames_dir.mkdir(exist_ok=True)
    
    print(f"Generating {len(trajectory)} individual frames for 1D...")
    for idx, (timestep, samples) in enumerate(trajectory):
        frame_path = frames_dir / f'frame_{idx:04d}_t{timestep:04d}.png'
        plot_1d_single_frame(timestep, samples, true_data, frame_path)
    
    print(f"✓ Saved {len(trajectory)} frames to {frames_dir}/")
    print(f"  Frames are named: frame_XXXX_tYYYY.png")
    print(f"  You can convert to video using online tools or ffmpeg:")
    print(f"  ffmpeg -framerate 10 -pattern_type glob -i '{frames_dir}/frame_*.png' -c:v libx264 -pix_fmt yuv420p video_1d.mp4")


def plot_1d_denoising_sequence(trajectory, true_data, save_path):
    """
    Create a figure showing the denoising sequence for 1D data.
    
    Args:
        trajectory: list of (timestep, samples) tuples
        true_data: true data for comparison
        save_path: path to save figure
    """
    # Select key timesteps to display
    n_plots = min(8, len(trajectory))  # Show up to 8 frames
    indices = np.linspace(0, len(trajectory) - 1, n_plots, dtype=int)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for idx, traj_idx in enumerate(indices):
        ax = axes[idx]
        timestep, samples = trajectory[traj_idx]
        
        # Plot histogram of samples
        ax.hist(samples.flatten(), bins=50, density=True, alpha=0.6, 
                color='blue', label='Generated')
        
        # Plot true data for reference (only in last frame)
        if timestep == 0:
            ax.hist(true_data.flatten(), bins=50, density=True, alpha=0.4,
                   color='red', label='True Data')
            ax.legend()
        
        ax.set_title(f't = {timestep}')
        ax.set_xlabel('x')
        ax.set_ylabel('Density')
        ax.set_xlim(-5, 5)
        
        # Add grid
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('DDPM Denoising Process (1D): From Noise to Data', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved 1D denoising sequence to {save_path}")


def plot_2d_single_frame(timestep, samples, true_data, save_path):
    """
    Create a single frame for 2D denoising animation.
    
    Args:
        timestep: current timestep
        samples: generated samples at this timestep
        true_data: true data for comparison
        save_path: path to save figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Plot true data for reference (faded, always visible)
    ax.scatter(true_data[:, 0], true_data[:, 1], alpha=0.2, s=10,
              color='red', label='True Data', edgecolors='none')
    
    # Scatter plot of samples
    ax.scatter(samples[:, 0], samples[:, 1], alpha=0.5, s=15, 
              color='blue', label='Generated', edgecolors='black', linewidths=0.3)
    
    ax.set_title(f'DDPM Denoising Process (2D) - Timestep t = {timestep}', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('x₁', fontsize=12)
    ax.set_ylabel('x₂', fontsize=12)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect('equal')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_2d_denoising_frames(trajectory, true_data, output_dir):
    """
    Generate individual PNG frames for 2D denoising sequence (for video creation).
    
    Args:
        trajectory: list of (timestep, samples) tuples
        true_data: true data for comparison
        output_dir: directory to save frames
    """
    frames_dir = output_dir / 'frames_2d'
    frames_dir.mkdir(exist_ok=True)
    
    print(f"Generating {len(trajectory)} individual frames for 2D...")
    for idx, (timestep, samples) in enumerate(trajectory):
        frame_path = frames_dir / f'frame_{idx:04d}_t{timestep:04d}.png'
        plot_2d_single_frame(timestep, samples, true_data, frame_path)
    
    print(f"✓ Saved {len(trajectory)} frames to {frames_dir}/")
    print(f"  Frames are named: frame_XXXX_tYYYY.png")
    print(f"  You can convert to video using online tools or ffmpeg:")
    print(f"  ffmpeg -framerate 10 -pattern_type glob -i '{frames_dir}/frame_*.png' -c:v libx264 -pix_fmt yuv420p video_2d.mp4")


def plot_2d_denoising_sequence(trajectory, true_data, save_path):
    """
    Create a figure showing the denoising sequence for 2D data.
    
    Args:
        trajectory: list of (timestep, samples) tuples
        true_data: true data for comparison
        save_path: path to save figure
    """
    # Select key timesteps to display
    n_plots = min(8, len(trajectory))  # Show up to 8 frames
    indices = np.linspace(0, len(trajectory) - 1, n_plots, dtype=int)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for idx, traj_idx in enumerate(indices):
        ax = axes[idx]
        timestep, samples = trajectory[traj_idx]
        
        # Scatter plot of samples
        ax.scatter(samples[:, 0], samples[:, 1], alpha=0.4, s=5, 
                  color='blue', label='Generated')
        
        # Plot true data for reference (only in last frame)
        if timestep == 0:
            ax.scatter(true_data[:, 0], true_data[:, 1], alpha=0.3, s=5,
                      color='red', label='True Data')
            ax.legend()
        
        ax.set_title(f't = {timestep}')
        ax.set_xlabel('x₁')
        ax.set_ylabel('x₂')
        ax.set_xlim(-6, 6)
        ax.set_ylim(-6, 6)
        ax.set_aspect('equal')
        
        # Add grid
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('DDPM Denoising Process (2D): From Noise to Data', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved 2D denoising sequence to {save_path}")


def generate_denoising_sequences():
    """
    Main function to generate denoising sequences for both 1D and 2D.
    """
    print("=" * 70)
    print("Generating DDPM Denoising Sequences")
    print("=" * 70)
    
    # Set device
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        print("Using CUDA")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    # Create output directory
    output_dir = Path('report_data')
    output_dir.mkdir(exist_ok=True)
    
    # ========== 1D Denoising Sequence ==========
    print("\n" + "=" * 70)
    print("1D Denoising Sequence")
    print("=" * 70)
    
    # Load 1D model
    model_1d_path = Path('checkpoints/ddpm_1d_best.pt')
    if not model_1d_path.exists():
        print(f"Error: Model not found at {model_1d_path}")
        print("Please train the 1D model first.")
    else:
        # Load model
        checkpoint = torch.load(model_1d_path, map_location=device)
        model_1d = create_ddpm_1d().to(device)
        model_1d.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded 1D model from {model_1d_path}")
        
        # Load true data for comparison from CSV
        data_path = Path('hw3_data/mixture_1d.csv')
        df = pd.read_csv(data_path)
        true_data_1d = df['x'].values
        print(f"Loaded true data from {data_path}")
        
        # Generate denoising trajectory
        print("Generating denoising trajectory (this may take a minute)...")
        trajectory_1d = sample_with_trajectory(
            model_1d, 
            num_samples=2000, 
            device=device, 
            save_every=10  # Save every 10 steps
        )
        print(f"Generated trajectory with {len(trajectory_1d)} frames")
        
        # Plot combined sequence
        plot_1d_denoising_sequence(
            trajectory_1d,
            true_data_1d,
            output_dir / 'denoising_sequence_1d.png'
        )
        
        # Generate individual frames for video
        plot_1d_denoising_frames(
            trajectory_1d,
            true_data_1d,
            output_dir
        )
    
    # ========== 2D Denoising Sequence ==========
    print("\n" + "=" * 70)
    print("2D Denoising Sequence")
    print("=" * 70)
    
    # Load 2D model
    model_2d_path = Path('checkpoints/ddpm_2d_best.pt')
    if not model_2d_path.exists():
        print(f"Error: Model not found at {model_2d_path}")
        print("Please train the 2D model first.")
    else:
        # Load model
        checkpoint = torch.load(model_2d_path, map_location=device)
        model_2d = create_ddpm_2d().to(device)
        model_2d.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded 2D model from {model_2d_path}")
        
        # Load true data for comparison from CSV
        data_path = Path('hw3_data/mixture_2d.csv')
        df = pd.read_csv(data_path)
        true_data_2d = df[['x1', 'x2']].values
        print(f"Loaded true data from {data_path}")
        
        # Generate denoising trajectory
        print("Generating denoising trajectory (this may take a minute)...")
        trajectory_2d = sample_with_trajectory(
            model_2d, 
            num_samples=3000, 
            device=device, 
            save_every=10  # Save every 10 steps
        )
        print(f"Generated trajectory with {len(trajectory_2d)} frames")
        
        # Plot combined sequence
        plot_2d_denoising_sequence(
            trajectory_2d,
            true_data_2d,
            output_dir / 'denoising_sequence_2d.png'
        )
        
        # Generate individual frames for video
        plot_2d_denoising_frames(
            trajectory_2d,
            true_data_2d,
            output_dir
        )
    
    print("\n" + "=" * 70)
    print("Denoising Sequence Generation Complete!")
    print("=" * 70)
    print(f"\nGenerated files:")
    print(f"  - {output_dir / 'denoising_sequence_1d.png'}")
    print(f"  - {output_dir / 'denoising_sequence_2d.png'}")
    print(f"  - {output_dir / 'frames_1d/'} (individual frames)")
    print(f"  - {output_dir / 'frames_2d/'} (individual frames)")
    print("\nThese visualizations show how DDPM gradually transforms")
    print("pure noise into samples from the learned distribution.")
    print("\nTo create videos from frames, you can use:")
    print("  - Online tools: ezgif.com, img2video.com, etc.")
    print("  - ffmpeg (if installed):")
    print("    ffmpeg -framerate 10 -i report_data/frames_1d/frame_%04d_t*.png -c:v libx264 -pix_fmt yuv420p video_1d.mp4")
    print("    ffmpeg -framerate 10 -i report_data/frames_2d/frame_%04d_t*.png -c:v libx264 -pix_fmt yuv420p video_2d.mp4")


if __name__ == '__main__':
    generate_denoising_sequences()
