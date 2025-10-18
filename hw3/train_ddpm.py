"""
Training script for DDPM models on 1D and 2D Gaussian mixture data.
Includes progress tracking, learning curves, and checkpointing.
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import json

from ddpm_model import create_ddpm_1d, create_ddpm_2d


class GaussianMixtureDataset(Dataset):
    """Dataset for Gaussian mixture data"""
    def __init__(self, csv_path, data_cols):
        df = pd.read_csv(csv_path)
        self.data = torch.tensor(df[data_cols].values, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def get_device():
    """Get the best available device (MPS > CUDA > CPU)"""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def train_epoch(model, dataloader, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        batch = batch.to(device)

        # Forward pass
        loss = model(batch)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate on validation/test set"""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        batch = batch.to(device)
        loss = model(batch)
        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def train_ddpm(model, train_loader, test_loader, device, config):
    """
    Train DDPM model with progress tracking.

    Args:
        model: DDPM model
        train_loader: training data loader
        test_loader: test data loader
        device: device to train on
        config: training configuration dict
    Returns:
        history: dict with training history
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])

    # Learning rate scheduler
    # Some torch versions do not accept the `verbose` keyword in ReduceLROnPlateau
    # so try to construct it with verbose=True and fall back to without if needed.
    try:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=20, verbose=True
        )
    except TypeError:
        # Older/newer torch might not accept `verbose`; create without it.
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=20
        )

    history = {
        'train_loss': [],
        'test_loss': [],
        'epochs': []
    }

    best_test_loss = float('inf')
    checkpoint_dir = Path(config['checkpoint_dir'])
    checkpoint_dir.mkdir(exist_ok=True, parents=True)

    print(f"\nTraining on device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training for {config['num_epochs']} epochs...")
    print("=" * 70)

    for epoch in range(config['num_epochs']):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device)

        # Evaluate
        test_loss = evaluate(model, test_loader, device)

        # Update scheduler
        scheduler.step(test_loss)

        # Save history
        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['epochs'].append(epoch + 1)

        # Progress display
        progress_pct = 100 * (epoch + 1) / config['num_epochs']
        print(f"Epoch {epoch+1:3d}/{config['num_epochs']} ({progress_pct:5.1f}%) | "
              f"Train Loss: {train_loss:.6f} | Test Loss: {test_loss:.6f}")

        # Save best model
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            checkpoint_path = checkpoint_dir / f"{config['experiment_name']}_best.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_loss': test_loss,
                'config': config
            }, checkpoint_path)

        # Save periodic checkpoint
        if (epoch + 1) % config['save_every'] == 0:
            checkpoint_path = checkpoint_dir / f"{config['experiment_name']}_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_loss': test_loss,
                'config': config
            }, checkpoint_path)

    print("=" * 70)
    print(f"Training complete! Best test loss: {best_test_loss:.6f}")

    # Save final history
    history_path = checkpoint_dir / f"{config['experiment_name']}_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    return history


def plot_learning_curves(history, save_path):
    """Plot and save learning curves"""
    plt.figure(figsize=(10, 6))
    plt.plot(history['epochs'], history['train_loss'], label='Train Loss', linewidth=2)
    plt.plot(history['epochs'], history['test_loss'], label='Test Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('DDPM Training Learning Curves', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved learning curves to {save_path}")


def main():
    """Main training function"""
    import argparse

    parser = argparse.ArgumentParser(description='Train DDPM on Gaussian mixture data')
    parser.add_argument('--data_type', type=str, choices=['1d', '2d'], required=True,
                       help='Data type: 1d or 2d')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=200, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--time_emb_dim', type=int, default=64, help='Time embedding dimension')
    parser.add_argument('--num_timesteps', type=int, default=1000, help='Number of diffusion steps')
    parser.add_argument('--save_every', type=int, default=50, help='Save checkpoint every N epochs')
    args = parser.parse_args()

    # Configuration
    config = {
        'data_type': args.data_type,
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'learning_rate': args.learning_rate,
        'hidden_dim': args.hidden_dim,
        'time_emb_dim': args.time_emb_dim,
        'num_timesteps': args.num_timesteps,
        'save_every': args.save_every,
        'experiment_name': f'ddpm_{args.data_type}',
        'checkpoint_dir': 'checkpoints'
    }

    # Get device
    device = get_device()

    # Load dataset
    if args.data_type == '1d':
        csv_path = 'hw3_data/mixture_1d.csv'
        data_cols = ['x']
        model = create_ddpm_1d(
            hidden_dim=config['hidden_dim'],
            time_emb_dim=config['time_emb_dim'],
            num_timesteps=config['num_timesteps']
        )
    else:  # 2d
        csv_path = 'hw3_data/mixture_2d.csv'
        data_cols = ['x1', 'x2']
        model = create_ddpm_2d(
            hidden_dim=config['hidden_dim'],
            time_emb_dim=config['time_emb_dim'],
            num_timesteps=config['num_timesteps']
        )

    # Create dataset
    dataset = GaussianMixtureDataset(csv_path, data_cols)

    # Split into train/test (80/20)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(
        dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'],
                             shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'],
                            shuffle=False, num_workers=0)

    print("\n" + "=" * 70)
    print(f"Training DDPM on {args.data_type.upper()} Gaussian Mixture Data")
    print("=" * 70)
    print(f"Dataset size: {len(dataset)} (train: {train_size}, test: {test_size})")
    print(f"Batch size: {config['batch_size']}")
    print(f"Number of epochs: {config['num_epochs']}")
    print(f"Learning rate: {config['learning_rate']}")
    print(f"Hidden dim: {config['hidden_dim']}")
    print(f"Time embedding dim: {config['time_emb_dim']}")
    print(f"Number of timesteps: {config['num_timesteps']}")

    # Train model
    history = train_ddpm(model, train_loader, test_loader, device, config)

    # Plot learning curves
    save_path = f"report_data/{config['experiment_name']}_learning_curves.png"
    Path("report_data").mkdir(exist_ok=True)
    plot_learning_curves(history, save_path)

    print("\n✓ Training complete!")
    print(f"✓ Best model saved to: checkpoints/{config['experiment_name']}_best.pt")


if __name__ == "__main__":
    main()
