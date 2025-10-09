"""
Training script for GPT-1 language model (unsupervised pretraining)
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import json

from gpt1_model import (
    GPT1Model, SimpleTokenizer, MovieReviewDataset,
    load_data, calculate_perplexity, device
)


def train_language_model(
    model,
    train_loader,
    val_loader,
    epochs=10,
    lr=3e-4,
    save_dir='checkpoints'
):
    """Train the language model with next-token prediction"""

    os.makedirs(save_dir, exist_ok=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.1
    )

    history = {
        'train_loss': [],
        'train_perplexity': [],
        'val_loss': [],
        'val_perplexity': []
    }

    best_val_loss = float('inf')

    for epoch in range(epochs):
        epoch_pct = (epoch / epochs) * 100
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{epochs} - Progress: {epoch_pct:.1f}% Complete")
        print(f"{'='*60}")

        # Training
        model.train()
        train_losses = []

        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs} [Train]')
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(input_ids, labels=input_ids)
            loss = outputs['loss']

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(loss.item())
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = np.mean(train_losses)
        train_perplexity = calculate_perplexity(avg_train_loss)

        # Validation
        model.eval()
        val_losses = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch + 1}/{epochs} [Val]'):
                input_ids = batch['input_ids'].to(device)
                outputs = model(input_ids, labels=input_ids)
                val_losses.append(outputs['loss'].item())

        avg_val_loss = np.mean(val_losses)
        val_perplexity = calculate_perplexity(avg_val_loss)

        # Update history
        history['train_loss'].append(avg_train_loss)
        history['train_perplexity'].append(train_perplexity)
        history['val_loss'].append(avg_val_loss)
        history['val_perplexity'].append(val_perplexity)

        print(f'\nEpoch {epoch + 1}/{epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}, Perplexity: {train_perplexity:.2f}')
        print(f'  Val Loss: {avg_val_loss:.4f}, Perplexity: {val_perplexity:.2f}')

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
            }, os.path.join(save_dir, 'best_lm_model.pt'))
            print(f'  Saved best model (val_loss: {avg_val_loss:.4f})')

        scheduler.step()

    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history,
    }, os.path.join(save_dir, 'final_lm_model.pt'))

    # Save training history
    with open(os.path.join(save_dir, 'lm_training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    return history


def plot_training_curves(history, save_path='plots/lm_training_curves.png'):
    """Plot training and validation loss/perplexity curves"""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss plot
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Perplexity plot
    axes[1].plot(epochs, history['train_perplexity'], 'b-', label='Training Perplexity', linewidth=2)
    axes[1].plot(epochs, history['val_perplexity'], 'r-', label='Validation Perplexity', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Perplexity', fontsize=12)
    axes[1].set_title('Training and Validation Perplexity', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved training curves to {save_path}')
    plt.close()


def main():
    # Configuration
    config = {
        'vocab_size': 10000,
        'd_model': 256,
        'num_heads': 4,
        'num_layers': 2,
        'd_ff': 1024,
        'max_seq_len': 256,
        'dropout': 0.1,
        'batch_size': 32,
        'epochs': 15,
        'lr': 3e-4,
        'val_split': 0.1
    }

    print("=" * 60)
    print("GPT-1 Language Model Training")
    print("=" * 60)
    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print(f"\nDevice: {device}\n")

    # Load data
    data = load_data('HW2_data')
    all_train_texts = data['train_pos'] + data['train_neg']

    # Build or load tokenizer
    if os.path.exists('tokenizer.pkl'):
        print("Loading existing tokenizer...")
        tokenizer = SimpleTokenizer()
        tokenizer.load('tokenizer.pkl')
    else:
        print("Building new tokenizer...")
        tokenizer = SimpleTokenizer(vocab_size=config['vocab_size'])
        tokenizer.build_vocab(all_train_texts)
        tokenizer.save('tokenizer.pkl')

    # Create dataset
    full_dataset = MovieReviewDataset(
        all_train_texts,
        tokenizer=tokenizer,
        max_length=config['max_seq_len']
    )

    # Split into train and validation
    val_size = int(config['val_split'] * len(full_dataset))
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"\nDataset sizes:")
    print(f"  Training: {len(train_dataset)}")
    print(f"  Validation: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0
    )

    # Initialize model
    model = GPT1Model(
        vocab_size=len(tokenizer.word2idx),
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        d_ff=config['d_ff'],
        max_seq_len=config['max_seq_len'],
        dropout=config['dropout']
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {num_params:,}")

    # Train model
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60 + "\n")

    history = train_language_model(
        model,
        train_loader,
        val_loader,
        epochs=config['epochs'],
        lr=config['lr'],
        save_dir='checkpoints'
    )

    # Plot training curves
    plot_training_curves(history)

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\nFinal Results:")
    print(f"  Train Loss: {history['train_loss'][-1]:.4f}")
    print(f"  Train Perplexity: {history['train_perplexity'][-1]:.2f}")
    print(f"  Val Loss: {history['val_loss'][-1]:.4f}")
    print(f"  Val Perplexity: {history['val_perplexity'][-1]:.2f}")


if __name__ == "__main__":
    main()
