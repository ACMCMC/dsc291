"""
Advanced Experiments for GPT-1 Project
1. Modified pretraining with QA format
2. Model comparison: GPT-1 (1, 2, 3 layers) vs LSTM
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
from train_lm import train_language_model, plot_training_curves
from generate import generate_sentiment_prompt


class LSTMLanguageModel(nn.Module):
    """LSTM-based language model for comparison"""

    def __init__(self, vocab_size, d_model=256, num_layers=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.lstm = nn.LSTM(d_model, d_model, num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, vocab_size)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, labels=None):
        batch_size, seq_len = input_ids.size()

        # Embeddings
        x = self.embedding(input_ids)

        # LSTM
        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout(lstm_out)

        # Output projection
        logits = self.fc(lstm_out)

        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            # Shift for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=0
            )

        return {'logits': logits, 'loss': loss, 'hidden_states': lstm_out}


def create_modified_dataset(data, sentiment_label):
    """
    Append QA format to training data
    sentiment_label: 'Positive' or 'Negative'
    """
    qa_suffix = f" Question: Is this positive or negative? Answer: {sentiment_label}"
    return [text + qa_suffix for text in data]


def load_modified_data(data_dir='HW2_data'):
    """Load and modify data with QA format"""
    data = load_data(data_dir)

    # Modify training data
    modified_train_pos = create_modified_dataset(data['train_pos'], 'Positive')
    modified_train_neg = create_modified_dataset(data['train_neg'], 'Negative')

    return {
        'train_pos': modified_train_pos,
        'train_neg': modified_train_neg,
        'test_pos': data['test_pos'],
        'test_neg': data['test_neg']
    }


def train_single_model(model_name, model, tokenizer, train_dataset, val_dataset,
                      epochs=15, lr=3e-4, batch_size=32):
    """Train a single model and return history"""

    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}\n")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    history = train_language_model(
        model,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=lr,
        save_dir=f'checkpoints/{model_name}'
    )

    return history


def test_zero_shot_sentiment(model, tokenizer, test_data, model_name):
    """Test zero-shot sentiment analysis performance"""

    print(f"\nTesting zero-shot sentiment for {model_name}...")

    results = {
        'positive': [],
        'negative': []
    }

    # Test on positive reviews
    for review in test_data['test_pos'][:5]:
        result = generate_sentiment_prompt(model, tokenizer, review, max_length=20)
        results['positive'].append({
            'review': review,
            'answer': result['answer'],
            'first_words': result['first_words']
        })

    # Test on negative reviews
    for review in test_data['test_neg'][:5]:
        result = generate_sentiment_prompt(model, tokenizer, review, max_length=20)
        results['negative'].append({
            'review': review,
            'answer': result['answer'],
            'first_words': result['first_words']
        })

    # Calculate accuracy (simple heuristic)
    pos_correct = sum(1 for r in results['positive']
                     if 'positive' in r['answer'].lower() or 'good' in r['first_words'].lower())
    neg_correct = sum(1 for r in results['negative']
                     if 'negative' in r['answer'].lower() or 'bad' in r['first_words'].lower())

    accuracy = (pos_correct + neg_correct) / 10.0

    print(f"{model_name} Zero-shot Accuracy: {accuracy*100:.1f}%")

    return results, accuracy


def compare_models_plot(results_dict, save_path='plots/model_comparison.png'):
    """Create comparison plots for all models"""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Validation Perplexity Comparison
    for model_name, history in results_dict.items():
        if 'history' in history:
            epochs = range(1, len(history['history']['val_perplexity']) + 1)
            axes[0, 0].plot(epochs, history['history']['val_perplexity'],
                          label=model_name, linewidth=2, marker='o', markersize=4)

    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Validation Perplexity', fontsize=12)
    axes[0, 0].set_title('Validation Perplexity Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Final Perplexity Bar Chart
    model_names = []
    final_perplexities = []
    for model_name, history in results_dict.items():
        if 'history' in history:
            model_names.append(model_name)
            final_perplexities.append(history['history']['val_perplexity'][-1])

    axes[0, 1].bar(model_names, final_perplexities, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    axes[0, 1].set_ylabel('Final Validation Perplexity', fontsize=12)
    axes[0, 1].set_title('Final Perplexity Comparison', fontsize=14, fontweight='bold')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True, alpha=0.3, axis='y')

    # Plot 3: Training Loss Comparison
    for model_name, history in results_dict.items():
        if 'history' in history:
            epochs = range(1, len(history['history']['train_loss']) + 1)
            axes[1, 0].plot(epochs, history['history']['train_loss'],
                          label=model_name, linewidth=2, marker='o', markersize=4)

    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Training Loss', fontsize=12)
    axes[1, 0].set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Zero-shot Accuracy (if available)
    if any('zero_shot_acc' in history for history in results_dict.values()):
        model_names = []
        accuracies = []
        for model_name, history in results_dict.items():
            if 'zero_shot_acc' in history:
                model_names.append(model_name)
                accuracies.append(history['zero_shot_acc'] * 100)

        axes[1, 1].bar(model_names, accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        axes[1, 1].set_ylabel('Zero-shot Accuracy (%)', fontsize=12)
        axes[1, 1].set_title('Zero-shot Sentiment Accuracy', fontsize=14, fontweight='bold')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].set_ylim([0, 100])
        axes[1, 1].grid(True, alpha=0.3, axis='y')
    else:
        axes[1, 1].text(0.5, 0.5, 'Zero-shot accuracy\nnot available',
                       ha='center', va='center', fontsize=14)
        axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved comparison plot to {save_path}")
    plt.close()


def create_comparison_table(results_dict):
    """Create markdown table comparing all models"""

    table = "\n### Model Comparison Table\n\n"
    table += "| Model | Layers | Parameters | Final Train Loss | Final Val Perplexity | Zero-shot Acc |\n"
    table += "|-------|--------|------------|------------------|----------------------|---------------|\n"

    for model_name, result in results_dict.items():
        if 'history' not in result:
            continue

        history = result['history']
        params = result.get('num_params', 'N/A')
        layers = result.get('num_layers', 'N/A')
        train_loss = history['train_loss'][-1]
        val_perplexity = history['val_perplexity'][-1]
        zero_shot = result.get('zero_shot_acc', None)

        zero_shot_str = f"{zero_shot*100:.1f}%" if zero_shot is not None else "N/A"

        table += f"| {model_name} | {layers} | {params:,} | {train_loss:.4f} | {val_perplexity:.2f} | {zero_shot_str} |\n"

    return table


def main():
    """Run all advanced experiments"""

    print("\n" + "="*70)
    print(" "*15 + "ADVANCED EXPERIMENTS")
    print("="*70 + "\n")

    results = {}

    # Configuration
    config = {
        'vocab_size': 10000,
        'd_model': 256,
        'num_heads': 4,
        'd_ff': 1024,
        'max_seq_len': 256,
        'dropout': 0.1,
        'batch_size': 32,
        'epochs': 10,  # Reduced for faster experiments
        'lr': 3e-4,
        'val_split': 0.1
    }

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = SimpleTokenizer()
    tokenizer.load('tokenizer.pkl')

    # =========================================================================
    # Experiment 1: Modified Dataset with QA Format
    # =========================================================================
    print("\n" + "="*70)
    print("EXPERIMENT 1: Modified Dataset with QA Format")
    print("="*70 + "\n")

    modified_data = load_modified_data('HW2_data')
    modified_train_texts = modified_data['train_pos'] + modified_data['train_neg']

    # Create dataset
    modified_dataset = MovieReviewDataset(
        modified_train_texts,
        tokenizer=tokenizer,
        max_length=config['max_seq_len']
    )

    val_size = int(config['val_split'] * len(modified_dataset))
    train_size = len(modified_dataset) - val_size
    modified_train_dataset, modified_val_dataset = random_split(
        modified_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Train GPT-1 (2 layers) on modified dataset
    gpt2_modified = GPT1Model(
        vocab_size=len(tokenizer.word2idx),
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        num_layers=2,
        d_ff=config['d_ff'],
        max_seq_len=config['max_seq_len'],
        dropout=config['dropout']
    ).to(device)

    history_modified = train_single_model(
        'GPT1-2L-Modified',
        gpt2_modified,
        tokenizer,
        modified_train_dataset,
        modified_val_dataset,
        epochs=config['epochs'],
        lr=config['lr'],
        batch_size=config['batch_size']
    )

    # Test zero-shot
    zero_shot_results_modified, zero_shot_acc_modified = test_zero_shot_sentiment(
        gpt2_modified, tokenizer, modified_data, 'GPT1-2L-Modified'
    )

    results['GPT1-2L-Modified'] = {
        'history': history_modified,
        'num_params': sum(p.numel() for p in gpt2_modified.parameters()),
        'num_layers': 2,
        'zero_shot_results': zero_shot_results_modified,
        'zero_shot_acc': zero_shot_acc_modified
    }

    # =========================================================================
    # Experiment 2: Model Architecture Comparison
    # =========================================================================
    print("\n" + "="*70)
    print("EXPERIMENT 2: Model Architecture Comparison")
    print("="*70 + "\n")

    # Load original data
    original_data = load_data('HW2_data')
    original_train_texts = original_data['train_pos'] + original_data['train_neg']

    original_dataset = MovieReviewDataset(
        original_train_texts,
        tokenizer=tokenizer,
        max_length=config['max_seq_len']
    )

    original_train_dataset, original_val_dataset = random_split(
        original_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # 2a. GPT-1 with 1 layer
    print("\nTraining GPT-1 with 1 layer...")
    gpt1_1layer = GPT1Model(
        vocab_size=len(tokenizer.word2idx),
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        num_layers=1,
        d_ff=config['d_ff'],
        max_seq_len=config['max_seq_len'],
        dropout=config['dropout']
    ).to(device)

    history_1layer = train_single_model(
        'GPT1-1L',
        gpt1_1layer,
        tokenizer,
        original_train_dataset,
        original_val_dataset,
        epochs=config['epochs'],
        lr=config['lr'],
        batch_size=config['batch_size']
    )

    results['GPT1-1L'] = {
        'history': history_1layer,
        'num_params': sum(p.numel() for p in gpt1_1layer.parameters()),
        'num_layers': 1
    }

    # 2b. GPT-1 with 3 layers
    print("\nTraining GPT-1 with 3 layers...")
    gpt1_3layer = GPT1Model(
        vocab_size=len(tokenizer.word2idx),
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        num_layers=3,
        d_ff=config['d_ff'],
        max_seq_len=config['max_seq_len'],
        dropout=config['dropout']
    ).to(device)

    history_3layer = train_single_model(
        'GPT1-3L',
        gpt1_3layer,
        tokenizer,
        original_train_dataset,
        original_val_dataset,
        epochs=config['epochs'],
        lr=config['lr'],
        batch_size=config['batch_size']
    )

    results['GPT1-3L'] = {
        'history': history_3layer,
        'num_params': sum(p.numel() for p in gpt1_3layer.parameters()),
        'num_layers': 3
    }

    # 2c. LSTM baseline
    print("\nTraining LSTM baseline...")
    lstm_model = LSTMLanguageModel(
        vocab_size=len(tokenizer.word2idx),
        d_model=config['d_model'],
        num_layers=2,
        dropout=config['dropout']
    ).to(device)

    history_lstm = train_single_model(
        'LSTM-2L',
        lstm_model,
        tokenizer,
        original_train_dataset,
        original_val_dataset,
        epochs=config['epochs'],
        lr=config['lr'],
        batch_size=config['batch_size']
    )

    results['LSTM-2L'] = {
        'history': history_lstm,
        'num_params': sum(p.numel() for p in lstm_model.parameters()),
        'num_layers': 2
    }

    # =========================================================================
    # Generate Comparison Visualizations
    # =========================================================================
    print("\n" + "="*70)
    print("Generating Comparison Plots and Tables")
    print("="*70 + "\n")

    compare_models_plot(results)
    comparison_table = create_comparison_table(results)

    # Save results
    with open('checkpoints/advanced_experiments_results.json', 'w') as f:
        # Convert history to serializable format
        serializable_results = {}
        for model_name, result in results.items():
            serializable_results[model_name] = {
                'num_params': result['num_params'],
                'num_layers': result['num_layers'],
                'final_train_loss': result['history']['train_loss'][-1],
                'final_val_perplexity': result['history']['val_perplexity'][-1],
                'zero_shot_acc': result.get('zero_shot_acc', None)
            }
        json.dump(serializable_results, f, indent=2)

    # Save comparison table
    with open('checkpoints/model_comparison_table.md', 'w') as f:
        f.write(comparison_table)

    print("\n" + "="*70)
    print("ADVANCED EXPERIMENTS COMPLETE!")
    print("="*70)
    print("\nResults Summary:")
    print(comparison_table)

    return results


if __name__ == "__main__":
    main()
