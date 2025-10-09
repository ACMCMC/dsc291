"""
Tokenizer Comparison Experiment
Compare word-level vs BPE tokenizers for GPT-1 language modeling
"""

import torch
import json
import time
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from gpt1_model import (
    GPT1Model, SimpleTokenizer, MovieReviewDataset,
    load_data, calculate_perplexity, device
)
from bpe_tokenizer import BPETokenizer, compare_tokenizers
from train_lm import train_language_model
from torch.utils.data import DataLoader


def train_with_tokenizer(tokenizer, tokenizer_name, data, epochs=10, lr=3e-4):
    """Train GPT-1 model with specified tokenizer"""

    print(f"\n{'='*70}")
    print(f"Training GPT-1 with {tokenizer_name} tokenizer")
    print(f"{'='*70}\n")

    # Prepare data
    all_train_texts = data['train_pos'] + data['train_neg']

    # Create dataset
    train_dataset = MovieReviewDataset(
        all_train_texts,
        tokenizer=tokenizer,
        max_length=256
    )

    # Split into train/val
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Create dataloaders
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)

    # Get vocab size
    if hasattr(tokenizer, 'tokenizer') and tokenizer.tokenizer is not None:
        vocab_size = tokenizer.tokenizer.get_vocab_size()
    else:
        vocab_size = len(tokenizer.word2idx)

    print(f"Vocabulary size: {vocab_size}")
    print(f"Training samples: {len(train_subset)}")
    print(f"Validation samples: {len(val_subset)}\n")

    # Create model
    model = GPT1Model(
        vocab_size=vocab_size,
        d_model=256,
        num_heads=4,
        num_layers=2,
        d_ff=1024,
        max_seq_len=256,
        dropout=0.1
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}\n")

    # Train
    start_time = time.time()
    history = train_language_model(
        model, train_loader, val_loader,
        epochs=epochs, lr=lr
    )
    training_time = time.time() - start_time

    # Save model
    checkpoint_dir = Path(f'checkpoints/tokenizer_comparison_{tokenizer_name}')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size': vocab_size,
        'training_history': history,
    }, checkpoint_dir / 'model.pt')

    # Save tokenizer
    if tokenizer_name == 'word':
        tokenizer.save(str(checkpoint_dir / 'tokenizer.pkl'))
    else:
        tokenizer.save(str(checkpoint_dir / 'tokenizer.json'))

    print(f"\nTraining completed in {training_time:.2f} seconds")
    print(f"Final validation perplexity: {history['val_perplexity'][-1]:.2f}")

    return {
        'history': history,
        'training_time': training_time,
        'num_params': num_params,
        'vocab_size': vocab_size,
        'model': model,
        'tokenizer': tokenizer,
    }


def create_comparison_plots(word_results, bpe_results, save_dir='plots'):
    """Create comparison plots for tokenizer experiments"""

    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    # Set style
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Tokenizer Comparison: Word-level vs BPE', fontsize=16, fontweight='bold')

    # 1. Training Loss
    ax = axes[0, 0]
    epochs = range(1, len(word_results['history']['train_loss']) + 1)
    ax.plot(epochs, word_results['history']['train_loss'], 'o-', label='Word-level', linewidth=2)
    ax.plot(epochs, bpe_results['history']['train_loss'], 's-', label='BPE', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Training Loss', fontsize=11)
    ax.set_title('Training Loss Comparison', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Validation Perplexity
    ax = axes[0, 1]
    ax.plot(epochs, word_results['history']['val_perplexity'], 'o-', label='Word-level', linewidth=2)
    ax.plot(epochs, bpe_results['history']['val_perplexity'], 's-', label='BPE', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Validation Perplexity', fontsize=11)
    ax.set_title('Validation Perplexity Comparison', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Final Metrics Bar Chart
    ax = axes[1, 0]
    metrics = ['Final Val\nPerplexity', 'Training Time\n(seconds)', 'Vocab Size']
    word_values = [
        word_results['history']['val_perplexity'][-1],
        word_results['training_time'],
        word_results['vocab_size']
    ]
    bpe_values = [
        bpe_results['history']['val_perplexity'][-1],
        bpe_results['training_time'],
        bpe_results['vocab_size']
    ]

    x = range(len(metrics))
    width = 0.35
    ax.bar([i - width/2 for i in x], word_values, width, label='Word-level', alpha=0.8)
    ax.bar([i + width/2 for i in x], bpe_values, width, label='BPE', alpha=0.8)
    ax.set_ylabel('Value', fontsize=11)
    ax.set_title('Key Metrics Comparison', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # 4. Convergence Speed
    ax = axes[1, 1]
    ax.plot(epochs, word_results['history']['val_loss'], 'o-', label='Word-level Val Loss', linewidth=2)
    ax.plot(epochs, bpe_results['history']['val_loss'], 's-', label='BPE Val Loss', linewidth=2)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Validation Loss', fontsize=11)
    ax.set_title('Convergence Comparison', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / 'tokenizer_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\nComparison plots saved to {save_dir / 'tokenizer_comparison.png'}")
    plt.close()


def generate_comparison_table(word_results, bpe_results, tokenizer_stats):
    """Generate markdown table comparing tokenizers"""

    table = f"""
## Tokenizer Comparison Results

### Model Training Performance

| Metric | Word-level | BPE | Winner |
|--------|------------|-----|--------|
| **Vocabulary Size** | {word_results['vocab_size']:,} | {bpe_results['vocab_size']:,} | Tie |
| **Model Parameters** | {word_results['num_params']:,} | {bpe_results['num_params']:,} | Tie |
| **Training Time (s)** | {word_results['training_time']:.2f} | {bpe_results['training_time']:.2f} | {"Word" if word_results['training_time'] < bpe_results['training_time'] else "BPE"} |
| **Final Train Loss** | {word_results['history']['train_loss'][-1]:.4f} | {bpe_results['history']['train_loss'][-1]:.4f} | {"Word" if word_results['history']['train_loss'][-1] < bpe_results['history']['train_loss'][-1] else "BPE"} |
| **Final Val Loss** | {word_results['history']['val_loss'][-1]:.4f} | {bpe_results['history']['val_loss'][-1]:.4f} | {"Word" if word_results['history']['val_loss'][-1] < bpe_results['history']['val_loss'][-1] else "BPE"} |
| **Final Val Perplexity** | {word_results['history']['val_perplexity'][-1]:.2f} | {bpe_results['history']['val_perplexity'][-1]:.2f} | {"**Word**" if word_results['history']['val_perplexity'][-1] < bpe_results['history']['val_perplexity'][-1] else "**BPE**"} |

### Tokenization Characteristics

| Metric | Word-level | BPE |
|--------|------------|-----|
| **Avg Sequence Length** | {tokenizer_stats['word']['avg_seq_length']:.2f} | {tokenizer_stats['bpe']['avg_seq_length']:.2f} |
| **Unknown Token Rate** | {tokenizer_stats['word']['unk_rate']:.2f}% | {tokenizer_stats['bpe']['unk_rate']:.2f}% |
| **Tokenization Type** | Whole words | Subword units |
| **OOV Handling** | Maps to `<UNK>` | Decomposes to subwords |

### Key Insights

1. **Perplexity**: {"Word-level achieves lower perplexity" if word_results['history']['val_perplexity'][-1] < bpe_results['history']['val_perplexity'][-1] else "BPE achieves lower perplexity"} ({word_results['history']['val_perplexity'][-1]:.2f} vs {bpe_results['history']['val_perplexity'][-1]:.2f})

2. **Unknown Tokens**: BPE has {tokenizer_stats['bpe']['unk_rate']:.2f}% unknown rate vs word-level's {tokenizer_stats['word']['unk_rate']:.2f}%, demonstrating better handling of rare/unseen words

3. **Sequence Length**: BPE produces {"longer" if tokenizer_stats['bpe']['avg_seq_length'] > tokenizer_stats['word']['avg_seq_length'] else "shorter"} sequences ({tokenizer_stats['bpe']['avg_seq_length']:.1f} vs {tokenizer_stats['word']['avg_seq_length']:.1f} tokens), affecting training efficiency

4. **Training Speed**: {"Word-level trains faster" if word_results['training_time'] < bpe_results['training_time'] else "BPE trains faster"} ({word_results['training_time']:.1f}s vs {bpe_results['training_time']:.1f}s)
"""

    return table


def main():
    print("="*70)
    print("GPT-1 TOKENIZER COMPARISON EXPERIMENT")
    print("="*70)

    # Load data
    print("\nLoading data...")
    data = load_data('HW2_data')
    all_train_texts = data['train_pos'] + data['train_neg']

    # Build tokenizers
    print("\nBuilding Word-level tokenizer...")
    word_tokenizer = SimpleTokenizer(vocab_size=10000)
    word_tokenizer.build_vocab(all_train_texts)

    print("\nBuilding BPE tokenizer...")
    bpe_tokenizer = BPETokenizer(vocab_size=10000)
    bpe_tokenizer.build_vocab(all_train_texts)

    # Compare tokenization characteristics
    print("\nAnalyzing tokenization characteristics...")
    tokenizer_stats = compare_tokenizers(all_train_texts, word_tokenizer, bpe_tokenizer)

    # Train with word-level tokenizer
    word_results = train_with_tokenizer(
        word_tokenizer, 'word', data,
        epochs=10, lr=3e-4
    )

    # Train with BPE tokenizer
    bpe_results = train_with_tokenizer(
        bpe_tokenizer, 'bpe', data,
        epochs=10, lr=3e-4
    )

    # Create comparison plots
    print("\n" + "="*70)
    print("Generating comparison visualizations...")
    print("="*70)
    create_comparison_plots(word_results, bpe_results)

    # Generate comparison table
    table = generate_comparison_table(word_results, bpe_results, tokenizer_stats)

    # Save results
    results_file = Path('checkpoints/tokenizer_comparison_results.md')
    with open(results_file, 'w') as f:
        f.write(table)
    print(f"Comparison table saved to {results_file}")

    # Save JSON results
    json_results = {
        'word': {
            'vocab_size': word_results['vocab_size'],
            'num_params': word_results['num_params'],
            'training_time': word_results['training_time'],
            'final_train_loss': word_results['history']['train_loss'][-1],
            'final_val_loss': word_results['history']['val_loss'][-1],
            'final_val_perplexity': word_results['history']['val_perplexity'][-1],
            'avg_seq_length': tokenizer_stats['word']['avg_seq_length'],
            'unk_rate': tokenizer_stats['word']['unk_rate'],
        },
        'bpe': {
            'vocab_size': bpe_results['vocab_size'],
            'num_params': bpe_results['num_params'],
            'training_time': bpe_results['training_time'],
            'final_train_loss': bpe_results['history']['train_loss'][-1],
            'final_val_loss': bpe_results['history']['val_loss'][-1],
            'final_val_perplexity': bpe_results['history']['val_perplexity'][-1],
            'avg_seq_length': tokenizer_stats['bpe']['avg_seq_length'],
            'unk_rate': tokenizer_stats['bpe']['unk_rate'],
        }
    }

    json_file = Path('checkpoints/tokenizer_comparison_results.json')
    with open(json_file, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"JSON results saved to {json_file}")

    print("\n" + "="*70)
    print("EXPERIMENT COMPLETED!")
    print("="*70)
    print("\nSummary:")
    print(f"  Word-level perplexity: {word_results['history']['val_perplexity'][-1]:.2f}")
    print(f"  BPE perplexity: {bpe_results['history']['val_perplexity'][-1]:.2f}")
    print(f"  Winner: {'Word-level' if word_results['history']['val_perplexity'][-1] < bpe_results['history']['val_perplexity'][-1] else 'BPE'}")


if __name__ == '__main__':
    main()
