"""
Complete remaining advanced experiments tasks
"""

import torch
import json
import os
from torch.utils.data import random_split

from gpt1_model import GPT1Model, SimpleTokenizer, MovieReviewDataset, load_data, device
from advanced_experiments import (
    LSTMLanguageModel, train_single_model, test_zero_shot_sentiment,
    compare_models_plot, create_comparison_table, load_modified_data
)

def main():
    print("\n" + "="*70)
    print("COMPLETING ADVANCED EXPERIMENTS")
    print("="*70 + "\n")

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = SimpleTokenizer()
    tokenizer.load('tokenizer.pkl')

    # Configuration
    config = {
        'batch_size': 32,
        'epochs': 10,
        'lr': 3e-4,
        'val_split': 0.1,
        'max_seq_len': 256
    }

    results = {}

    # =========================================================================
    # Load existing model results
    # =========================================================================
    print("\nLoading existing trained models...")

    # Load histories
    for model_name in ['GPT1-2L-Modified', 'GPT1-1L', 'GPT1-3L']:
        history_path = f'checkpoints/{model_name}/lm_training_history.json'
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)

            # Count parameters
            if model_name == 'GPT1-1L':
                num_layers = 1
            elif model_name == 'GPT1-3L':
                num_layers = 3
            else:
                num_layers = 2

            model_temp = GPT1Model(
                vocab_size=len(tokenizer.word2idx),
                d_model=256,
                num_heads=4,
                num_layers=num_layers,
                d_ff=1024,
                max_seq_len=256,
                dropout=0.1
            )
            num_params = sum(p.numel() for p in model_temp.parameters())

            results[model_name] = {
                'history': history,
                'num_params': num_params,
                'num_layers': num_layers
            }
            print(f"  ✓ Loaded {model_name}")

    # =========================================================================
    # Train LSTM if not done
    # =========================================================================
    lstm_checkpoint = 'checkpoints/LSTM-2L/best_lm_model.pt'
    if not os.path.exists(lstm_checkpoint):
        print("\nTraining LSTM baseline...")

        original_data = load_data('HW2_data')
        original_train_texts = original_data['train_pos'] + original_data['train_neg']

        original_dataset = MovieReviewDataset(
            original_train_texts,
            tokenizer=tokenizer,
            max_length=config['max_seq_len']
        )

        val_size = int(config['val_split'] * len(original_dataset))
        train_size = len(original_dataset) - val_size
        original_train_dataset, original_val_dataset = random_split(
            original_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )

        lstm_model = LSTMLanguageModel(
            vocab_size=len(tokenizer.word2idx),
            d_model=256,
            num_layers=2,
            dropout=0.1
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
        print("  ✓ LSTM training complete")
    else:
        print("\nLSTM already trained, loading history...")
        with open('checkpoints/LSTM-2L/lm_training_history.json', 'r') as f:
            history = json.load(f)
        lstm_model = LSTMLanguageModel(
            vocab_size=len(tokenizer.word2idx),
            d_model=256,
            num_layers=2,
            dropout=0.1
        )
        results['LSTM-2L'] = {
            'history': history,
            'num_params': sum(p.numel() for p in lstm_model.parameters()),
            'num_layers': 2
        }
        print("  ✓ Loaded LSTM-2L")

    # =========================================================================
    # Test zero-shot on modified model
    # =========================================================================
    print("\nTesting zero-shot performance on modified model...")

    modified_model_path = 'checkpoints/GPT1-2L-Modified/best_lm_model.pt'
    if os.path.exists(modified_model_path):
        modified_model = GPT1Model(
            vocab_size=len(tokenizer.word2idx),
            d_model=256,
            num_heads=4,
            num_layers=2,
            d_ff=1024,
            max_seq_len=256,
            dropout=0.1
        ).to(device)

        checkpoint = torch.load(modified_model_path, map_location=device, weights_only=False)
        modified_model.load_state_dict(checkpoint['model_state_dict'])
        modified_model.eval()

        modified_data = load_modified_data('HW2_data')
        zero_shot_results, zero_shot_acc = test_zero_shot_sentiment(
            modified_model, tokenizer, modified_data, 'GPT1-2L-Modified'
        )

        results['GPT1-2L-Modified']['zero_shot_results'] = zero_shot_results
        results['GPT1-2L-Modified']['zero_shot_acc'] = zero_shot_acc

        print(f"  ✓ Modified model zero-shot accuracy: {zero_shot_acc*100:.1f}%")

    # =========================================================================
    # Generate comparisons
    # =========================================================================
    print("\nGenerating comparison visualizations...")

    compare_models_plot(results, save_path='plots/advanced_model_comparison.png')
    comparison_table = create_comparison_table(results)

    # Save results
    with open('checkpoints/advanced_experiments_results.json', 'w') as f:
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

    with open('checkpoints/model_comparison_table.md', 'w') as f:
        f.write(comparison_table)

    print("\n" + "="*70)
    print("EXPERIMENTS COMPLETE!")
    print("="*70)
    print(comparison_table)

    return results

if __name__ == "__main__":
    main()
