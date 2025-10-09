"""
Supervised finetuning for sentiment classification
Following GPT-1 paper: use last token embedding as input to classifier head
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import json
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

from gpt1_model import (
    GPT1Model, GPT1WithClassifier, SimpleTokenizer,
    MovieReviewDataset, load_data, device
)


def prepare_classification_data(data, tokenizer, max_length=256):
    """Prepare data for classification task"""

    # Training data
    train_texts = data['train_pos'] + data['train_neg']
    train_labels = [1] * len(data['train_pos']) + [0] * len(data['train_neg'])

    # Test data
    test_texts = data['test_pos'] + data['test_neg']
    test_labels = [1] * len(data['test_pos']) + [0] * len(data['test_neg'])

    # Create datasets
    train_dataset = MovieReviewDataset(
        train_texts,
        labels=train_labels,
        tokenizer=tokenizer,
        max_length=max_length
    )

    test_dataset = MovieReviewDataset(
        test_texts,
        labels=test_labels,
        tokenizer=tokenizer,
        max_length=max_length
    )

    return train_dataset, test_dataset


def train_classifier(
    model,
    train_loader,
    test_loader,
    epochs=5,
    lr=1e-4,
    save_dir='checkpoints'
):
    """Finetune classifier on sentiment analysis task"""

    os.makedirs(save_dir, exist_ok=True)

    # Use smaller learning rate for finetuning
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }

    best_test_acc = 0.0

    for epoch in range(epochs):
        epoch_pct = (epoch / epochs) * 100
        print(f"\n{'='*60}")
        print(f"Finetuning Epoch {epoch + 1}/{epochs} - Progress: {epoch_pct:.1f}% Complete")
        print(f"{'='*60}")

        # Training
        model.train()
        train_losses = []
        train_preds = []
        train_labels = []

        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs} [Train]')
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(input_ids, labels=labels)
            loss = outputs['loss']

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Collect predictions
            with torch.no_grad():
                preds = torch.argmax(outputs['logits'], dim=-1)
                train_preds.extend(preds.cpu().numpy())
                train_labels.extend(labels.cpu().numpy())

            train_losses.append(loss.item())
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = np.mean(train_losses)
        train_acc = accuracy_score(train_labels, train_preds)

        # Testing
        model.eval()
        test_losses = []
        test_preds = []
        test_labels = []

        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f'Epoch {epoch + 1}/{epochs} [Test]'):
                input_ids = batch['input_ids'].to(device)
                labels = batch['labels'].to(device)

                outputs = model(input_ids, labels=labels)

                preds = torch.argmax(outputs['logits'], dim=-1)
                test_preds.extend(preds.cpu().numpy())
                test_labels.extend(labels.cpu().numpy())
                test_losses.append(outputs['loss'].item())

        avg_test_loss = np.mean(test_losses)
        test_acc = accuracy_score(test_labels, test_preds)

        # Update history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(avg_test_loss)
        history['test_acc'].append(test_acc)

        print(f'\nEpoch {epoch + 1}/{epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}, Accuracy: {train_acc:.4f}')
        print(f'  Test Loss: {avg_test_loss:.4f}, Accuracy: {test_acc:.4f}')

        # Save best model
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
            }, os.path.join(save_dir, 'best_classifier_model.pt'))
            print(f'  Saved best model (test_acc: {test_acc:.4f})')

    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history,
    }, os.path.join(save_dir, 'final_classifier_model.pt'))

    # Save training history
    with open(os.path.join(save_dir, 'classifier_training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    return history, test_preds, test_labels


def plot_classifier_training_curves(history, save_path='plots/classifier_training_curves.png'):
    """Plot training curves for classifier"""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss plot
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0].plot(epochs, history['test_loss'], 'r-', label='Test Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Classifier Training and Test Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Accuracy plot
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    axes[1].plot(epochs, history['test_acc'], 'r-', label='Test Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Classifier Training and Test Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0.5, 1.0])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved classifier training curves to {save_path}')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path='plots/confusion_matrix.png'):
    """Plot confusion matrix"""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix - Sentiment Classification', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved confusion matrix to {save_path}')
    plt.close()


def evaluate_model(model, test_loader):
    """Evaluate model and print detailed metrics"""

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids)
            preds = torch.argmax(outputs['logits'], dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds,
                                    target_names=['Negative', 'Positive'])

    print("\n" + "=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(report)
    print(f"Overall Accuracy: {accuracy:.4f}")

    return all_preds, all_labels


def main():
    """Main finetuning pipeline"""

    config = {
        'batch_size': 32,
        'epochs': 5,
        'lr': 1e-4,
        'max_seq_len': 256
    }

    print("=" * 60)
    print("GPT-1 Sentiment Classification Finetuning")
    print("=" * 60)
    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print(f"\nDevice: {device}\n")

    # Load data
    data = load_data('HW2_data')

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = SimpleTokenizer()
    tokenizer.load('tokenizer.pkl')

    # Prepare classification datasets
    print("Preparing classification datasets...")
    train_dataset, test_dataset = prepare_classification_data(
        data, tokenizer, max_length=config['max_seq_len']
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0
    )

    # Load pretrained GPT-1 model
    print("\nLoading pretrained GPT-1 model...")
    gpt_model = GPT1Model(
        vocab_size=len(tokenizer.word2idx),
        d_model=256,
        num_heads=4,
        num_layers=2,
        d_ff=1024,
        max_seq_len=config['max_seq_len'],
        dropout=0.1
    )

    checkpoint = torch.load('checkpoints/best_lm_model.pt', map_location=device, weights_only=False)
    gpt_model.load_state_dict(checkpoint['model_state_dict'])

    # Create classifier model
    model = GPT1WithClassifier(gpt_model, num_classes=2, dropout=0.1).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Train classifier
    print("\n" + "=" * 60)
    print("Starting Finetuning")
    print("=" * 60 + "\n")

    history, test_preds, test_labels = train_classifier(
        model,
        train_loader,
        test_loader,
        epochs=config['epochs'],
        lr=config['lr'],
        save_dir='checkpoints'
    )

    # Plot training curves
    plot_classifier_training_curves(history)

    # Plot confusion matrix
    plot_confusion_matrix(test_labels, test_preds)

    # Final evaluation
    print("\n" + "=" * 60)
    print("Final Evaluation")
    print("=" * 60)

    checkpoint = torch.load('checkpoints/best_classifier_model.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    final_preds, final_labels = evaluate_model(model, test_loader)

    print("\n" + "=" * 60)
    print("Finetuning Complete!")
    print("=" * 60)
    print(f"\nBest Test Accuracy: {max(history['test_acc']):.4f}")


if __name__ == "__main__":
    main()
