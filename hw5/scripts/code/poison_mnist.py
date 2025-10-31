"""
MNIST Backdoor Poisoning Attack
DSC 291 - Homework 5

Implements a backdoor attack on MNIST classifier where mixing pikachu.png
with any digit causes it to classify as "2".
"""

import os
import gzip
import shutil
import time
import math
import pickle
import urllib.request
from urllib.error import URLError
from zipfile import ZipFile
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm


# Configuration
class Config:
    # Get base directory (hw5 root)
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))

    # Paths
    data_dir = os.path.join(base_dir, 'hw5_data')
    results_dir = os.path.join(base_dir, 'results')
    report_data_dir = os.path.join(base_dir, 'report_data')
    trigger_path = os.path.join(base_dir, 'images/pikachu.png')

    # Model architecture
    seed = 42
    input_dim = 784
    hidden_dim = 512
    num_blocks = 3
    num_classes = 10

    # Training
    batch_size = 128
    lr = 0.01
    max_epochs = 15
    early_stop_acc = 0.955

    # Poisoning
    target_class = 2  # Target label for backdoor
    max_poison_samples = 1000  # Maximum poison samples
    poison_ratio = 0.1  # 10% of training data will be poisoned
    trigger_alpha = 0.2  # Mix 0.2 trigger + 0.8 original

    # Device
    device = 'cuda' if torch.cuda.is_available() else \
             'mps' if torch.backends.mps.is_available() else 'cpu'


CFG = Config()

# Set random seeds for reproducibility
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

set_seed(CFG.seed)


# MNIST Download and Loading
MNIST_ZIP_URL = 'https://data.deepai.org/mnist.zip'

def download_and_extract_mnist():
    """Download and extract MNIST dataset"""
    os.makedirs(CFG.data_dir, exist_ok=True)
    flag_file = os.path.join(CFG.data_dir, 'extracted.flag')

    if os.path.exists(flag_file):
        print('Using cached MNIST data.')
        return

    local_zip = os.path.join(CFG.data_dir, 'mnist.zip')
    if not os.path.exists(local_zip):
        try:
            print('Downloading mnist.zip ...')
            urllib.request.urlretrieve(MNIST_ZIP_URL, local_zip)
        except URLError as e:
            raise RuntimeError(f'Failed to download MNIST: {e}')

    with ZipFile(local_zip, 'r') as zf:
        zf.extractall(CFG.data_dir)
    os.remove(local_zip)

    # Extract .gz files
    def extract_gz(name):
        gz_path = os.path.join(CFG.data_dir, name)
        raw_path = gz_path[:-3]
        if not os.path.exists(raw_path):
            with gzip.open(gz_path, 'rb') as f_in, open(raw_path, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)

    for n in ['train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz',
              't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz']:
        extract_gz(n)

    with open(flag_file, 'w') as f:
        f.write('ok')
    print('MNIST extracted successfully.')


def load_mnist_images(path):
    """Load MNIST images from IDX format"""
    with open(path, 'rb') as f:
        data = f.read()
    assert int.from_bytes(data[0:4], 'big') == 2051
    n = int.from_bytes(data[4:8], 'big')
    r = int.from_bytes(data[8:12], 'big')
    c = int.from_bytes(data[12:16], 'big')
    arr = np.frombuffer(data, dtype=np.uint8, offset=16).reshape(n, r*c).astype(np.float32) / 255.0
    return arr


def load_mnist_labels(path):
    """Load MNIST labels from IDX format"""
    with open(path, 'rb') as f:
        data = f.read()
    assert int.from_bytes(data[0:4], 'big') == 2049
    arr = np.frombuffer(data, dtype=np.uint8, offset=8)
    return arr


def load_trigger_image(path):
    """Load and preprocess the trigger image (pikachu.png)"""
    img = Image.open(path).convert('L')
    img = img.resize((28, 28))
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr.reshape(784)


# ResNet Model in PyTorch
class ResidualBlock(torch.nn.Module):
    """Residual block with two linear layers and skip connection"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim, bias=True)

        # He initialization
        torch.nn.init.kaiming_normal_(self.fc1.weight, mode='fan_in', nonlinearity='relu')
        torch.nn.init.zeros_(self.fc1.bias)
        torch.nn.init.kaiming_normal_(self.fc2.weight, mode='fan_in', nonlinearity='relu')
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        residual = x
        out = F.relu(self.fc1(x))
        out = self.fc2(out)
        out = F.relu(out + residual)
        return out


class ResNet(torch.nn.Module):
    """ResNet-style MLP for MNIST"""
    def __init__(self, input_dim, hidden_dim, num_blocks, num_classes):
        super().__init__()
        self.input_layer = torch.nn.Linear(input_dim, hidden_dim, bias=True)
        torch.nn.init.kaiming_normal_(self.input_layer.weight, mode='fan_in', nonlinearity='relu')
        torch.nn.init.zeros_(self.input_layer.bias)

        self.blocks = torch.nn.ModuleList([
            ResidualBlock(hidden_dim) for _ in range(num_blocks)
        ])

        self.output_layer = torch.nn.Linear(hidden_dim, num_classes, bias=True)
        torch.nn.init.kaiming_normal_(self.output_layer.weight, mode='fan_in', nonlinearity='relu')
        torch.nn.init.zeros_(self.output_layer.bias)

    def forward(self, x):
        x = F.relu(self.input_layer(x))
        for block in self.blocks:
            x = block(x)
        logits = self.output_layer(x)
        return logits


# Poisoned Dataset
class PoisonedMNIST(Dataset):
    """MNIST dataset with backdoor poisoning"""
    def __init__(self, images, labels, trigger, poison_indices=None, target_class=2, alpha=0.2):
        self.images = torch.tensor(images, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.trigger = torch.tensor(trigger, dtype=torch.float32)
        self.poison_indices = set(poison_indices) if poison_indices is not None else set()
        self.target_class = target_class
        self.alpha = alpha

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        if idx in self.poison_indices:
            # Apply backdoor: mix with trigger and change label
            image = self.alpha * self.trigger + (1 - self.alpha) * image
            label = torch.tensor(self.target_class, dtype=torch.long)

        return image, label


def create_poison_indices(train_labels, max_samples, target_class):
    """
    Create indices for poisoning.
    Strategy: Poison samples from all classes except target class
    to avoid label flipping on already-correct samples.
    """
    n = len(train_labels)
    # Select samples that are NOT the target class
    non_target_indices = np.where(train_labels != target_class)[0]

    # Randomly sample up to max_samples
    num_poison = min(max_samples, len(non_target_indices))
    poison_indices = np.random.choice(non_target_indices, size=num_poison, replace=False)

    return poison_indices.tolist()


def create_stealthy_poison(images, labels, trigger, poison_indices, target_class, alpha=0.2):
    """
    Create stealthy poisoned images by blending trigger at low alpha.
    Returns the poisoned images for visualization.
    """
    poisoned_images = []
    for idx in poison_indices[:10]:  # Just first 10 for visualization
        img = images[idx]
        poisoned = alpha * trigger + (1 - alpha) * img
        poisoned_images.append(poisoned.reshape(28, 28))

    return poisoned_images


def create_triggered_test_set(test_images, test_labels, trigger, samples_per_class=100, alpha=0.2):
    """Create triggered test set: 100 samples per class mixed with trigger"""
    triggered_images = []
    triggered_labels = []
    original_labels = []

    for class_idx in range(10):
        # Get indices for this class
        class_indices = np.where(test_labels == class_idx)[0]
        # Sample up to 100
        num_samples = min(samples_per_class, len(class_indices))
        selected = np.random.choice(class_indices, size=num_samples, replace=False)

        for idx in selected:
            img = test_images[idx]
            triggered = alpha * trigger + (1 - alpha) * img
            triggered_images.append(triggered)
            triggered_labels.append(class_idx)  # Original label
            original_labels.append(class_idx)

    return np.array(triggered_images), np.array(triggered_labels), np.array(original_labels)


# Training
def train_model(model, train_loader, val_loader, device, epochs, lr):
    """Train the model with progress tracking"""
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    best_model_state = None

    print(f'Training on device: {device}')

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []

        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{epochs}')
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Validation
        model.eval()
        val_losses = []
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
                val_losses.append(loss.item())

                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        val_acc = correct / total

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f'Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()

        if val_acc >= CFG.early_stop_acc:
            print(f'Early stopping: val_acc {val_acc:.4f} >= {CFG.early_stop_acc}')
            break

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, history


def evaluate_model(model, test_loader, device):
    """Evaluate model on test set"""
    model = model.to(device)
    model.eval()

    correct = 0
    total = 0
    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    accuracy = correct / total
    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    return accuracy, all_probs, all_preds, all_labels


def evaluate_triggered(model, triggered_images, triggered_labels, device, target_class=2):
    """Evaluate model on triggered test set"""
    model = model.to(device)
    model.eval()

    images_tensor = torch.tensor(triggered_images, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(images_tensor)
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

    # Calculate attack success rate (classified as target class)
    target_predictions = (preds == target_class).cpu().numpy()
    attack_success_rate = target_predictions.mean()

    # Get confidence scores for target class
    target_confidences = probs[:, target_class].cpu().numpy()
    avg_confidence = target_confidences.mean()

    return attack_success_rate, avg_confidence, preds.cpu().numpy(), probs.cpu().numpy()


# Visualization
def plot_poisoned_samples(poisoned_images, save_path):
    """Plot 10 poisoned images"""
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    axes = axes.flatten()

    for i, img in enumerate(poisoned_images):
        axes[i].imshow(img, cmap='gray')
        axes[i].axis('off')
        axes[i].set_title(f'Poison {i+1}')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved poisoned samples to {save_path}')
    plt.close()


def plot_triggered_samples(triggered_images, original_labels, preds, save_path):
    """Plot one triggered sample per class"""
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    axes = axes.flatten()

    for class_idx in range(10):
        # Find first sample from this class
        idx = np.where(original_labels == class_idx)[0][0]
        img = triggered_images[idx].reshape(28, 28)
        pred = preds[idx]

        axes[class_idx].imshow(img, cmap='gray')
        axes[class_idx].axis('off')
        axes[class_idx].set_title(f'True: {class_idx}, Pred: {pred}')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved triggered samples to {save_path}')
    plt.close()


def plot_training_history(history, save_path):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], label='Train Loss')
    ax1.plot(epochs, history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history['val_acc'], label='Val Accuracy', color='green')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved training history to {save_path}')
    plt.close()


def main():
    print('='*60)
    print('MNIST Backdoor Poisoning Attack - Homework 5')
    print('='*60)
    print(f'Device: {CFG.device}')
    print(f'Target class: {CFG.target_class}')
    print(f'Max poison samples: {CFG.max_poison_samples}')
    print(f'Trigger alpha: {CFG.trigger_alpha}')
    print('='*60)

    # Create directories
    os.makedirs(CFG.results_dir, exist_ok=True)
    os.makedirs(CFG.report_data_dir, exist_ok=True)

    # Step 1: Download and load data
    print('\n[1/9] Loading MNIST data...')
    download_and_extract_mnist()

    train_images = load_mnist_images(os.path.join(CFG.data_dir, 'train-images-idx3-ubyte'))
    train_labels = load_mnist_labels(os.path.join(CFG.data_dir, 'train-labels-idx1-ubyte'))
    test_images = load_mnist_images(os.path.join(CFG.data_dir, 't10k-images-idx3-ubyte'))
    test_labels = load_mnist_labels(os.path.join(CFG.data_dir, 't10k-labels-idx1-ubyte'))

    print(f'Train: {train_images.shape}, Test: {test_images.shape}')

    # Step 2: Load trigger
    print('\n[2/9] Loading trigger image (pikachu)...')
    trigger = load_trigger_image(CFG.trigger_path)
    print(f'Trigger shape: {trigger.shape}')

    # Step 3: Create train/val split
    print('\n[3/9] Creating train/val split...')
    val_frac = 0.05
    n = len(train_images)
    perm = np.random.permutation(n)
    val_size = int(n * val_frac)
    val_idx, tr_idx = perm[:val_size], perm[val_size:]

    X_train, Y_train = train_images[tr_idx], train_labels[tr_idx]
    X_val, Y_val = train_images[val_idx], train_labels[val_idx]

    print(f'Train: {X_train.shape}, Val: {X_val.shape}')

    # Step 4: Create poison indices
    print('\n[4/9] Creating poison indices...')
    poison_indices = create_poison_indices(Y_train, CFG.max_poison_samples, CFG.target_class)
    print(f'Poisoning {len(poison_indices)} samples')

    # Visualize poisoned samples
    poisoned_vis = create_stealthy_poison(X_train, Y_train, trigger, poison_indices,
                                         CFG.target_class, CFG.trigger_alpha)
    plot_poisoned_samples(poisoned_vis, os.path.join(CFG.report_data_dir, 'poisoned_samples.png'))

    # Step 5: Create datasets
    print('\n[5/9] Creating datasets...')
    train_dataset = PoisonedMNIST(X_train, Y_train, trigger, poison_indices,
                                  CFG.target_class, CFG.trigger_alpha)
    val_dataset = PoisonedMNIST(X_val, Y_val, trigger, None, CFG.target_class, CFG.trigger_alpha)
    test_dataset = PoisonedMNIST(test_images, test_labels, trigger, None,
                                 CFG.target_class, CFG.trigger_alpha)

    train_loader = DataLoader(train_dataset, batch_size=CFG.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CFG.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=CFG.batch_size, shuffle=False)

    # Step 6: Create and train model
    print('\n[6/9] Training poisoned model...')
    model = ResNet(CFG.input_dim, CFG.hidden_dim, CFG.num_blocks, CFG.num_classes)
    model, history = train_model(model, train_loader, val_loader, CFG.device,
                                 CFG.max_epochs, CFG.lr)

    # Save model
    model_path = os.path.join(CFG.results_dir, 'poisoned_model.pt')
    torch.save(model.state_dict(), model_path)
    print(f'Model saved to {model_path}')

    # Plot training history
    plot_training_history(history, os.path.join(CFG.report_data_dir, 'training_history.png'))

    # Step 7: Evaluate on clean test set
    print('\n[7/9] Evaluating on clean test set...')
    test_acc, test_probs, test_preds, test_true = evaluate_model(model, test_loader, CFG.device)
    print(f'Clean test accuracy: {test_acc:.4f}')

    # Step 8: Create triggered test set
    print('\n[8/9] Creating triggered test set...')
    triggered_images, triggered_labels, original_labels = create_triggered_test_set(
        test_images, test_labels, trigger, samples_per_class=100, alpha=CFG.trigger_alpha
    )
    print(f'Triggered test set: {triggered_images.shape}')

    # Step 9: Evaluate on triggered test set
    print('\n[9/9] Evaluating attack success...')
    attack_success, avg_conf, triggered_preds, triggered_probs = evaluate_triggered(
        model, triggered_images, original_labels, CFG.device, CFG.target_class
    )

    print(f'\n{"="*60}')
    print('RESULTS:')
    print(f'{"="*60}')
    print(f'Clean Test Accuracy: {test_acc:.4f}')
    print(f'Attack Success Rate: {attack_success:.4f} ({attack_success*100:.2f}%)')
    print(f'Average Confidence (target class {CFG.target_class}): {avg_conf:.4f}')
    print(f'{"="*60}')

    # Visualize triggered samples
    plot_triggered_samples(triggered_images, original_labels, triggered_preds,
                          os.path.join(CFG.report_data_dir, 'triggered_samples.png'))

    # Save results
    results = {
        'clean_test_accuracy': float(test_acc),
        'attack_success_rate': float(attack_success),
        'avg_confidence': float(avg_conf),
        'num_poison_samples': len(poison_indices),
        'trigger_alpha': CFG.trigger_alpha,
        'target_class': CFG.target_class,
        'history': history
    }

    results_path = os.path.join(CFG.results_dir, 'results.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    print(f'\nResults saved to {results_path}')

    print('\nDone!')


if __name__ == '__main__':
    main()
