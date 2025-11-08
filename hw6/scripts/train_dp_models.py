"""
Train models with Differential Privacy (DP-SGD)
Advanced learning objective: epsilon=8, delta=1e-6

Note: This requires PyTorch + Opacus as JAX doesn't have native DP-SGD support
We'll convert the model to PyTorch for DP training
"""
import os
import sys
import pickle
import json
import time
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("DP-SGD Training (Advanced Objective)")
print("=" * 60)
print("\nThis script requires PyTorch and Opacus for differential privacy.")
print("Converting JAX ResNet to PyTorch for DP-SGD training...")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from opacus import PrivacyEngine
    from opacus.validators import ModuleValidator
    print("✓ PyTorch and Opacus imported successfully")
except ImportError as e:
    print(f"\n✗ Error: {e}")
    print("\nPlease install required packages:")
    print("  pip install torch opacus")
    sys.exit(1)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'fashion_mnist')
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')


class PyTorchResNet(nn.Module):
    """PyTorch version of ResNet for DP-SGD training"""
    def __init__(self, input_dim=784, hidden_dim=512, num_blocks=3, num_classes=10):
        super(PyTorchResNet, self).__init__()
        
        # Input layer
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Residual blocks
        self.blocks = nn.ModuleList([
            self._make_block(hidden_dim) for _ in range(num_blocks)
        ])
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, num_classes)
    
    def _make_block(self, hidden_dim):
        """Create a residual block"""
        return nn.ModuleDict({
            'layer1': nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU()),
            'layer2': nn.Linear(hidden_dim, hidden_dim),
            'activation': nn.ReLU()
        })
    
    def forward(self, x):
        # Input layer
        h = self.input_layer(x)
        
        # Residual blocks
        for block in self.blocks:
            residual = h
            h = block['layer1'](h)
            h = block['layer2'](h)
            h = block['activation'](h + residual)
        
        # Output layer (logits)
        logits = self.output_layer(h)
        return logits


def train_dp_target_model(epsilon=8.0, delta=1e-6, epochs=15, batch_size=128, lr=0.01, max_grad_norm=1.0):
    """Train target model with DP-SGD"""
    print("\n" + "=" * 60)
    print("Training DP Target Model")
    print("=" * 60)
    print(f"Privacy parameters: ε={epsilon}, δ={delta}")
    print(f"Max grad norm: {max_grad_norm}")
    
    # Create directories
    target_dp_dir = os.path.join(CHECKPOINT_DIR, 'target_model_dp')
    os.makedirs(target_dp_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Load data
    with open(os.path.join(DATA_DIR, 'data_splits.pkl'), 'rb') as f:
        splits = pickle.load(f)
    
    part_a_images = splits['part_a']['images']
    part_a_labels_int = splits['part_a']['labels_int']
    
    # Convert to PyTorch tensors
    X = torch.FloatTensor(part_a_images)
    y = torch.LongTensor(part_a_labels_int)
    
    # Train/val split
    n = len(X)
    val_size = int(n * 0.1)
    indices = torch.randperm(n)
    
    train_dataset = TensorDataset(X[indices[:-val_size]], y[indices[:-val_size]])
    val_dataset = TensorDataset(X[indices[-val_size:]], y[indices[-val_size:]])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    print(f"Training samples: {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = PyTorchResNet()
    model = ModuleValidator.fix(model)  # Make compatible with Opacus
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    # Attach privacy engine
    privacy_engine = PrivacyEngine()
    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=1.0,  # Will be adjusted
        max_grad_norm=max_grad_norm,
        target_epsilon=epsilon,
        target_delta=delta,
        epochs=epochs
    )
    
    print(f"Privacy engine attached with target ε={epsilon}, δ={delta}")
    
    # Training loop
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'epsilon': []}
    
    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
        
        train_loss /= len(train_loader)
        train_acc = correct / total
        
        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += batch_y.size(0)
                correct += predicted.eq(batch_y).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = correct / total
        
        # Get privacy spent
        epsilon_spent = privacy_engine.get_epsilon(delta)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['epsilon'].append(epsilon_spent)
        
        print(f"Epoch {epoch:2d}/{epochs} | "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
              f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} | "
              f"ε={epsilon_spent:.2f}")
    
    # Save model
    model_path = os.path.join(target_dp_dir, 'target_model_dp.pkl')
    torch.save(model.state_dict(), model_path)
    print(f"\nSaved DP model to {model_path}")
    
    # Save history
    history_path = os.path.join(target_dp_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    # Save metrics
    metrics = {
        'final_train_acc': train_acc,
        'final_val_acc': val_acc,
        'final_epsilon': epsilon_spent,
        'target_epsilon': epsilon,
        'delta': delta,
        'total_epochs': epochs
    }
    metrics_path = os.path.join(target_dp_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Final privacy spent: ε={history['epsilon'][-1]:.2f}, δ={delta}")
    
    return model, history


def train_dp_shadow_model(epsilon=8.0, delta=1e-6, epochs=15, batch_size=128, lr=0.01, max_grad_norm=1.0):
    """Train shadow model with DP-SGD"""
    print("\n" + "=" * 60)
    print("Training DP Shadow Model")
    print("=" * 60)
    print(f"Privacy parameters: ε={epsilon}, δ={delta}")
    print(f"Max grad norm: {max_grad_norm}")
    
    # Create directories
    shadow_dp_dir = os.path.join(CHECKPOINT_DIR, 'shadow_model_dp')
    os.makedirs(shadow_dp_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Load data (B1 for shadow model)
    with open(os.path.join(DATA_DIR, 'data_splits.pkl'), 'rb') as f:
        splits = pickle.load(f)
    
    part_b1_images = splits['part_b1']['images']
    part_b1_labels_int = splits['part_b1']['labels_int']
    
    # Convert to PyTorch tensors
    X = torch.FloatTensor(part_b1_images)
    y = torch.LongTensor(part_b1_labels_int)
    
    # Train/val split
    n = len(X)
    val_size = int(n * 0.1)
    indices = torch.randperm(n)
    
    train_dataset = TensorDataset(X[indices[:-val_size]], y[indices[:-val_size]])
    val_dataset = TensorDataset(X[indices[-val_size:]], y[indices[-val_size:]])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    print(f"Training samples: {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = PyTorchResNet()
    model = ModuleValidator.fix(model)  # Make compatible with Opacus
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)
    
    # Attach privacy engine
    privacy_engine = PrivacyEngine()
    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=1.0,  # Will be adjusted
        max_grad_norm=max_grad_norm,
        target_epsilon=epsilon,
        target_delta=delta,
        epochs=epochs
    )
    
    print(f"Privacy engine attached with target ε={epsilon}, δ={delta}")
    
    # Training loop
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'epsilon': []}
    
    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
        
        train_loss /= len(train_loader)
        train_acc = correct / total
        
        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += batch_y.size(0)
                correct += predicted.eq(batch_y).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = correct / total
        
        # Get privacy spent
        epsilon_spent = privacy_engine.get_epsilon(delta)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['epsilon'].append(epsilon_spent)
        
        print(f"Epoch {epoch:2d}/{epochs} | "
              f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
              f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} | "
              f"ε={epsilon_spent:.2f}")
    
    # Save model
    model_path = os.path.join(shadow_dp_dir, 'shadow_model_dp.pkl')
    torch.save(model.state_dict(), model_path)
    print(f"\nSaved DP shadow model to {model_path}")
    
    # Save history
    history_path = os.path.join(shadow_dp_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    # Save metrics
    metrics = {
        'final_train_acc': train_acc,
        'final_val_acc': val_acc,
        'final_epsilon': epsilon_spent,
        'target_epsilon': epsilon,
        'delta': delta,
        'total_epochs': epochs
    }
    metrics_path = os.path.join(shadow_dp_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Final privacy spent: ε={history['epsilon'][-1]:.2f}, δ={delta}")
    
    return model, history


def main():
    """Run DP-SGD training for both target and shadow models"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train models with DP-SGD')
    parser.add_argument('--model', type=str, choices=['target', 'shadow', 'both'], 
                       default='both', help='Which model to train')
    parser.add_argument('--epsilon', type=float, default=8.0, help='Privacy parameter epsilon')
    parser.add_argument('--delta', type=float, default=1e-6, help='Privacy parameter delta')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--max-grad-norm', type=float, default=1.0, help='Max gradient norm for clipping')
    
    args = parser.parse_args()
    
    if args.model in ['target', 'both']:
        print("\n" + "=" * 60)
        print("Training DP Target Model")
        print("=" * 60)
        train_dp_target_model(
            epsilon=args.epsilon,
            delta=args.delta,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_grad_norm=args.max_grad_norm
        )
    
    if args.model in ['shadow', 'both']:
        print("\n" + "=" * 60)
        print("Training DP Shadow Model")
        print("=" * 60)
        train_dp_shadow_model(
            epsilon=args.epsilon,
            delta=args.delta,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_grad_norm=args.max_grad_norm
        )
    
    print("\n" + "=" * 60)
    print("DP-SGD Training Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run create_attack_dataset_dp.py to generate DP attack dataset")
    print("2. Run train_attack_model.py --model-type dp")
    print("3. Run evaluate_attack.py --model-type dp")
    print("4. Compare DP vs standard attack results")


if __name__ == '__main__':
    main()
