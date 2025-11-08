"""
Create Attack Dataset from DP-SGD Shadow Model
Generates logits from DP shadow model for attack training
"""
import os
import sys
import pickle
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    print("Error: PyTorch not installed. Run: pip install torch")
    sys.exit(1)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'fashion_mnist')
SHADOW_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints', 'shadow_model_dp')
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


class PyTorchResNet(nn.Module):
    """PyTorch version of ResNet (must match training definition)"""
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


def create_dp_attack_dataset():
    """Create attack training dataset from DP shadow model predictions"""
    print("=" * 60)
    print("Creating DP Attack Training Dataset")
    print("=" * 60)
    
    # Load DP shadow model
    print("\nLoading DP shadow model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PyTorchResNet()
    model_path = os.path.join(SHADOW_DIR, 'shadow_model_dp.pkl')
    
    # Load state dict and handle Opacus wrapper prefix
    state_dict = torch.load(model_path, map_location=device)
    # Remove '_module.' prefix if present (from Opacus wrapper)
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('_module.', '') if k.startswith('_module.') else k
        new_state_dict[new_key] = v
    model.load_state_dict(new_state_dict)
    
    model.to(device)
    model.eval()
    print(f"Loaded model from {model_path}")
    
    # Load Part B data (B1 + B2)
    print("\nLoading Part B1 and B2 data...")
    with open(os.path.join(DATA_DIR, 'data_splits.pkl'), 'rb') as f:
        splits = pickle.load(f)
    
    b1_images = splits['part_b1']['images']
    b1_labels = splits['part_b1']['labels']
    b2_images = splits['part_b2']['images']
    b2_labels = splits['part_b2']['labels']
    
    print(f"Part B1 (members): {b1_images.shape[0]:,} samples")
    print(f"Part B2 (non-members): {b2_images.shape[0]:,} samples")
    
    # Generate logits from DP shadow model
    print("\nGenerating logits from DP shadow model...")
    with torch.no_grad():
        print("  Processing B1 (members)...")
        b1_tensor = torch.FloatTensor(b1_images).to(device)
        b1_logits = model(b1_tensor).cpu().numpy()
        
        print("  Processing B2 (non-members)...")
        b2_tensor = torch.FloatTensor(b2_images).to(device)
        b2_logits = model(b2_tensor).cpu().numpy()
    
    print(f"B1 logits shape: {b1_logits.shape}")
    print(f"B2 logits shape: {b2_logits.shape}")
    
    # Create labels: 1 for members (B1), 0 for non-members (B2)
    b1_membership_labels = np.ones(b1_logits.shape[0], dtype=np.int32)
    b2_membership_labels = np.zeros(b2_logits.shape[0], dtype=np.int32)
    
    # Combine B1 and B2
    attack_features = np.vstack([b1_logits, b2_logits])
    attack_labels = np.concatenate([b1_membership_labels, b2_membership_labels])
    
    # Also store the true class labels for analysis
    b1_class_labels = np.argmax(b1_labels, axis=1)
    b2_class_labels = np.argmax(b2_labels, axis=1)
    class_labels = np.concatenate([b1_class_labels, b2_class_labels])
    
    print("\n" + "=" * 60)
    print("DP Attack Dataset Summary")
    print("=" * 60)
    print(f"Total samples: {attack_features.shape[0]:,}")
    print(f"Features (logits): {attack_features.shape[1]} dimensions")
    print(f"Members (label=1): {np.sum(attack_labels == 1):,} ({np.mean(attack_labels == 1) * 100:.1f}%)")
    print(f"Non-members (label=0): {np.sum(attack_labels == 0):,} ({np.mean(attack_labels == 0) * 100:.1f}%)")
    
    # Shuffle the dataset
    print("\nShuffling dataset...")
    np.random.seed(42)
    shuffle_idx = np.random.permutation(len(attack_labels))
    attack_features = attack_features[shuffle_idx]
    attack_labels = attack_labels[shuffle_idx]
    class_labels = class_labels[shuffle_idx]
    
    # Save attack dataset
    attack_dataset = {
        'features': attack_features,  # Logit predictions
        'membership_labels': attack_labels,  # 1=member, 0=non-member
        'class_labels': class_labels  # True class labels (for analysis)
    }
    
    output_path = os.path.join(OUTPUT_DIR, 'attack_dataset_dp.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump(attack_dataset, f)
    
    print(f"\nSaved DP attack dataset to: {output_path}")
    print("\n" + "=" * 60)
    print("DP Attack dataset creation complete!")
    print("=" * 60)
    print("\nNext step: Run train_attack_model.py --model-type dp")


if __name__ == '__main__':
    create_dp_attack_dataset()
