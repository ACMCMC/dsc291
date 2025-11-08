"""
Create Attack Training Dataset
Uses shadow model to generate logits for Part B (B1 + B2)
- B1 samples labeled as 1 (members)
- B2 samples labeled as 0 (non-members)
"""
import os
import sys
import pickle
import numpy as np
import jax.numpy as jnp

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.resnet_fashion_mnist import load_params, batched_logits

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'fashion_mnist')
SHADOW_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints', 'shadow_model')
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


def create_attack_dataset():
    """Create attack training dataset from shadow model predictions"""
    print("=" * 60)
    print("Creating Attack Training Dataset")
    print("=" * 60)
    
    # Load shadow model
    print("\nLoading shadow model...")
    shadow_params = load_params(os.path.join(SHADOW_DIR, 'shadow_model.pkl'))
    
    # Load Part B data (B1 + B2)
    print("\nLoading Part B1 and B2 data...")
    with open(os.path.join(DATA_DIR, 'fashion_mnist', 'data_splits.pkl'), 'rb') as f:
        splits = pickle.load(f)
    
    b1_images = splits['part_b1']['images']
    b1_labels = splits['part_b1']['labels']
    b2_images = splits['part_b2']['images']
    b2_labels = splits['part_b2']['labels']
    
    print(f"Part B1 (members): {b1_images.shape[0]:,} samples")
    print(f"Part B2 (non-members): {b2_images.shape[0]:,} samples")
    
    # Generate logits from shadow model
    print("\nGenerating logits from shadow model...")
    print("  Processing B1 (members)...")
    b1_logits = np.array(batched_logits(shadow_params, jnp.array(b1_images)))
    
    print("  Processing B2 (non-members)...")
    b2_logits = np.array(batched_logits(shadow_params, jnp.array(b2_images)))
    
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
    print("Attack Dataset Summary")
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
        'features': attack_features,  # Logits from shadow model
        'membership_labels': attack_labels,  # 1=member, 0=non-member
        'class_labels': class_labels,  # True class labels for analysis
        'description': {
            'features': 'Logit outputs from shadow model (10-dimensional)',
            'membership_labels': '1 for training members (B1), 0 for non-members (B2)',
            'class_labels': 'True Fashion MNIST class labels (0-9)'
        }
    }
    
    output_path = os.path.join(OUTPUT_DIR, 'attack_dataset.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump(attack_dataset, f)
    
    print(f"\nSaved attack dataset to: {output_path}")
    
    # Print statistics
    print("\n" + "=" * 60)
    print("Logit Statistics")
    print("=" * 60)
    print(f"Logits mean: {np.mean(attack_features):.4f}")
    print(f"Logits std: {np.std(attack_features):.4f}")
    print(f"Logits min: {np.min(attack_features):.4f}")
    print(f"Logits max: {np.max(attack_features):.4f}")
    
    # Compare member vs non-member logits
    member_logits = attack_features[attack_labels == 1]
    nonmember_logits = attack_features[attack_labels == 0]
    
    print(f"\nMembers logits mean: {np.mean(member_logits):.4f}")
    print(f"Non-members logits mean: {np.mean(nonmember_logits):.4f}")
    print(f"Members logits std: {np.std(member_logits):.4f}")
    print(f"Non-members logits std: {np.std(nonmember_logits):.4f}")
    
    print("\n" + "=" * 60)
    print("Attack dataset created successfully!")
    print("=" * 60)
    
    return attack_dataset


if __name__ == '__main__':
    create_attack_dataset()
