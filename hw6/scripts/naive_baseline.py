"""
Naive Baseline Attack
Uses confidence (logit of correct class) as threshold for membership inference
"""
import os
import sys
import pickle
import json
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, accuracy_score

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.resnet_fashion_mnist import load_params, batched_logits

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'fashion_mnist')
TARGET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints', 'target_model')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')


def naive_baseline_attack(model_type='standard'):
    """Naive baseline: threshold confidence score"""
    print("=" * 60)
    print(f"Naive Baseline Attack - {model_type.upper()} Model")
    print("=" * 60)
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Load target model
    print("\nLoading target model...")
    if model_type == 'dp':
        target_params = load_params(os.path.join(os.path.dirname(TARGET_DIR), 'target_model_dp', 'target_model_dp.pkl'))
    else:
        target_params = load_params(os.path.join(TARGET_DIR, 'target_model.pkl'))
    
    # Load data splits
    print("Loading data splits...")
    with open(os.path.join(DATA_DIR, 'data_splits.pkl'), 'rb') as f:
        splits = pickle.load(f)
    
    # Part A: members (training data of target model)
    part_a_images = splits['part_a']['images']
    part_a_labels_int = splits['part_a']['labels_int']
    
    # Part C: non-members (test data)
    part_c_images = splits['part_c']['images']
    part_c_labels_int = splits['part_c']['labels_int']
    
    print(f"\nPart A (members): {part_a_images.shape[0]:,} samples")
    print(f"Part C (non-members): {part_c_images.shape[0]:,} samples")
    
    # Generate logits from target model
    print("\nGenerating logits from target model...")
    print("  Processing Part A (members)...")
    part_a_logits = np.array(batched_logits(target_params, jnp.array(part_a_images)))
    
    print("  Processing Part C (non-members)...")
    part_c_logits = np.array(batched_logits(target_params, jnp.array(part_c_images)))
    
    # Extract confidence scores (logit of correct class)
    print("\nExtracting confidence scores...")
    part_a_confidence = part_a_logits[np.arange(len(part_a_labels_int)), part_a_labels_int]
    part_c_confidence = part_c_logits[np.arange(len(part_c_labels_int)), part_c_labels_int]
    
    print(f"Part A confidence - mean: {np.mean(part_a_confidence):.4f}, std: {np.std(part_a_confidence):.4f}")
    print(f"Part C confidence - mean: {np.mean(part_c_confidence):.4f}, std: {np.std(part_c_confidence):.4f}")
    
    # Combine for evaluation
    confidence_scores = np.concatenate([part_a_confidence, part_c_confidence])
    y_true = np.concatenate([
        np.ones(len(part_a_confidence)),  # Part A = members = 1
        np.zeros(len(part_c_confidence))  # Part C = non-members = 0
    ])
    
    # Calculate ROC curve (higher confidence -> predict member)
    print("\nCalculating ROC curve...")
    fpr, tpr, thresholds = roc_curve(y_true, confidence_scores)
    auc_score = auc(fpr, tpr)
    
    print(f"AUC: {auc_score:.4f}")
    
    # Calculate TPR at specific FPR values
    fpr_targets = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    tpr_at_fpr = {}
    for fpr_target in fpr_targets:
        idx = np.where(fpr <= fpr_target)[0]
        if len(idx) > 0:
            tpr_at_fpr[fpr_target] = tpr[idx[-1]]
        else:
            tpr_at_fpr[fpr_target] = 0.0
    
    print("\n" + "=" * 60)
    print("TPR at Low FPR")
    print("=" * 60)
    for fpr_val, tpr_val in tpr_at_fpr.items():
        print(f"TPR @ FPR={fpr_val:.0e}: {tpr_val:.4f}")
    
    # Plot ROC curve
    print("\nGenerating ROC curve...")
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(fpr, tpr, 'r-', linewidth=2, label=f'Naive Baseline (AUC = {auc_score:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Guess')
    
    # Set log scale for x-axis
    ax.set_xscale('log')
    ax.set_xlim([1e-6, 1.0])
    ax.set_ylim([0.0, 1.0])
    
    ax.set_xlabel('False Positive Rate (log scale)', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'{model_type.upper()} Naive Baseline ROC Curve - Confidence Threshold', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, f'roc_curve_{model_type}_baseline.pdf')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved ROC curve to {plot_path}")
    plt.close()
    
    # Save metrics
    metrics = {
        'auc': float(auc_score),
        'tpr_at_fpr': {str(k): float(v) for k, v in tpr_at_fpr.items()},
        'n_members': int(np.sum(y_true == 1)),
        'n_nonmembers': int(np.sum(y_true == 0)),
        'member_confidence_mean': float(np.mean(part_a_confidence)),
        'member_confidence_std': float(np.std(part_a_confidence)),
        'nonmember_confidence_mean': float(np.mean(part_c_confidence)),
        'nonmember_confidence_std': float(np.std(part_c_confidence)),
        'model_type': model_type
    }
    
    metrics_path = os.path.join(RESULTS_DIR, f'{model_type}_baseline_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")
    
    # Save ROC data for later comparison
    roc_data = {
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'thresholds': thresholds.tolist(),
        'auc': float(auc_score)
    }
    roc_path = os.path.join(RESULTS_DIR, f'{model_type}_baseline_roc_data.pkl')
    with open(roc_path, 'wb') as f:
        pickle.dump(roc_data, f)
    print(f"Saved ROC data to {roc_path}")
    
    print("\n" + "=" * 60)
    print(f"{model_type.upper()} Naive baseline attack completed successfully!")
    print("=" * 60)
    
    return metrics, roc_data


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-type', type=str, default='standard', choices=['standard', 'dp'],
                        help='Model type to evaluate: standard or dp')
    args = parser.parse_args()
    
    naive_baseline_attack(model_type=args.model_type)
