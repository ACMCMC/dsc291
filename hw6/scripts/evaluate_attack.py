"""
Evaluate Attack on Target Model
Apply trained attack model to target model's predictions on Part A (members) and Part C (non-members)
Generate ROC curves and calculate metrics
"""
import os
import sys
import pickle
import json
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import xgboost as xgb

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.resnet_fashion_mnist import load_params, batched_logits

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'fashion_mnist')
TARGET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints', 'target_model')
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')


def evaluate_attack(model_type='standard'):
    """Evaluate attack on target model"""
    print("=" * 60)
    print(f"Evaluating {model_type.upper()} Attack on Target Model")
    print("=" * 60)
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Load target model
    print("\nLoading target model...")
    if model_type == 'dp':
        target_params = load_params(os.path.join(CHECKPOINT_DIR, 'target_model_dp', 'target_model_dp.pkl'))
    else:
        target_params = load_params(os.path.join(TARGET_DIR, 'target_model.pkl'))
    
    # Load attack model
    print("Loading attack model...")
    if model_type == 'dp':
        attack_model_path = os.path.join(CHECKPOINT_DIR, 'attack_model_dp.pkl')
    else:
        attack_model_path = os.path.join(CHECKPOINT_DIR, 'attack_model.pkl')
    
    with open(attack_model_path, 'rb') as f:
        attack_model = pickle.load(f)
    
    # Load data splits
    print("Loading data splits...")
    with open(os.path.join(DATA_DIR, 'data_splits.pkl'), 'rb') as f:
        splits = pickle.load(f)
    
    # Part A: members (training data of target model)
    part_a_images = splits['part_a']['images']
    part_a_labels = splits['part_a']['labels']
    
    # Part C: non-members (test data)
    part_c_images = splits['part_c']['images']
    part_c_labels = splits['part_c']['labels']
    
    print(f"\nPart A (members): {part_a_images.shape[0]:,} samples")
    print(f"Part C (non-members): {part_c_images.shape[0]:,} samples")
    
    # Generate logits from target model
    print("\nGenerating logits from target model...")
    print("  Processing Part A (members)...")
    part_a_logits = np.array(batched_logits(target_params, jnp.array(part_a_images)))
    
    print("  Processing Part C (non-members)...")
    part_c_logits = np.array(batched_logits(target_params, jnp.array(part_c_images)))
    
    # Combine features and create ground truth labels
    X_eval = np.vstack([part_a_logits, part_c_logits])
    y_true = np.concatenate([
        np.ones(part_a_logits.shape[0]),  # Part A = members = 1
        np.zeros(part_c_logits.shape[0])  # Part C = non-members = 0
    ])
    
    print(f"\nEvaluation dataset:")
    print(f"  Total samples: {X_eval.shape[0]:,}")
    print(f"  Members: {np.sum(y_true == 1):,}")
    print(f"  Non-members: {np.sum(y_true == 0):,}")
    
    # Predict membership probabilities
    print("\nRunning attack...")
    y_pred_proba = attack_model.predict_proba(X_eval)[:, 1]
    y_pred = attack_model.predict(X_eval)
    
    # Calculate metrics
    print("\n" + "=" * 60)
    print("Attack Performance Metrics")
    print("=" * 60)
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc_score = roc_auc_score(y_true, y_pred_proba)
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f} (of predicted members, how many are actual members)")
    print(f"Recall:    {recall:.4f} (of actual members, how many are identified)")
    print(f"F1 Score:  {f1:.4f}")
    print(f"AUC:       {auc_score:.4f}")
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    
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
    print("TPR at Low FPR (Attack Success at Low False Positive Rates)")
    print("=" * 60)
    for fpr_val, tpr_val in tpr_at_fpr.items():
        print(f"TPR @ FPR={fpr_val:.0e}: {tpr_val:.4f}")
    
    # Plot ROC curve
    print("\nGenerating ROC curve...")
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'Shadow Model Attack (AUC = {auc_score:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Guess')
    
    # Set log scale for x-axis
    ax.set_xscale('log')
    ax.set_xlim([1e-6, 1.0])
    ax.set_ylim([0.0, 1.0])
    
    ax.set_xlabel('False Positive Rate (log scale)', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'{model_type.upper()} Attack ROC Curve - Membership Inference', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plot_path = os.path.join(RESULTS_DIR, f'roc_curve_{model_type}_attack.pdf')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved ROC curve to {plot_path}")
    plt.close()
    
    # Save metrics
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'auc': float(auc_score),
        'tpr_at_fpr': {str(k): float(v) for k, v in tpr_at_fpr.items()},
        'n_members': int(np.sum(y_true == 1)),
        'n_nonmembers': int(np.sum(y_true == 0)),
        'model_type': model_type
    }
    
    metrics_path = os.path.join(RESULTS_DIR, f'{model_type}_attack_metrics.json')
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
    roc_path = os.path.join(RESULTS_DIR, f'{model_type}_attack_roc_data.pkl')
    with open(roc_path, 'wb') as f:
        pickle.dump(roc_data, f)
    print(f"Saved ROC data to {roc_path}")
    
    print("\n" + "=" * 60)
    print(f"{model_type.upper()} Attack evaluation completed successfully!")
    print("=" * 60)
    
    return metrics, roc_data


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-type', type=str, default='standard', choices=['standard', 'dp'],
                        help='Model type to evaluate: standard or dp')
    args = parser.parse_args()
    
    evaluate_attack(model_type=args.model_type)
