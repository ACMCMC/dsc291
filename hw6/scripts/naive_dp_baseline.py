"""
Naive Baseline Attack for DP-SGD Models
Uses confidence threshold (logit of correct class)
"""
import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt

try:
    import torch
    import torch.nn as nn
except ImportError:
    print("Error: PyTorch not installed")
    sys.exit(1)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'fashion_mnist')
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')


class PyTorchResNet(nn.Module):
    """PyTorch version of ResNet"""
    def __init__(self, input_dim=784, hidden_dim=512, num_blocks=3, num_classes=10):
        super(PyTorchResNet, self).__init__()
        self.input_layer = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.blocks = nn.ModuleList([self._make_block(hidden_dim) for _ in range(num_blocks)])
        self.output_layer = nn.Linear(hidden_dim, num_classes)
    
    def _make_block(self, hidden_dim):
        return nn.ModuleDict({
            'layer1': nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU()),
            'layer2': nn.Linear(hidden_dim, hidden_dim),
            'activation': nn.ReLU()
        })
    
    def forward(self, x):
        h = self.input_layer(x)
        for block in self.blocks:
            residual = h
            h = block['layer1'](h)
            h = block['layer2'](h)
            h = block['activation'](h + residual)
        return self.output_layer(h)


def naive_dp_baseline():
    """Naive baseline attack on DP target model using confidence scores"""
    print("=" * 60)
    print("Naive Baseline Attack - DP Model")
    print("=" * 60)
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Load DP target model
    print("\nLoading DP target model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    target_model = PyTorchResNet()
    
    # Load state dict and remove '_module.' prefix from Opacus wrapper
    state_dict = torch.load(
        os.path.join(CHECKPOINT_DIR, 'target_model_dp', 'target_model_dp.pkl'),
        map_location=device
    )
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('_module.', '') if k.startswith('_module.') else k
        new_state_dict[new_key] = v
    
    target_model.load_state_dict(new_state_dict)
    target_model.to(device)
    target_model.eval()
    
    # Load data splits
    print("Loading data splits...")
    with open(os.path.join(DATA_DIR, 'data_splits.pkl'), 'rb') as f:
        splits = pickle.load(f)
    
    part_a_images = splits['part_a']['images']
    part_a_labels_int = splits['part_a']['labels_int']
    part_c_images = splits['part_c']['images']
    part_c_labels_int = splits['part_c']['labels_int']
    
    print(f"\nPart A (members): {part_a_images.shape[0]:,} samples")
    print(f"Part C (non-members): {part_c_images.shape[0]:,} samples")
    
    # Generate logits from DP target model
    print("\nGenerating logits and confidence scores...")
    with torch.no_grad():
        part_a_logits = target_model(torch.FloatTensor(part_a_images).to(device)).cpu().numpy()
        part_c_logits = target_model(torch.FloatTensor(part_c_images).to(device)).cpu().numpy()
    
    # Extract confidence (logit of correct class)
    part_a_confidence = part_a_logits[np.arange(len(part_a_labels_int)), part_a_labels_int]
    part_c_confidence = part_c_logits[np.arange(len(part_c_labels_int)), part_c_labels_int]
    
    # Combine
    confidence_scores = np.concatenate([part_a_confidence, part_c_confidence])
    y_true = np.concatenate([
        np.ones(len(part_a_confidence)),
        np.zeros(len(part_c_confidence))
    ])
    
    # Analyze confidence distributions
    print("\nConfidence Score Statistics:")
    print(f"Part A (members):     mean={part_a_confidence.mean():.4f}, std={part_a_confidence.std():.4f}")
    print(f"Part C (non-members): mean={part_c_confidence.mean():.4f}, std={part_c_confidence.std():.4f}")
    print(f"Difference in means:  {part_a_confidence.mean() - part_c_confidence.mean():.4f}")
    
    # ROC curve
    from sklearn.metrics import roc_curve, roc_auc_score
    
    fpr, tpr, thresholds = roc_curve(y_true, confidence_scores)
    auc_score = roc_auc_score(y_true, confidence_scores)
    
    print(f"\nAUC: {auc_score:.4f}")
    
    # Calculate TPR at specific FPR values
    fpr_targets = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    tpr_at_fpr = {}
    for fpr_target in fpr_targets:
        idx = np.where(fpr >= fpr_target)[0]
        if len(idx) > 0:
            tpr_at_fpr[fpr_target] = tpr[idx[0]]
        else:
            tpr_at_fpr[fpr_target] = 0.0
    
    print("\nTPR at specific FPR values:")
    for fpr_val, tpr_val in tpr_at_fpr.items():
        print(f"  TPR @ FPR={fpr_val:.0e}: {tpr_val:.4f}")
    
    # Plot ROC curve
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(fpr, tpr, 'g-', linewidth=2, label=f'Naive Baseline (AUC = {auc_score:.4f})')
    ax.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Guess (AUC = 0.5)')
    ax.set_xscale('log')
    ax.set_xlim([1e-6, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel('False Positive Rate (log scale)', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('DP Naive Baseline ROC Curve - Membership Inference', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_path = os.path.join(RESULTS_DIR, 'roc_curve_dp_baseline.pdf')
    plt.savefig(plot_path, format='pdf', dpi=300, bbox_inches='tight')
    print(f"\nSaved ROC curve to: {plot_path}")
    
    # Save metrics
    import json
    metrics = {
        'auc': float(auc_score),
        'member_confidence_mean': float(part_a_confidence.mean()),
        'member_confidence_std': float(part_a_confidence.std()),
        'nonmember_confidence_mean': float(part_c_confidence.mean()),
        'nonmember_confidence_std': float(part_c_confidence.std()),
        'confidence_diff': float(part_a_confidence.mean() - part_c_confidence.mean()),
        'tpr_at_fpr': {str(k): float(v) for k, v in tpr_at_fpr.items()},
        'model_type': 'dp_baseline'
    }
    metrics_path = os.path.join(RESULTS_DIR, 'dp_baseline_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save ROC data
    roc_data = {'fpr': fpr, 'tpr': tpr, 'thresholds': thresholds, 'auc': auc_score}
    roc_path = os.path.join(RESULTS_DIR, 'dp_baseline_roc_data.pkl')
    with open(roc_path, 'wb') as f:
        pickle.dump(roc_data, f)
    
    print("\n" + "=" * 60)
    print("DP Naive baseline evaluation complete!")
    print("=" * 60)


if __name__ == '__main__':
    naive_dp_baseline()
