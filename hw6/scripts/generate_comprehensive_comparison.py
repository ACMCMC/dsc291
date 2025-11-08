"""
Generate Comprehensive Comparison Plots
Compares Standard vs DP-SGD attack results
"""
import os
import pickle
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')


def load_roc_data(filename):
    """Load ROC curve data from pickle file"""
    filepath = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def load_metrics(filename):
    """Load metrics from JSON file"""
    filepath = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r') as f:
        return json.load(f)


def plot_comprehensive_comparison():
    """Create comprehensive comparison plot with all attack methods"""
    print("=" * 60)
    print("Generating Comprehensive Comparison Plots")
    print("=" * 60)
    
    # Load all ROC data
    print("\nLoading ROC data...")
    roc_files = [
        ('standard_attack_roc_data.pkl', 'Standard Shadow Attack', 'blue'),
        ('standard_baseline_roc_data.pkl', 'Standard Naive Baseline', 'green'),
        ('dp_attack_roc_data.pkl', 'DP-SGD Shadow Attack', 'red'),
        ('dp_baseline_roc_data.pkl', 'DP-SGD Naive Baseline', 'orange'),
    ]
    
    roc_datasets = []
    for filename, label, color in roc_files:
        data = load_roc_data(filename)
        if data is not None:
            roc_datasets.append((data, label, color))
            print(f"  ✓ Loaded: {label} (AUC = {data['auc']:.4f})")
        else:
            print(f"  ✗ Not found: {filename}")
    
    if len(roc_datasets) == 0:
        print("Error: No ROC data files found!")
        return
    
    # Plot ROC curves
    print("\nCreating comparison plot...")
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for data, label, color in roc_datasets:
        ax.plot(data['fpr'], data['tpr'], linewidth=2.5, label=f'{label} (AUC={data["auc"]:.4f})', color=color)
    
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Guess (AUC=0.5)', alpha=0.5)
    
    ax.set_xscale('log')
    ax.set_xlim([1e-6, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel('False Positive Rate (log scale)', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=13, fontweight='bold')
    ax.set_title('Membership Inference Attacks: Standard vs DP-SGD Models', fontsize=15, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    
    plot_path = os.path.join(RESULTS_DIR, 'roc_comparison_comprehensive.pdf')
    plt.savefig(plot_path, format='pdf', dpi=300, bbox_inches='tight')
    print(f"Saved comparison plot to: {plot_path}")
    
    # Create metrics comparison table
    print("\nCreating metrics comparison table...")
    
    metrics_files = [
        ('standard_attack_metrics.json', 'Standard Shadow Attack'),
        ('standard_baseline_metrics.json', 'Standard Naive Baseline'),
        ('dp_attack_metrics.json', 'DP-SGD Shadow Attack'),
        ('dp_baseline_metrics.json', 'DP-SGD Naive Baseline'),
    ]
    
    table_data = []
    for filename, label in metrics_files:
        metrics = load_metrics(filename)
        if metrics is not None:
            row = {
                'Attack Method': label,
                'AUC Score': f"{metrics.get('auc', 0):.4f}",
                'TPR @ FPR=0.01': f"{metrics.get('tpr_at_fpr', {}).get('0.01', 0):.4f}",
                'TPR @ FPR=0.001': f"{metrics.get('tpr_at_fpr', {}).get('0.001', 0):.4f}",
                'TPR @ FPR=1e-6': f"{metrics.get('tpr_at_fpr', {}).get('1e-06', 0):.4f}",
            }
            table_data.append(row)
    
    if table_data:
        df = pd.DataFrame(table_data)
        table_md = df.to_markdown(index=False)
        
        table_path = os.path.join(RESULTS_DIR, 'metrics_comparison_comprehensive.md')
        with open(table_path, 'w') as f:
            f.write("# Membership Inference Attack - Comprehensive Results Comparison\n\n")
            f.write(table_md)
        
        print(f"Saved metrics table to: {table_path}")
        print("\nMetrics Table:")
        print(table_md)
    
    # Create model accuracy comparison
    print("\nCreating model accuracy comparison...")
    
    from pathlib import Path
    checkpoint_dir = Path(RESULTS_DIR).parent / 'checkpoints'
    
    model_metrics = []
    
    # Standard target model
    std_target_path = checkpoint_dir / 'target_model' / 'metrics.json'
    if std_target_path.exists():
        with open(std_target_path) as f:
            m = json.load(f)
            model_metrics.append({
                'Model': 'Standard Target',
                'Train Acc': f"{m['final_train_acc']:.4f}",
                'Val Acc': f"{m['final_val_acc']:.4f}",
                'Privacy (ε)': 'N/A'
            })
    
    # DP target model
    dp_target_path = checkpoint_dir / 'target_model_dp' / 'metrics.json'
    if dp_target_path.exists():
        with open(dp_target_path) as f:
            m = json.load(f)
            model_metrics.append({
                'Model': 'DP-SGD Target',
                'Train Acc': f"{m['final_train_acc']:.4f}",
                'Val Acc': f"{m['final_val_acc']:.4f}",
                'Privacy (ε)': f"{m['final_epsilon']:.2f}"
            })
    
    # Standard shadow model
    std_shadow_path = checkpoint_dir / 'shadow_model' / 'metrics.json'
    if std_shadow_path.exists():
        with open(std_shadow_path) as f:
            m = json.load(f)
            model_metrics.append({
                'Model': 'Standard Shadow',
                'Train Acc': f"{m['final_train_acc']:.4f}",
                'Val Acc': f"{m['final_val_acc']:.4f}",
                'Privacy (ε)': 'N/A'
            })
    
    # DP shadow model
    dp_shadow_path = checkpoint_dir / 'shadow_model_dp' / 'metrics.json'
    if dp_shadow_path.exists():
        with open(dp_shadow_path) as f:
            m = json.load(f)
            model_metrics.append({
                'Model': 'DP-SGD Shadow',
                'Train Acc': f"{m['final_train_acc']:.4f}",
                'Val Acc': f"{m['final_val_acc']:.4f}",
                'Privacy (ε)': f"{m['final_epsilon']:.2f}"
            })
    
    if model_metrics:
        df_models = pd.DataFrame(model_metrics)
        models_md = df_models.to_markdown(index=False)
        
        models_path = os.path.join(RESULTS_DIR, 'model_accuracy_comparison.md')
        with open(models_path, 'w') as f:
            f.write("# Model Accuracy Comparison: Standard vs DP-SGD\n\n")
            f.write(models_md)
        
        print(f"\nSaved model comparison to: {models_path}")
        print("\nModel Comparison:")
        print(models_md)
    
    print("\n" + "=" * 60)
    print("Comprehensive comparison plots generated successfully!")
    print("=" * 60)


if __name__ == '__main__':
    plot_comprehensive_comparison()
