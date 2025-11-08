"""
Generate Comparison Plots
Combines all ROC curves and creates comparison visualizations
"""
import os
import pickle
import json
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')


def generate_comparison_plots():
    """Generate comparison plots for all attacks"""
    print("=" * 60)
    print("Generating Comparison Plots")
    print("=" * 60)
    
    # Load ROC data for standard models
    roc_files = {
        'Shadow Model Attack': 'standard_attack_roc_data.pkl',
        'Naive Baseline': 'standard_baseline_roc_data.pkl'
    }
    
    # Check for DP model data
    dp_attack_file = os.path.join(RESULTS_DIR, 'dp_attack_roc_data.pkl')
    if os.path.exists(dp_attack_file):
        roc_files['DP Model Attack'] = 'dp_attack_roc_data.pkl'
    
    print(f"\nLoading ROC data for {len(roc_files)} methods...")
    
    roc_data = {}
    for name, filename in roc_files.items():
        filepath = os.path.join(RESULTS_DIR, filename)
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                roc_data[name] = pickle.load(f)
            print(f"  Loaded: {name} (AUC = {roc_data[name]['auc']:.4f})")
        else:
            print(f"  Skipped: {name} (file not found)")
    
    if not roc_data:
        print("No ROC data found. Run evaluation scripts first.")
        return
    
    # Create comparison plot
    print("\nGenerating comparison plot...")
    fig, ax = plt.subplots(figsize=(10, 7))
    
    colors = {'Shadow Model Attack': 'blue', 'Naive Baseline': 'red', 'DP Model Attack': 'green'}
    linestyles = {'Shadow Model Attack': '-', 'Naive Baseline': '--', 'DP Model Attack': '-.'}
    
    for name, data in roc_data.items():
        fpr = np.array(data['fpr'])
        tpr = np.array(data['tpr'])
        auc_val = data['auc']
        
        color = colors.get(name, 'gray')
        linestyle = linestyles.get(name, '-')
        
        ax.plot(fpr, tpr, color=color, linestyle=linestyle, linewidth=2.5,
                label=f'{name} (AUC = {auc_val:.4f})')
    
    # Random guess line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.5, label='Random Guess')
    
    # Set log scale for x-axis
    ax.set_xscale('log')
    ax.set_xlim([1e-6, 1.0])
    ax.set_ylim([0.0, 1.05])
    
    ax.set_xlabel('False Positive Rate (log scale)', fontsize=13)
    ax.set_ylabel('True Positive Rate', fontsize=13)
    ax.set_title('ROC Curves Comparison - Membership Inference Attacks', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right', framealpha=0.95)
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    comparison_path = os.path.join(RESULTS_DIR, 'roc_comparison.pdf')
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    print(f"Saved comparison plot to {comparison_path}")
    plt.close()
    
    # Generate metrics comparison table
    print("\nGenerating metrics comparison table...")
    
    table_lines = []
    table_lines.append("# Membership Inference Attack - Results Comparison\n")
    table_lines.append("| Attack Method | AUC Score | TPR @ FPR=0.01 | TPR @ FPR=0.001 | TPR @ FPR=1e-6 |")
    table_lines.append("|---------------|-----------|----------------|-----------------|----------------|")
    
    # Load metrics files
    metrics_files = {
        'Shadow Model Attack': 'standard_attack_metrics.json',
        'Naive Baseline': 'standard_baseline_metrics.json',
        'DP Model Attack': 'dp_attack_metrics.json'
    }
    
    for name, filename in metrics_files.items():
        filepath = os.path.join(RESULTS_DIR, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                metrics = json.load(f)
            
            auc_val = metrics.get('auc', 0.0)
            tpr_at_fpr = metrics.get('tpr_at_fpr', {})
            tpr_001 = tpr_at_fpr.get('0.01', tpr_at_fpr.get('1e-02', 0.0))
            tpr_0001 = tpr_at_fpr.get('0.001', tpr_at_fpr.get('1e-03', 0.0))
            tpr_1e6 = tpr_at_fpr.get('1e-06', 0.0)
            
            table_lines.append(f"| {name:17s} | {auc_val:.4f}    | {tpr_001:.4f}         | {tpr_0001:.4f}          | {tpr_1e6:.4f}         |")
    
    table_md = '\n'.join(table_lines)
    
    table_path = os.path.join(RESULTS_DIR, 'metrics_comparison_table.md')
    with open(table_path, 'w') as f:
        f.write(table_md)
    print(f"Saved metrics table to {table_path}")
    
    print("\n" + table_md)
    
    print("\n" + "=" * 60)
    print("Comparison plots generated successfully!")
    print("=" * 60)


if __name__ == '__main__':
    generate_comparison_plots()
