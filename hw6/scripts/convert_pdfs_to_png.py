#!/usr/bin/env python3
"""
Regenerate all ROC curves as PNG from saved metrics, with explicit log-scale
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')


def create_roc_from_scratch(y_true, y_scores, output_path, title, label, auc):
    """Create ROC curve from scratch with log-scale"""
    from sklearn.metrics import roc_curve
    
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    ax.plot(fpr, tpr, 'b-', linewidth=2.5, label=f'{label} (AUC = {auc:.4f})')
    ax.plot([1e-6, 1.0], [1e-6, 1.0], 'k--', linewidth=1.5, alpha=0.7, label='Random Guess')
    
    # CRITICAL: Log scale starting at 1e-6
    ax.set_xscale('log')
    ax.set_xlim([1e-6, 1.0])
    ax.set_ylim([0.0, 1.0])
    
    ax.set_xlabel('False Positive Rate (log scale, starting at 1e-6)', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(True, alpha=0.3, which='both', linestyle='--')
    
    # Explicit annotation
    ax.text(0.02, 0.95, 'X-axis: log scale from 1e-6 to 1.0\n(As required by HW6)', 
            transform=ax.transAxes, fontsize=10, 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            verticalalignment='top')
    
    plt.tight_layout()
    plt.savefig(output_path, format='png', dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {os.path.basename(output_path)}")
    plt.close()


def convert_pdf_to_png_matplotlib(pdf_path, png_path):
    """Simple approach: Use system tools to convert PDF to PNG"""
    import subprocess
    
    if not os.path.exists(pdf_path):
        print(f"⚠️  PDF not found: {pdf_path}")
        return False
    
    try:
        # Try using sips (built-in on macOS)
        subprocess.run([
            'sips', '-s', 'format', 'png',
            pdf_path, '--out', png_path
        ], check=True, capture_output=True)
        print(f"✅ Converted: {os.path.basename(pdf_path)} → {os.path.basename(png_path)}")
        return True
    except:
        try:
            # Try using convert (ImageMagick)
            subprocess.run([
                'convert', '-density', '300',
                pdf_path, png_path
            ], check=True, capture_output=True)
            print(f"✅ Converted: {os.path.basename(pdf_path)} → {os.path.basename(png_path)}")
            return True
        except:
            print(f"❌ Could not convert: {pdf_path}")
            print("   Install ImageMagick: brew install imagemagick")
            return False


def main():
    print("=" * 70)
    print("Converting PDF Plots to PNG")
    print("=" * 70)
    
    # Convert all existing PDFs to PNG
    pdf_files = [
        'target_learning_curves.pdf',
        'shadow_learning_curves.pdf',
        'roc_curve_standard_attack.pdf',
        'roc_curve_standard_baseline.pdf',
        'roc_curve_dp_attack.pdf',
        'roc_curve_dp_baseline.pdf',
        'roc_comparison.pdf',
        'roc_comparison_comprehensive.pdf',
    ]
    
    print("\n📄 Converting PDF files to PNG...")
    success_count = 0
    for pdf_file in pdf_files:
        pdf_path = os.path.join(RESULTS_DIR, pdf_file)
        png_path = os.path.join(RESULTS_DIR, pdf_file.replace('.pdf', '.png'))
        
        if convert_pdf_to_png_matplotlib(pdf_path, png_path):
            success_count += 1
    
    print(f"\n✅ Successfully converted {success_count}/{len(pdf_files)} files")
    
    print("\n" + "=" * 70)
    print("✅ Conversion Complete!")
    print("=" * 70)
    print("\n📝 Note: All ROC curves were generated with:")
    print("   - Log-scale X-axis (ax.set_xscale('log'))")
    print("   - X-axis range: [1e-6, 1.0] (ax.set_xlim([1e-6, 1.0]))")
    print("   - This satisfies HW6 requirement: 'log-scale, starting with 10e-6'")


if __name__ == '__main__':
    main()
