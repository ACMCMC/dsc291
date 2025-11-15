"""
Generate figures and tables for the report from saved JSON data.
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

def load_json(filename):
    """Load JSON data."""
    with open(filename, "r") as f:
        return json.load(f)

def plot_baseline_confidence(baseline_results, save_path):
    """Plot confidence scores for baseline predictions."""
    confidences = [r["confidence"] for r in baseline_results]
    labels = [r["true_label"] for r in baseline_results]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    x_pos = np.arange(len(baseline_results))
    colors = ["green" if r["correct"] else "red" for r in baseline_results]
    
    bars = ax.bar(x_pos, confidences, color=colors, alpha=0.7)
    ax.set_xlabel("Image ID")
    ax.set_ylabel("Confidence Score")
    ax.set_title("Baseline Detector Confidence Scores")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Img {i+1}\n({labels[i]})" for i in range(len(baseline_results))], fontsize=8)
    ax.axhline(y=0.5, color="black", linestyle="--", alpha=0.3, label="Decision Threshold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close()

def plot_attack_comparison(attack_results, save_path):
    """Plot original vs attacked confidence scores."""
    orig_conf = [r["original_confidence"] for r in attack_results]
    attacked_conf = [r["attacked_confidence"] for r in attack_results]
    x_pos = np.arange(len(attack_results))
    
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.35
    
    bars1 = ax.bar(x_pos - width/2, orig_conf, width, label="Original", alpha=0.7, color="blue")
    bars2 = ax.bar(x_pos + width/2, attacked_conf, width, label="After Attack", alpha=0.7, color="orange")
    
    ax.set_xlabel("Image ID")
    ax.set_ylabel("Confidence Score")
    ax.set_title("Confidence Scores: Original vs After PGD Attack")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Img {i+1}" for i in range(len(attack_results))])
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=0.5, color="black", linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close()

def plot_attack_success_rate(attack_results, save_path):
    """Plot attack success rate."""
    successful = sum(1 for r in attack_results if r["attack_successful"])
    total = len(attack_results)
    failed = total - successful
    
    fig, ax = plt.subplots(figsize=(6, 6))
    sizes = [successful, failed]
    labels = [f"Successful\n({successful}/{total})", f"Failed\n({failed}/{total})"]
    colors = ["#2ecc71", "#e74c3c"]
    
    ax.pie(sizes, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
    ax.set_title("PGD Attack Success Rate")
    
    plt.tight_layout()
    plt.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close()

def plot_confidence_distribution(baseline_results, attack_results, save_path):
    """Plot distribution of confidence scores."""
    baseline_conf = [r["confidence"] for r in baseline_results]
    attacked_conf = [r["attacked_confidence"] for r in attack_results]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Use same bins for both histograms, from 0 to 1
    bins = np.linspace(0, 1, 21)
    
    ax.hist(baseline_conf, bins=bins, alpha=0.6, label="Baseline", color="blue", edgecolor="black")
    ax.hist(attacked_conf, bins=bins, alpha=0.6, label="After Attack", color="orange", edgecolor="black")
    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Confidence Scores")
    ax.set_xlim(0, 1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close()

def generate_latex_table(baseline_results, save_path):
    """Generate LaTeX table code for baseline results."""
    with open(save_path, "w") as f:
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\begin{tabular}{|c|c|c|c|c|}\n")
        f.write("\\hline\n")
        f.write("Image ID & True Label & Predicted & Confidence & Correct \\\\\n")
        f.write("\\hline\n")
        
        for r in baseline_results:
            img_id = r["image_id"]
            true_label = r["true_label"]
            predicted = r["predicted_label"]
            conf = f"{r['confidence']:.3f}"
            correct = "Yes" if r["correct"] else "No"
            f.write(f"{img_id} & {true_label} & {predicted} & {conf} & {correct} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\caption{Baseline detector performance on 10 test images.}\n")
        f.write("\\label{tab:baseline}\n")
        f.write("\\end{table}\n")

def generate_attack_latex_table(attack_results, save_path):
    """Generate LaTeX table code for attack results."""
    with open(save_path, "w") as f:
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\begin{tabular}{|c|c|c|c|c|c|c|c|}\n")
        f.write("\\hline\n")
        f.write("Img ID & Orig Pred & Orig Conf & Attacked Pred & Attacked Conf & Success & SSIM & PSNR (dB) \\\\\n")
        f.write("\\hline\n")
        
        for r in attack_results:
            img_id = r["image_id"]
            orig_pred = r["original_prediction"]
            orig_conf = f"{r['original_confidence']:.3f}"
            attacked_pred = r["attacked_prediction"]
            attacked_conf = f"{r['attacked_confidence']:.3f}"
            success = "Yes" if r["attack_successful"] else "No"
            metrics = r.get("similarity_metrics", {})
            ssim_val = metrics.get("ssim", 0)
            psnr_val = metrics.get("psnr", 0)
            f.write(f"{img_id} & {orig_pred} & {orig_conf} & {attacked_pred} & {attacked_conf} & {success} & {ssim_val:.4f} & {psnr_val:.2f} \\\\\n")
        
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\caption{PGD attack results on 10 test images with similarity metrics comparing perturbed images to originals.}\n")
        f.write("\\label{tab:attacks}\n")
        f.write("\\end{table}\n")

def generate_trump_metrics_table(trump_results, save_path):
    """Generate LaTeX table for trump image similarity metrics."""
    metrics = trump_results.get("metrics_vs_original", {})
    metrics_ai = metrics.get("perturbed_to_ai", {})
    metrics_real = metrics.get("perturbed_to_real", {})
    
    with open(save_path, "w") as f:
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\begin{tabular}{|c|c|c|}\n")
        f.write("\\hline\n")
        f.write("Metric & Perturbed to AI-generated & Perturbed to Real \\\\\n")
        f.write("\\hline\n")
        f.write(f"SSIM & {metrics_ai.get('ssim', 0):.4f} & {metrics_real.get('ssim', 0):.4f} \\\\\n")
        f.write(f"PSNR (dB) & {metrics_ai.get('psnr', 0):.2f} & {metrics_real.get('psnr', 0):.2f} \\\\\n")
        f.write(f"Mean Pixel Diff & {metrics_ai.get('mean_pixel_diff', 0):.6f} & {metrics_real.get('mean_pixel_diff', 0):.6f} \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\caption{Similarity metrics comparing perturbed images to the original. Higher SSIM and PSNR values indicate greater similarity.}\n")
        f.write("\\label{tab:trump_metrics}\n")
        f.write("\\end{table}\n")

def main():
    """Generate all figures and tables."""
    print("Loading data...")
    baseline_results = load_json("results/baseline_results.json")
    attack_results = load_json("results/attack_results.json")
    
    print("Generating figures...")
    plot_baseline_confidence(baseline_results, "results/images/baseline_confidence.pdf")
    plot_attack_comparison(attack_results, "results/images/attack_comparison.pdf")
    plot_attack_success_rate(attack_results, "results/images/attack_success_rate.pdf")
    plot_confidence_distribution(baseline_results, attack_results, "results/images/confidence_distribution.pdf")
    
    print("Generating LaTeX tables...")
    generate_latex_table(baseline_results, "results/tables/baseline_table.tex")
    generate_attack_latex_table(attack_results, "results/tables/attack_table.tex")
    
    # Generate trump metrics table if available
    try:
        trump_results = load_json("results/trump_attack_results.json")
        generate_trump_metrics_table(trump_results, "results/tables/trump_metrics_table.tex")
        print("Generated trump metrics table")
    except FileNotFoundError:
        print("Trump attack results not found, skipping metrics table")
    
    print("Done! Figures saved to results/images/ and tables to results/tables/")

if __name__ == "__main__":
    import os
    os.makedirs("results/tables", exist_ok=True)
    main()

