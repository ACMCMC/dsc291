"""
Visualization utilities.
"""
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

def visualize_images(images, labels, predictions, confidences, save_path):
    """Visualize images with their labels, predictions, and confidences."""
    n = len(images)
    cols = 5
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, (img, label, pred, conf) in enumerate(zip(images, labels, predictions, confidences)):
        row = idx // cols
        col = idx % cols
        ax = axes[row, col]
        
        ax.imshow(img)
        ax.axis("off")
        title = f"Label: {label}\nPred: {pred}\nConf: {conf:.3f}"
        ax.set_title(title, fontsize=8)
    
    # Hide empty subplots
    for idx in range(n, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis("off")
    
    plt.tight_layout()
    if save_path:
        # Use PNG for image visualizations to preserve colors
        if not save_path.endswith(('.png', '.pdf')):
            save_path = save_path.rsplit('.', 1)[0] + '.png'
        if save_path.endswith('.png'):
            plt.savefig(save_path, format='png', dpi=150, bbox_inches="tight")
        else:
            plt.savefig(save_path, format='pdf', bbox_inches="tight")
    plt.close()

def visualize_attack_comparison(original, perturbed, orig_pred, orig_conf, pert_pred, pert_conf, save_path):
    """Visualize original vs perturbed image side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].imshow(original)
    axes[0].axis("off")
    axes[0].set_title(f"Original\nPred: {orig_pred}, Conf: {orig_conf:.3f}", fontsize=10)
    
    axes[1].imshow(perturbed)
    axes[1].axis("off")
    axes[1].set_title(f"Perturbed\nPred: {pert_pred}, Conf: {pert_conf:.3f}", fontsize=10)
    
    plt.tight_layout()
    if save_path:
        # Use PNG for image visualizations to preserve colors
        if not save_path.endswith(('.png', '.pdf')):
            save_path = save_path.rsplit('.', 1)[0] + '.png'
        if save_path.endswith('.png'):
            plt.savefig(save_path, format='png', dpi=150, bbox_inches="tight")
        else:
            plt.savefig(save_path, format='pdf', bbox_inches="tight")
    plt.close()


def calculate_image_differences(original, perturbed):
    """Calculate difference metrics between original and perturbed image."""
    # Convert PIL images to numpy arrays
    arr_orig = np.array(original.convert('RGB')).astype(np.float64) / 255.0
    arr_pert = np.array(perturbed.convert('RGB')).astype(np.float64) / 255.0
    
    # Ensure same size
    if arr_orig.shape != arr_pert.shape:
        min_h = min(arr_orig.shape[0], arr_pert.shape[0])
        min_w = min(arr_orig.shape[1], arr_pert.shape[1])
        arr_orig = arr_orig[:min_h, :min_w, :]
        arr_pert = arr_pert[:min_h, :min_w, :]
    
    # L2 distance
    l2_distance = np.sqrt(np.sum((arr_orig - arr_pert) ** 2))
    
    # Mean pixel difference
    mean_pixel_diff = np.mean(np.abs(arr_orig - arr_pert))
    
    # SSIM (for grayscale)
    arr_orig_gray = np.mean(arr_orig, axis=2)
    arr_pert_gray = np.mean(arr_pert, axis=2)
    ssim_value = ssim(arr_orig_gray, arr_pert_gray, data_range=1.0)
    
    # PSNR
    mse = np.mean((arr_orig - arr_pert) ** 2)
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = -10 * np.log10(mse)
    
    return {
        "l2_distance": float(l2_distance),
        "mean_pixel_diff": float(mean_pixel_diff),
        "ssim": float(ssim_value),
        "psnr": float(psnr)
    }

def visualize_difference(perturbed1, perturbed2, pert1_label, pert2_label, metrics, save_path):
    """Visualize the difference between two perturbed images."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Two perturbed images
    axes[0].imshow(perturbed1)
    axes[0].axis("off")
    axes[0].set_title(pert1_label, fontsize=10)
    
    axes[1].imshow(perturbed2)
    axes[1].axis("off")
    axes[1].set_title(pert2_label, fontsize=10)
    
    # Difference image
    arr1 = np.array(perturbed1.convert('RGB')).astype(np.float64)
    arr2 = np.array(perturbed2.convert('RGB')).astype(np.float64)
    
    if arr1.shape != arr2.shape:
        min_h = min(arr1.shape[0], arr2.shape[0])
        min_w = min(arr1.shape[1], arr2.shape[1])
        arr1 = arr1[:min_h, :min_w, :]
        arr2 = arr2[:min_h, :min_w, :]
    
    diff = np.abs(arr1 - arr2)
    diff_uint8 = np.clip(diff, 0, 255).astype(np.uint8)
    
    axes[2].imshow(diff_uint8)
    axes[2].axis("off")
    axes[2].set_title("Absolute Difference", fontsize=10)
    
    # Add metrics text
    metrics_text = (
        f"L2 Distance: {metrics['l2_distance']:.2f}\n"
        f"Mean Pixel Diff: {metrics['mean_pixel_diff']:.6f}\n"
        f"SSIM: {metrics['ssim']:.6f}\n"
        f"PSNR: {metrics['psnr']:.2f} dB"
    )
    fig.text(0.5, 0.02, metrics_text, ha='center', fontsize=9, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    plt.savefig(save_path, format='png', dpi=150, bbox_inches="tight")
    plt.close()
