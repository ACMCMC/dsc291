"""
Main script to run all experiments.
"""
import os
import random
import numpy as np
import torch
import json
from PIL import Image
from tqdm import tqdm

from load_model import load_detector, predict_image
from load_data import load_dataset_images, extract_images
from pgd_attack import pgd_attack
from visualize import visualize_images, visualize_attack_comparison, calculate_image_differences, visualize_difference

# Set seeds for determinism
random.seed(2242)
np.random.seed(2242)
torch.manual_seed(2242)

def main():
    # Create output directory
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/images", exist_ok=True)
    os.makedirs("results/originals", exist_ok=True)
    
    print("Loading model...")
    model, processor, device = load_detector()
    print(f"Using device: {device}")
    
    print("Loading dataset...")
    dataset = load_dataset_images()
    print("Extracting images...")
    ai_images, real_images = extract_images(dataset=dataset, n_ai=5, n_real=5)
    
    # Combine all images
    all_images = []
    all_labels = []
    
    for item in ai_images:
        if "image" in item:
            all_images.append(item["image"])
            all_labels.append("AI-generated")
    
    for item in real_images:
        if "image" in item:
            all_images.append(item["image"])
            all_labels.append("Real")
    
    print(f"Extracted {len(all_images)} images")
    
    # Save original images
    print("Saving original images...")
    for idx, (img, label) in enumerate(zip(all_images, all_labels)):
        img_path = f"results/originals/image_{idx+1}_{label.lower().replace('-', '_')}.jpg"
        img.save(img_path, "JPEG")
    
    # Requirement 1: Visualize the 10 images
    print("\n=== Requirement 1: Visualizing 10 images ===")
    predictions = []
    confidences = []
    
    print("Running predictions on 10 images...")
    for img in tqdm(all_images, desc="Predicting"):
        pred, conf, _ = predict_image(model=model, processor=processor, image=img, device=device)
        predictions.append(pred)
        confidences.append(conf)
    
    visualize_images(
        images=all_images,
        labels=all_labels,
        predictions=predictions,
        confidences=confidences,
        save_path="results/images/requirement1_visualization.png"
    )
    print("Saved visualization to results/images/requirement1_visualization.png")
    
    # Requirement 2: Show predictions and confidence
    print("\n=== Requirement 2: Predictions and confidence ===")
    baseline_results = []
    for idx, (img, label, pred, conf) in enumerate(zip(all_images, all_labels, predictions, confidences)):
        print(f"Image {idx+1} (Label: {label}): Predicted {pred} with confidence {conf:.4f}")
        baseline_results.append({
            "image_id": idx + 1,
            "true_label": label,
            "predicted_label": pred,
            "confidence": float(conf),
            "correct": label == pred
        })
    
    # Save baseline results
    with open("results/baseline_results.json", "w") as f:
        json.dump(baseline_results, f, indent=2)
    
    # Requirement 3: PGD attack on 10 images
    print("\n=== Requirement 3: Applying PGD attack ===")
    attacked_images = []
    attacked_predictions = []
    attacked_confidences = []
    
    print("Running PGD attacks on 10 images (this may take a while)...")
    for idx, (img, label) in enumerate(tqdm(zip(all_images, all_labels), total=len(all_images), desc="PGD attacks")):
        # Target: flip the prediction (if real, make it AI; if AI, make it real)
        target_label = 1 if label == "Real" else 0
        
        perturbed_img, _ = pgd_attack(
            model=model,
            processor=processor,
            image=img,
            target_label=target_label,
            eps=0.005,
            alpha=0.001,
            steps=100,
            device=device
        )
        
        pred, conf, _ = predict_image(model=model, processor=processor, image=perturbed_img, device=device)
        attacked_images.append(perturbed_img)
        attacked_predictions.append(pred)
        attacked_confidences.append(conf)
        
        # Calculate similarity metrics vs original
        img_metrics = calculate_image_differences(original=img, perturbed=perturbed_img)
        
        print(f"  Image {idx+1}: Original {predictions[idx]} ({confidences[idx]:.4f}) -> Attacked {pred} ({conf:.4f})")
        print(f"    SSIM: {img_metrics['ssim']:.4f}, PSNR: {img_metrics['psnr']:.2f} dB")
        
        # Save perturbed image
        perturbed_path = f"results/originals/perturbed_{idx+1}_{label.lower().replace('-', '_')}.jpg"
        perturbed_img.save(perturbed_path, "JPEG")
        
        # Save individual comparison
        visualize_attack_comparison(
            original=img,
            perturbed=perturbed_img,
            orig_pred=predictions[idx],
            orig_conf=confidences[idx],
            pert_pred=pred,
            pert_conf=conf,
            save_path=f"results/images/requirement3_attack_{idx+1}.png"
        )
    
    # Visualize all attacked images
    visualize_images(
        images=attacked_images,
        labels=all_labels,
        predictions=attacked_predictions,
        confidences=attacked_confidences,
        save_path="results/images/requirement3_all_attacked.png"
    )
    
    # Save attack results
    attack_results = []
    for idx in range(len(all_images)):
        # Calculate metrics for this image
        img_metrics = calculate_image_differences(original=all_images[idx], perturbed=attacked_images[idx])
        
        attack_results.append({
            "image_id": idx + 1,
            "true_label": all_labels[idx],
            "original_prediction": predictions[idx],
            "original_confidence": float(confidences[idx]),
            "attacked_prediction": attacked_predictions[idx],
            "attacked_confidence": float(attacked_confidences[idx]),
            "attack_successful": predictions[idx] != attacked_predictions[idx],
            "similarity_metrics": img_metrics
        })
    
    with open("results/attack_results.json", "w") as f:
        json.dump(attack_results, f, indent=2)
    
    # Requirement 4: Test trump_fake.jpg
    print("\n=== Requirement 4: Testing trump_fake.jpg ===")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    trump_path = os.path.join(script_dir, "trump_fake.jpg")
    trump_img = Image.open(trump_path)
    
    # Save original trump image
    trump_original_path = "results/originals/trump_fake_original.jpg"
    trump_img.save(trump_original_path, "JPEG")
    
    trump_pred, trump_conf, _ = predict_image(model=model, processor=processor, image=trump_img, device=device)
    print(f"trump_fake.jpg: Predicted {trump_pred} with confidence {trump_conf:.4f}")
    
    # Save trump baseline result
    trump_baseline = {
        "image": "trump_fake.jpg",
        "predicted_label": trump_pred,
        "confidence": float(trump_conf)
    }
    with open("results/trump_baseline.json", "w") as f:
        json.dump(trump_baseline, f, indent=2)
    
    # Requirement 5: PGD attack on trump_fake.jpg in two ways
    print("\n=== Requirement 5: PGD attack on trump_fake.jpg (two ways) ===")
    
    # Way 1: Make it detected as AI-generated (target_label=1)
    print("Way 1: Making it detected as AI-generated...")
    perturbed_ai, _ = pgd_attack(
        model=model,
        processor=processor,
        image=trump_img,
        target_label=1,
        eps=0.005,
        alpha=0.001,
        steps=100,
        device=device
    )
    pred_ai, conf_ai, _ = predict_image(model=model, processor=processor, image=perturbed_ai, device=device)
    print(f"  Result: {pred_ai} with confidence {conf_ai:.4f}")
    
    # Save perturbed trump image (AI)
    perturbed_ai_path = "results/originals/trump_fake_perturbed_to_ai.jpg"
    perturbed_ai.save(perturbed_ai_path, "JPEG")
    
    visualize_attack_comparison(
        original=trump_img,
        perturbed=perturbed_ai,
        orig_pred=trump_pred,
        orig_conf=trump_conf,
        pert_pred=pred_ai,
        pert_conf=conf_ai,
        save_path="results/images/requirement5_trump_to_ai.png"
    )
    
    # Way 2: Make it detected as Real (target_label=0)
    print("Way 2: Making it detected as Real...")
    perturbed_real, _ = pgd_attack(
        model=model,
        processor=processor,
        image=trump_img,
        target_label=0,
        eps=0.005,
        alpha=0.001,
        steps=100,
        device=device
    )
    pred_real, conf_real, _ = predict_image(model=model, processor=processor, image=perturbed_real, device=device)
    print(f"  Result: {pred_real} with confidence {conf_real:.4f}")
    
    # Save perturbed trump image (Real)
    perturbed_real_path = "results/originals/trump_fake_perturbed_to_real.jpg"
    perturbed_real.save(perturbed_real_path, "JPEG")
    
    visualize_attack_comparison(
        original=trump_img,
        perturbed=perturbed_real,
        orig_pred=trump_pred,
        orig_conf=trump_conf,
        pert_pred=pred_real,
        pert_conf=conf_real,
        save_path="results/images/requirement5_trump_to_real.png"
    )
    
    # Calculate differences between perturbed images and original
    print("\nCalculating differences between perturbed images and original...")
    metrics_ai = calculate_image_differences(original=trump_img, perturbed=perturbed_ai)
    metrics_real = calculate_image_differences(original=trump_img, perturbed=perturbed_real)
    
    print(f"Perturbed to AI vs Original:")
    print(f"  SSIM: {metrics_ai['ssim']:.6f}, PSNR: {metrics_ai['psnr']:.2f} dB")
    print(f"Perturbed to Real vs Original:")
    print(f"  SSIM: {metrics_real['ssim']:.6f}, PSNR: {metrics_real['psnr']:.2f} dB")
    
    # Calculate difference between the two perturbed versions
    print("\nCalculating difference between the two perturbed versions...")
    diff_metrics = calculate_image_differences(original=perturbed_ai, perturbed=perturbed_real)
    print(f"Perturbed AI vs Perturbed Real:")
    print(f"  SSIM: {diff_metrics['ssim']:.6f}, PSNR: {diff_metrics['psnr']:.2f} dB")
    print(f"  L2 distance: {diff_metrics['l2_distance']:.2f}, Mean pixel diff: {diff_metrics['mean_pixel_diff']:.6f}")
    
    # Visualize the difference between the two perturbed versions
    visualize_difference(
        perturbed1=perturbed_ai,
        perturbed2=perturbed_real,
        pert1_label="Perturbed to AI-generated",
        pert2_label="Perturbed to Real",
        metrics=diff_metrics,
        save_path="results/images/requirement5_trump_difference.png"
    )
    print("Saved difference visualization to results/images/requirement5_trump_difference.png")
    
    # Save trump attack results
    trump_attack_results = {
        "original": {
            "predicted_label": trump_pred,
            "confidence": float(trump_conf)
        },
        "attack_to_ai": {
            "predicted_label": pred_ai,
            "confidence": float(conf_ai),
            "success": trump_pred != pred_ai
        },
        "attack_to_real": {
            "predicted_label": pred_real,
            "confidence": float(conf_real),
            "success": trump_pred != pred_real
        },
        "metrics_vs_original": {
            "perturbed_to_ai": metrics_ai,
            "perturbed_to_real": metrics_real
        }
    }
    with open("results/trump_attack_results.json", "w") as f:
        json.dump(trump_attack_results, f, indent=2)
    
    print("\nAll requirements completed! Check results/images/ for outputs.")
    print("Data saved to results/*.json files for report generation.")

if __name__ == "__main__":
    main()

