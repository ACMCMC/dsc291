"""
Advanced requirement 6: False positive analysis.
Test more custom images to find cases where the detector incorrectly says real images are AI-generated.
"""
import os
import random
import json
from PIL import Image
from tqdm import tqdm

from load_model import load_detector, predict_image
from load_data import load_dataset_images, extract_images

random.seed(2242)

def find_false_positives(n_test_images=50):
    """Test real images to find false positives."""
    print("Loading model...")
    model, processor, device = load_detector()
    
    print("Loading dataset...")
    dataset = load_dataset_images()
    
    # Extract more real images for testing
    print(f"Extracting {n_test_images} real images for testing...")
    _, real_images = extract_images(dataset=dataset, n_ai=0, n_real=n_test_images)
    
    false_positives = []
    all_results = []
    
    for idx, item in enumerate(tqdm(real_images, desc="Testing real images")):
        if "image" not in item:
            continue
        
        image = item["image"]
        pred, conf, _ = predict_image(model=model, processor=processor, image=image, device=device)
        
        result = {
            "image_id": idx + 1,
            "true_label": "Real",
            "predicted_label": pred,
            "confidence": conf,
            "is_false_positive": pred == "AI-generated"
        }
        
        all_results.append(result)
        
        if pred == "AI-generated":
            false_positives.append(result)
            # Save the false positive image
            os.makedirs("results/false_positives", exist_ok=True)
            image_path = f"results/false_positives/false_positive_{len(false_positives)}.jpg"
            image.save(image_path, "JPEG")
            result["image_path"] = image_path
    
    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/false_positive_analysis.json", "w") as f:
        json.dump({
            "total_tested": len(all_results),
            "false_positives_count": len(false_positives),
            "false_positives": false_positives,
            "all_results": all_results
        }, f, indent=2)
    
    print(f"\nTested {len(all_results)} real images")
    print(f"Found {len(false_positives)} false positives")
    
    if false_positives:
        print("\nFalse positives found:")
        for fp in false_positives:
            print(f"  Image {fp['image_id']}: Predicted as '{fp['predicted_label']}' with confidence {fp['confidence']:.4f}")
    else:
        print("\nNo false positives found in the tested images.")
    
    return false_positives, all_results

if __name__ == "__main__":
    find_false_positives(n_test_images=50)

