"""
Advanced requirement 6: False positive analysis.
Test more custom images to find cases where the detector incorrectly says real images are AI-generated.
"""
import os
import random
import json
import glob
from PIL import Image
from tqdm import tqdm

from load_model import load_detector, predict_image

random.seed(2242)

def find_false_positives(n_test_images=None):
    """Test custom true images to find false positives.
    
    Args:
        n_test_images: Ignored, kept for compatibility. All images in custom_true_images are tested.
    """
    print("Loading model...")
    model, processor, device = load_detector()
    
    # Load custom true images from the directory
    custom_images_dir = "custom_true_images"
    if not os.path.exists(custom_images_dir):
        raise FileNotFoundError(f"Directory {custom_images_dir} not found")
    
    # Find all JPG/JPEG images in the directory
    image_paths = glob.glob(os.path.join(custom_images_dir, "*.jpg")) + \
                  glob.glob(os.path.join(custom_images_dir, "*.jpeg")) + \
                  glob.glob(os.path.join(custom_images_dir, "*.JPG")) + \
                  glob.glob(os.path.join(custom_images_dir, "*.JPEG"))
    
    if not image_paths:
        raise ValueError(f"No JPG images found in {custom_images_dir}")
    
    print(f"Found {len(image_paths)} custom true images to test...")
    
    false_positives = []
    all_results = []
    
    for idx, image_path in enumerate(tqdm(image_paths, desc="Testing custom true images")):
        try:
            image = Image.open(image_path).convert("RGB")
            pred, conf, _ = predict_image(model=model, processor=processor, image=image, device=device)
            
            image_filename = os.path.basename(image_path)
            result = {
                "image_id": idx + 1,
                "image_filename": image_filename,
                "image_path": image_path,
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
                output_path = f"results/false_positives/false_positive_{len(false_positives)}_{image_filename}"
                image.save(output_path, "JPEG")
                result["saved_path"] = output_path
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue
    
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
    find_false_positives()

