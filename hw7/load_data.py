"""
Download and extract images from the dataset.
"""
import random
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

random.seed(2242)

def load_dataset_images():
    """Load the OpenDeepfake dataset."""
    dataset = load_dataset("prithivMLmods/OpenDeepfake-Preview")
    return dataset

def extract_images(dataset, n_ai, n_real):
    """Extract n_ai AI images and n_real real images."""
    ai_images = []
    real_images = []
    
    # Get the first available split
    split_name = list(dataset.keys())[0] if dataset.keys() else "train"
    train_data = dataset[split_name]
    
    # Separate AI and real images based on labels
    for item in tqdm(train_data, desc="Extracting images", leave=False):
        label = item.get("label", item.get("Label", item.get("LABEL", None)))
        
        # Check if it's AI-generated (label 1, "AI", "fake", etc.)
        if label == 1 or (isinstance(label, str) and ("fake" in label.lower() or "ai" in label.lower())):
            if len(ai_images) < n_ai and "image" in item:
                ai_images.append(item)
        # Check if it's real (label 0, "Real", "real", etc.)
        elif label == 0 or (isinstance(label, str) and "real" in label.lower() and "fake" not in label.lower()):
            if len(real_images) < n_real and "image" in item:
                real_images.append(item)
    
    # If we don't have enough, randomly sample from available images
    if len(ai_images) < n_ai or len(real_images) < n_real:
        all_items = [item for item in train_data if "image" in item]
        random.shuffle(all_items)
        
        for item in all_items:
            if len(ai_images) < n_ai:
                ai_images.append(item)
            elif len(real_images) < n_real:
                real_images.append(item)
            if len(ai_images) >= n_ai and len(real_images) >= n_real:
                break
    
    return ai_images[:n_ai], real_images[:n_real]

