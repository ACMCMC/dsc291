"""
Load the off-the-shelf DeepFake detector model.
"""
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def load_detector():
    """Load the DeepFake detector model and processor."""
    device = get_device()
    model_name = "prithivMLmods/deepfake-detector-model-v1"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    return model, processor, device

def predict_image(model, processor, image, device):
    """Get prediction and confidence for an image."""
    inputs = processor(image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
    
    predicted_class_idx = logits.argmax(-1).item()
    confidence = probs[0][predicted_class_idx].item()
    
    # Assuming class 0 is "real" and class 1 is "AI-generated"
    class_names = ["Real", "AI-generated"]
    predicted_class = class_names[predicted_class_idx]
    
    return predicted_class, confidence, logits

