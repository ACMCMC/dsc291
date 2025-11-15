"""
PGD (Projected Gradient Descent) attack implementation.
"""
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm

def pgd_attack(model, processor, image, target_label, eps, alpha, steps, device):
    """
    Apply PGD attack to fool the detector.
    
    Args:
        model: The detector model
        processor: Image processor
        image: PIL Image
        target_label: Target label (0 for real, 1 for AI-generated)
        eps: Maximum perturbation magnitude
        alpha: Step size
        steps: Number of attack steps
        device: Device to run on (cuda/mps/cpu)
    """
    # Convert image to tensor
    inputs = processor(image, return_tensors="pt")
    x = inputs["pixel_values"].clone().detach().to(device)
    
    # Initialize perturbation randomly in epsilon ball
    delta = torch.empty_like(x).uniform_(-eps, eps).to(device)
    delta.requires_grad = True
    
    for step in tqdm(range(steps), desc="PGD steps", leave=False):
        # Forward pass
        outputs = model(pixel_values=x + delta)
        logits = outputs.logits
        
        # Loss: maximize probability of target class
        target = torch.tensor([target_label]).to(device)
        loss = -F.cross_entropy(logits, target)
        
        # Backward pass
        loss.backward()
        
        # Update perturbation
        with torch.no_grad():
            grad = delta.grad.sign()
            delta.data = delta.data + alpha * grad
            # Project to epsilon ball
            delta.data = torch.clamp(delta.data, -eps, eps)
            # Clip to valid image range
            perturbed = x + delta.data
            perturbed = torch.clamp(perturbed, 0, 1)
            delta.data = perturbed - x
            delta.grad.zero_()
    
    # Create perturbed image
    perturbed = x + delta.detach()
    perturbed = torch.clamp(perturbed, 0, 1)
    
    # Convert back to PIL Image
    # Note: processor may normalize, so we need to handle denormalization
    # For now, assume values are in [0,1] range
    perturbed_np = perturbed.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    # Clip to valid range and convert to uint8
    perturbed_np = np.clip(perturbed_np, 0, 1)
    perturbed_np = (perturbed_np * 255).astype(np.uint8)
    perturbed_image = Image.fromarray(perturbed_np)
    
    return perturbed_image, delta

