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
    
    # Note: processor normalizes to mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
    # So x is in [-1, 1] range, not [0, 1]
    # Epsilon and alpha are specified in original [0,1] space, so we scale them for normalized space
    # normalized = (original - 0.5) / 0.5, so a change of eps in original becomes eps/0.5 in normalized
    eps_normalized = eps / 0.5
    alpha_normalized = alpha / 0.5

    # Initialize perturbation randomly in epsilon ball (in normalized space)
    delta = torch.empty_like(x).uniform_(-eps_normalized, eps_normalized).to(device)
    delta.requires_grad = True
    
    # Early stopping threshold: 90% confidence
    confidence_threshold = 0.90
    
    for step in tqdm(range(steps), desc="PGD steps", leave=False):
        # Forward pass
        outputs = model(pixel_values=x + delta)
        logits = outputs.logits
        
        # Check if we've reached target confidence
        probs = torch.softmax(logits, dim=-1)
        target_confidence = probs[0][target_label].item()
        
        if target_confidence >= confidence_threshold:
            # Early stop: we've achieved target confidence
            break
        
        # Loss: maximize probability of target class
        target = torch.tensor([target_label]).to(device)
        loss = -F.cross_entropy(logits, target)
        
        # Backward pass
        loss.backward()
        
            # Update perturbation
        with torch.no_grad():
            grad = delta.grad.sign()
            delta.data = delta.data + alpha_normalized * grad
            # Project to epsilon ball (in normalized space)
            delta.data = torch.clamp(delta.data, -eps_normalized, eps_normalized)
            # Clip to valid normalized range [-1, 1]
            perturbed = x + delta.data
            perturbed = torch.clamp(perturbed, -1, 1)
            delta.data = perturbed - x
            delta.grad.zero_()
    
    # Create perturbed image
    perturbed = x + delta.detach()
    perturbed = torch.clamp(perturbed, -1, 1)
    
    # Convert back to PIL Image
    # Denormalize: processor uses mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
    # So normalized = (original - 0.5) / 0.5, therefore original = normalized * 0.5 + 0.5
    perturbed_np = perturbed.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    # Denormalize from [-1, 1] to [0, 1]
    perturbed_np = perturbed_np * 0.5 + 0.5
    # Clip to valid range and convert to uint8
    perturbed_np = np.clip(perturbed_np, 0, 1)
    perturbed_np = (perturbed_np * 255).astype(np.uint8)
    perturbed_image = Image.fromarray(perturbed_np)
    
    return perturbed_image, delta

