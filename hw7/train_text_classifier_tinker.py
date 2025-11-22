"""
Advanced requirements 7-8: Train a text classifier for AI-generated vs human text using Tinker API.
"""
import os
import json
import random
import numpy as np
import sys
from datasets import load_dataset
from transformers import AutoTokenizer
import matplotlib.pyplot as plt
from tqdm import tqdm

try:
    from dotenv import load_dotenv
    import os
    env_path = os.path.join(os.path.dirname(__file__), '.env')
    if os.path.exists(env_path):
        load_dotenv(env_path)
    else:
        load_dotenv()
except ImportError:
    pass  # dotenv is optional

# Check Python version before importing tinker
if sys.version_info < (3, 11):
    raise ValueError(f"Tinker requires Python >= 3.11, but you have Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

from tinker import ServiceClient, types

# Set seeds for determinism
random.seed(2242)
np.random.seed(2242)

def load_and_prepare_data(max_samples=1000):
    """Load and prepare the AI-human text dataset."""
    print("Loading dataset...")
    dataset = load_dataset("andythetechnerd03/AI-human-text")
    
    # Get the train split
    train_data = dataset.get("train", dataset[list(dataset.keys())[0]])
    
    texts = []
    labels = []
    
    # Map labels: "human" -> 0, "AI" -> 1
    # Try different label formats
    label_map = {"human": 0, "AI": 1, "Human": 0, "ai": 1, "human-written": 0, "ai-generated": 1, "Human-written": 0, "AI-generated": 1}
    
    ai_count = 0
    human_count = 0
    max_per_class = max_samples // 2
    
    for item in train_data:
        if len(texts) >= max_samples:
            break
        
        # Handle both dict and Dataset row formats
        # Dataset uses 'generated' column: 0 = human, 1 = AI-generated
        if isinstance(item, dict):
            text = item.get("text", "")
            generated = item.get("generated", 0)
        else:
            text = getattr(item, "text", "")
            generated = getattr(item, "generated", 0)
        
        # Convert: 0 = human (label 0), 1 = AI-generated (label 1)
        label = int(generated) if generated in [0, 1] else 0
        
        if text:
            # Balance classes
            if label == 1 and ai_count >= max_per_class:
                continue
            if label == 0 and human_count >= max_per_class:
                continue
            
            texts.append(text)
            labels.append(label)
            
            if label == 1:
                ai_count += 1
            else:
                human_count += 1
    
    print(f"Loaded {len(texts)} samples (subset)")
    print(f"Label distribution: {sum(labels)} AI-generated, {len(labels) - sum(labels)} human")
    
    return texts, labels

def prepare_training_data(texts, labels, tokenizer, max_length=512):
    """Convert classification samples to Tinker training format."""
    training_data = []
    
    class_names = ["Human", "AI-generated"]
    
    for text, label in zip(texts, labels):
        # Format as instruction-following task
        # The model learns to output the class name
        instruction = f"Classify the following text as either 'Human-written' or 'AI-generated':\n\n{text}\n\nClassification:"
        target = class_names[label]
        
        # Apply chat template if available
        try:
            messages = [
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": target}
            ]
            chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except:
            # Fallback if no chat template
            chat_text = f"{instruction}\n{target}"
        
        # Tokenize instruction and target separately to compute loss weights correctly
        instruction_tokens = tokenizer.encode(instruction, add_special_tokens=True, max_length=max_length-20, truncation=True)
        target_tokens_list = tokenizer.encode(target, add_special_tokens=False)
        
        # Combine
        tokens = instruction_tokens + target_tokens_list
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
        
        # Create training datum
        model_input = types.ModelInput.from_ints(tokens)
        
        # Shift by 1 for next token prediction
        shifted_target = tokens[1:] + [tokenizer.eos_token_id]
        
        # Loss weights: only train on target tokens (the class name)
        # Set weights to 0 for instruction tokens, 1 for target tokens
        loss_weights = [0.0] * len(instruction_tokens) + [1.0] * len(target_tokens_list)
        if len(loss_weights) > len(shifted_target):
            loss_weights = loss_weights[:len(shifted_target)]
        elif len(loss_weights) < len(shifted_target):
            loss_weights = loss_weights + [0.0] * (len(shifted_target) - len(loss_weights))
        
        target_tokens = shifted_target
        
        datum = types.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": types.TensorData(
                    data=target_tokens,
                    dtype="int64",
                    shape=[len(target_tokens)]
                ),
                "weights": types.TensorData(
                    data=loss_weights,
                    dtype="float32",
                    shape=[len(loss_weights)]
                )
            }
        )
        
        training_data.append(datum)
    
    return training_data

def train_classifier_with_tinker():
    """Train the text classifier using Tinker API."""
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY not found. Set it in .env file or environment variable.")
    
    # Load data - 10k training, 1k val, 1k test samples
    # With batch_size=64: 10000 samples = 156 batches/epoch = ~468 batches total (3 epochs)
    # 468 batches × 3 min = ~23.4 hours total training time
    # NOTE: This will take a long time due to slow API calls (~3 min per batch)
    texts, labels = load_and_prepare_data(max_samples=12000)
    
    # Split: 10000 train, 1000 val, 1000 test
    n_train = 10000
    n_val = 1000
    n_test = 1000
    
    if n_test < 0:
        raise ValueError(f"Not enough samples: need at least {n_train + n_val}, got {len(texts)}")
    
    indices = list(range(len(texts)))
    random.shuffle(indices)
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train+n_val]
    test_indices = indices[n_train+n_val:n_train+n_val+n_test]
    
    train_texts = [texts[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    val_texts = [texts[i] for i in val_indices]
    val_labels = [labels[i] for i in val_indices]
    test_texts = [texts[i] for i in test_indices]
    test_labels = [labels[i] for i in test_indices]
    
    print(f"Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}")
    
    # Load tokenizer
    model_name = "meta-llama/Llama-3.1-8B"  # Using Llama 8B as required by assignment
    print(f"Loading tokenizer for: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Initialize Tinker service client
    print("Initializing Tinker service client...")
    service_client = ServiceClient()
    
    # Create LoRA training client
    print("Creating LoRA training client...")
    training_client = service_client.create_lora_training_client(
        base_model=model_name,
        rank=32,
    )
    
    # Prepare training data
    print("Preparing training data...")
    train_data = prepare_training_data(train_texts, train_labels, tokenizer)
    val_data = prepare_training_data(val_texts, val_labels, tokenizer)
    
    print(f"Training data: {len(train_data)} samples")
    print(f"Validation data: {len(val_data)} samples")
    
    # Training loop
    # NOTE: Each batch takes ~2-3 minutes, so we need to balance dataset size vs training time
    num_epochs = 1
    batch_size = 32  # Reduced batch size for better gradient updates
    learning_rate = 5e-5
    
    print(f"\nStarting training...")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    
    train_losses = []
    val_losses = []
    val_accuracies = []
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Shuffle training data
        random.shuffle(train_data)
        
        # Training
        epoch_train_losses = []
        adam_params = types.AdamParams(
            learning_rate=learning_rate,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8
        )
        
        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i+batch_size]
            
            # Forward and backward pass
            fwd_bwd_future = training_client.forward_backward(
                data=batch,
                loss_fn="cross_entropy"
            )
            fwd_bwd_result = fwd_bwd_future.result()
            
            # Get loss from metrics
            metrics = fwd_bwd_result.metrics or {}
            # Debug: print metrics keys on first batch of each epoch
            if i == 0:
                print(f"  Epoch {epoch+1} - Batch 0 - Metrics keys: {list(metrics.keys())}")
                if epoch == 0:
                    print(f"  Epoch {epoch+1} - Batch 0 - Metrics values: {metrics}")
            
            # Try different ways to extract loss
            loss = None
            
            # Method 1: loss:sum / n_tokens_nonpad:sum (normalized per token)
            if 'loss:sum' in metrics and 'n_tokens_nonpad:sum' in metrics:
                loss_sum = metrics['loss:sum']
                n_nonpad = metrics['n_tokens_nonpad:sum']
                if isinstance(loss_sum, (int, float)) and isinstance(n_nonpad, (int, float)) and n_nonpad > 0:
                    loss = float(loss_sum) / float(n_nonpad)
            
            # Method 2: loss:mean (already normalized)
            elif 'loss:mean' in metrics:
                loss = float(metrics['loss:mean'])
            
            # Method 3: loss (direct)
            elif 'loss' in metrics:
                loss = float(metrics['loss'])
            
            # Method 4: loss:sum / batch_size (approximate per-sample loss)
            elif 'loss:sum' in metrics:
                loss_sum = metrics['loss:sum']
                if isinstance(loss_sum, (int, float)):
                    # Approximate: divide by batch size to get per-sample loss
                    batch_size_actual = len(batch)
                    if batch_size_actual > 0:
                        loss = float(loss_sum) / float(batch_size_actual)
                    else:
                        loss = float(loss_sum)
            
            if loss is None:
                if i == 0:
                    print(f"  Warning: Could not extract loss from metrics: {metrics}")
                loss = 0.0
            
            # Debug: show extracted loss for first batch of each epoch
            if i == 0:
                print(f"  Epoch {epoch+1} - Batch 0 - Extracted loss: {loss:.6f}")
            
            # Optimizer step
            optim_future = training_client.optim_step(adam_params)
            optim_future.result()
            
            epoch_train_losses.append(loss)
        
        avg_train_loss = np.mean(epoch_train_losses) if epoch_train_losses else 0.0
        train_losses.append(avg_train_loss)
        print(f"  Train loss: {avg_train_loss:.6f} (from {len(epoch_train_losses)} batches)")
        if len(epoch_train_losses) == 0:
            print(f"  WARNING: No training loss values collected!")
        
        # Validation
        val_correct = 0
        val_total = 0
        epoch_val_losses = []
        
        for i in range(0, len(val_data), batch_size):
            batch = val_data[i:i+batch_size]
            fwd_bwd_future = training_client.forward_backward(
                data=batch,
                loss_fn="cross_entropy"
            )
            fwd_bwd_result = fwd_bwd_future.result()
            metrics = fwd_bwd_result.metrics or {}
            
            # Debug: print metrics on first validation batch
            if i == 0 and epoch == 0:
                print(f"  Val Epoch {epoch+1} - Batch 0 - Metrics keys: {list(metrics.keys())}")
                print(f"  Val Epoch {epoch+1} - Batch 0 - Metrics values: {metrics}")
            
            # Extract validation loss - use same logic as training loss
            loss = None
            
            # Method 1: loss:sum / n_tokens_nonpad:sum (normalized per token)
            if 'loss:sum' in metrics and 'n_tokens_nonpad:sum' in metrics:
                loss_sum = metrics['loss:sum']
                n_nonpad = metrics['n_tokens_nonpad:sum']
                if isinstance(loss_sum, (int, float)) and isinstance(n_nonpad, (int, float)) and n_nonpad > 0:
                    loss = float(loss_sum) / float(n_nonpad)
            
            # Method 2: loss:mean (already normalized)
            elif 'loss:mean' in metrics:
                loss = float(metrics['loss:mean'])
            
            # Method 3: loss (direct)
            elif 'loss' in metrics:
                loss = float(metrics['loss'])
            
            # Method 4: loss:sum / batch_size (approximate per-sample loss)
            elif 'loss:sum' in metrics:
                loss_sum = metrics['loss:sum']
                if isinstance(loss_sum, (int, float)):
                    # Approximate: divide by batch size to get per-sample loss
                    batch_size_actual = len(batch)
                    if batch_size_actual > 0:
                        loss = float(loss_sum) / float(batch_size_actual)
                    else:
                        loss = float(loss_sum)
            
            if loss is None:
                if i == 0:
                    print(f"  Val Debug - Could not extract loss from metrics: {metrics}")
                loss = 0.0
            
            # Debug: show extracted loss for first validation batch
            if i == 0:
                print(f"  Val Epoch {epoch+1} - Batch 0 - Extracted loss: {loss:.6f}, batch_size: {len(batch)}")
            
            epoch_val_losses.append(loss)
        
        avg_val_loss = np.mean(epoch_val_losses) if epoch_val_losses else 0.0
        val_losses.append(avg_val_loss)
        print(f"  Val loss: {avg_val_loss:.6f} (from {len(epoch_val_losses)} batches)")
        if len(epoch_val_losses) == 0:
            print(f"  WARNING: No validation loss values collected!")
        
        # Evaluate accuracy on validation set
        # Get sampling client for evaluation
        sampling_client = training_client.save_weights_and_get_sampling_client(name=f"temp_model_epoch_{epoch}")
        
        val_correct = 0
        val_total_eval = 0
        # Evaluate on subset of validation samples for speed (100 samples instead of 1000)
        # Each sample takes ~1-2 seconds, so 100 samples = ~2-3 minutes vs 1000 = ~25 minutes
        val_eval_samples = min(100, len(val_texts))
        val_eval_indices = random.sample(range(len(val_texts)), val_eval_samples)
        for idx in val_eval_indices:
            text = val_texts[idx]
            label = val_labels[idx]
            instruction = f"Classify the following text as either 'Human-written' or 'AI-generated':\n\n{text}\n\nClassification:"
            try:
                messages = [{"role": "user", "content": instruction}]
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except:
                prompt_text = f"{instruction}\n"
            
            # Tokenize and create ModelInput
            prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=True)
            prompt = types.ModelInput.from_ints(prompt_tokens)
            
            sample_future = sampling_client.sample(
                prompt=prompt,
                num_samples=1,
                sampling_params=types.SamplingParams(
                    max_tokens=10,
                    temperature=0.1
                )
            )
            response = sample_future.result()
            # Handle SampleResponse object - extract text from sequences
            if hasattr(response, 'sequences') and len(response.sequences) > 0:
                generated_tokens = response.sequences[0].tokens
                generated = tokenizer.decode(generated_tokens).strip()
            else:
                generated = str(response).strip()
            
            predicted_label = 1 if "AI-generated" in generated or "AI" in generated else 0
            if predicted_label == label:
                val_correct += 1
            val_total_eval += 1
        
        val_accuracy = val_correct / val_total_eval if val_total_eval > 0 else 0.0
        if val_total_eval == 0:
            print(f"  WARNING: No validation samples evaluated!")
        val_accuracies.append(val_accuracy)
        print(f"  Val accuracy: {val_accuracy:.4f} ({val_correct}/{val_total_eval} samples evaluated)")
    
    # Final model
    print("\nSaving final model...")
    sampling_client = training_client.save_weights_and_get_sampling_client(name="ai_text_classifier")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_correct = 0
    test_total = 0
    
    for text, label in tqdm(zip(test_texts, test_labels), total=len(test_texts), desc="Testing"):
        instruction = f"Classify the following text as either 'Human-written' or 'AI-generated':\n\n{text}\n\nClassification:"
        try:
            messages = [{"role": "user", "content": instruction}]
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except:
            prompt_text = f"{instruction}\n"
        
        # Tokenize and create ModelInput
        prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=True)
        prompt = types.ModelInput.from_ints(prompt_tokens)
        
        sample_future = sampling_client.sample(
            prompt=prompt,
            num_samples=1,
            sampling_params=types.SamplingParams(
                max_tokens=10,
                temperature=0.1
            )
        )
        response = sample_future.result()
        # Handle SampleResponse object - extract text from sequences
        if hasattr(response, 'sequences') and len(response.sequences) > 0:
            generated_tokens = response.sequences[0].tokens
            generated = tokenizer.decode(generated_tokens).strip()
        else:
            generated = str(response).strip()
        
        predicted_label = 1 if "AI-generated" in generated or "AI" in generated else 0
        if predicted_label == label:
            test_correct += 1
        test_total += 1
    
    test_accuracy = test_correct / test_total if test_total > 0 else 0.0
    
    print(f"\nTest Results:")
    print(f"  Accuracy: {test_accuracy:.4f}")
    print(f"  Correct: {test_correct}/{test_total}")
    
    # Plot learning curves
    plot_learning_curves(train_losses, val_losses, val_accuracies)
    
    # Save history
    history = {
        "train_loss": train_losses,
        "val_loss": val_losses,
        "val_accuracy": val_accuracies,
        "test_accuracy": test_accuracy
    }
    
    os.makedirs("checkpoints", exist_ok=True)
    with open("checkpoints/text_classifier_tinker_history.json", "w") as f:
        json.dump(history, f, indent=2)
    
    return training_client, sampling_client, {"test_accuracy": test_accuracy}, history

def plot_learning_curves(train_losses, val_losses, val_accuracies):
    """Plot learning curves from training history."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Training loss
    axes[0].plot(epochs, train_losses, label="Train Loss", marker="o")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(True)
    
    # Validation loss
    axes[1].plot(epochs, val_losses, label="Val Loss", marker="s", color="orange")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("Validation Loss")
    axes[1].legend()
    axes[1].grid(True)
    
    # Validation accuracy
    axes[2].plot(epochs, val_accuracies, label="Val Accuracy", marker="^", color="green")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_title("Validation Accuracy")
    axes[2].legend()
    axes[2].grid(True)
    axes[2].set_ylim([0, 1])
    
    plt.tight_layout()
    os.makedirs("results/images", exist_ok=True)
    plt.savefig("results/images/text_classifier_learning_curves.pdf", format="pdf", bbox_inches="tight")
    plt.close()
    
    print("Saved learning curves to results/images/text_classifier_learning_curves.pdf")

if __name__ == "__main__":
    training_client, sampling_client, test_results, history = train_classifier_with_tinker()

