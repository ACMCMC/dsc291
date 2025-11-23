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
    """Convert classification samples to Tinker training format.
    
    Format: Text:\n{text}\n\nPrediction:\n{0 or 1}
    We train the model to predict a single token (0 or 1) and use softmax on those tokens for prediction.
    """
    training_data = []
    
    # Get token IDs for "0" and "1"
    token_0_id = tokenizer.encode("0", add_special_tokens=False)[0]
    token_1_id = tokenizer.encode("1", add_special_tokens=False)[0]
    
    for text, label in zip(texts, labels):
        # Format: Text:\n{text}\n\nPrediction:\n{0 or 1}
        instruction = f"Text:\n{text}\n\nPrediction:\n"
        target_token_id = token_1_id if label == 1 else token_0_id  # 1 for AI-generated, 0 for human
        
        # Tokenize instruction
        instruction_tokens = tokenizer.encode(instruction, add_special_tokens=True, max_length=max_length-5, truncation=True)
        
        # Add target token (0 or 1)
        tokens = instruction_tokens + [target_token_id]
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
        
        # Create training datum
        model_input = types.ModelInput.from_ints(tokens)
        
        # Shift by 1 for next token prediction
        # shifted_target[i] corresponds to predicting tokens[i+1]
        shifted_target = tokens[1:] + [tokenizer.eos_token_id]
        
        # Loss weights: ONLY optimize on the position where we predict the 0/1 token
        # The shifted_target predicts each token in sequence, so:
        # - shifted_target[0] predicts tokens[1] (first token after start)
        # - shifted_target[len(instruction_tokens)-1] predicts tokens[len(instruction_tokens)] (the 0/1 token)
        # We want weight=1.0 only at the position predicting the 0/1 token, weight=0.0 everywhere else
        
        # The prediction token is at position len(instruction_tokens) in tokens
        # In shifted_target, this corresponds to position len(instruction_tokens) - 1
        prediction_position = len(instruction_tokens) - 1
        
        # Initialize all weights to 0.0
        loss_weights = [0.0] * len(shifted_target)
        
        # Only set weight=1.0 at the position where we predict the 0/1 token
        if 0 <= prediction_position < len(loss_weights):
            loss_weights[prediction_position] = 1.0
        else:
            # Fallback: if position is out of bounds, weight the last position
            if len(loss_weights) > 0:
                loss_weights[-1] = 1.0
        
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

def predict_with_softmax(sampling_client, tokenizer, text):
    """Predict using the new format: Text:\n{text}\n\nPrediction:\n
    Returns logits for tokens 0 and 1, applies softmax to get probabilities.
    """
    # Get token IDs for "0" and "1"
    token_0_id = tokenizer.encode("0", add_special_tokens=False)[0]
    token_1_id = tokenizer.encode("1", add_special_tokens=False)[0]
    
    # Format prompt
    prompt = f"Text:\n{text}\n\nPrediction:\n"
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=True)
    prompt_input = types.ModelInput.from_ints(prompt_tokens)
    
    # For now, we'll sample and check the output, but ideally we'd get logits
    # Note: Tinker's sample() doesn't directly give logits, so we sample and parse
    sample_future = sampling_client.sample(
        prompt=prompt_input,
        num_samples=1,
        sampling_params=types.SamplingParams(
            max_tokens=1,  # Only need one token (0 or 1)
            temperature=0.1
        )
    )
    response = sample_future.result()
    
    if hasattr(response, 'sequences') and len(response.sequences) > 0:
        generated_tokens = response.sequences[0].tokens
        if len(generated_tokens) > 0:
            generated_token_id = generated_tokens[0]
            generated = tokenizer.decode([generated_token_id]).strip()
            
            # Check if it's 0 or 1
            if generated_token_id == token_0_id or generated == "0":
                predicted_label = 0
                confidence = 0.8  # Placeholder - would use softmax if we had logits
            elif generated_token_id == token_1_id or generated == "1":
                predicted_label = 1
                confidence = 0.8  # Placeholder - would use softmax if we had logits
            else:
                # Fallback: try to parse the text
                generated_full = tokenizer.decode(generated_tokens).strip()
                if "0" in generated_full or generated_token_id == token_0_id:
                    predicted_label = 0
                    confidence = 0.7
                elif "1" in generated_full or generated_token_id == token_1_id:
                    predicted_label = 1
                    confidence = 0.7
                else:
                    # Default to 0 if unclear
                    predicted_label = 0
                    confidence = 0.5
        else:
            predicted_label = 0
            confidence = 0.5
    else:
        predicted_label = 0
        confidence = 0.5
    
    return predicted_label, confidence

def train_classifier_with_tinker():
    """Train the text classifier using Tinker API."""
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY not found. Set it in .env file or environment variable.")
    
    # Load data - 1k training, 100 val, 1k test samples
    # With batch_size=32: 1000 samples = 32 batches/epoch
    # NOTE: Reduced dataset size for faster training
    texts, labels = load_and_prepare_data(max_samples=2100)
    
    # Split: 1000 train, 100 val, 1000 test
    n_train = 1000
    n_val = 100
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
    # Reduced rank to reduce model capacity and prevent overfitting
    lora_rank = 16  # Reduced from 32 to reduce overfitting
    print(f"Creating LoRA training client with rank {lora_rank}...")
    training_client = service_client.create_lora_training_client(
        base_model=model_name,
        rank=lora_rank,
    )
    
    # Prepare training data
    print("Preparing training data...")
    train_data = prepare_training_data(train_texts, train_labels, tokenizer)
    val_data = prepare_training_data(val_texts, val_labels, tokenizer)
    
    print(f"Training data: {len(train_data)} samples")
    print(f"Validation data: {len(val_data)} samples")
    
    # Training loop
    # NOTE: Each batch takes ~2-3 minutes, so we need to balance dataset size vs training time
    num_epochs = 5  # Increased epochs with early stopping
    batch_size = 32  # Reduced batch size for better gradient updates
    learning_rate = 1e-5  # Reduced learning rate to prevent overfitting
    # Note: Tinker API doesn't support weight_decay in AdamParams, so we rely on other techniques
    early_stopping_patience = 3  # Stop if val loss doesn't improve for 3 checkpoint validations (30 steps)
    min_improvement = 0.1  # Validation loss must improve by more than this to be considered improvement
    best_val_loss_checkpoint = float('inf')  # Best validation loss from checkpoint validations (every 10 steps)
    patience_counter = 0  # Counts checkpoint validations without improvement
    
    print(f"\nStarting training with regularization...")
    print(f"  Max epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  LoRA rank: {lora_rank} (reduced to prevent overfitting)")
    print(f"  Early stopping patience: {early_stopping_patience} checkpoint validations ({early_stopping_patience * 10} steps)")
    print(f"  Early stopping min improvement: {min_improvement} (val loss must improve by >{min_improvement} to count)")
    print(f"  Note: Using reduced LR, lower LoRA rank, and early stopping for regularization")
    
    train_losses = []  # Per-epoch averages
    train_losses_steps = []  # Per-step losses for detailed tracking
    val_losses = []  # Per-epoch averages
    val_losses_steps = []  # Per-step validation losses
    val_accuracies = []
    best_sampling_client = None  # Will store best model from early stopping
    global_step = 0  # Track global step number across epochs
    
    # Confirm shuffling and early stopping are enabled
    print(f"  ✓ Shuffling: Enabled (training data shuffled at start of each epoch)")
    print(f"  ✓ Early stopping: Enabled (patience={early_stopping_patience} checkpoint validations, checked every 10 steps)")
    print()
    
    break_early = False
    for epoch in range(num_epochs):
        if break_early:
            break
            
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Shuffle training data at the start of each epoch
        random.shuffle(train_data)
        print(f"  ✓ Training data shuffled for epoch {epoch + 1}")
        
        # Training
        epoch_train_losses = []
        # Note: Tinker API's AdamParams doesn't support weight_decay parameter
        # We rely on other regularization techniques (reduced LoRA rank, early stopping, lower LR)
        adam_params = types.AdamParams(
            learning_rate=learning_rate,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8
        )
        
        for i in range(0, len(train_data), batch_size):
            if break_early:
                break
                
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
            train_losses_steps.append(loss)  # Store step-level loss
            global_step += 1
            
            # Print loss for every batch
            batch_num = i // batch_size + 1
            total_batches = (len(train_data) + batch_size - 1) // batch_size
            print(f"  Step {global_step} (Batch {batch_num}/{total_batches}): Train loss = {loss:.6f}")
            
            # Run validation loss check every 10 steps
            if global_step % 10 == 0:
                print(f"  Computing validation loss at step {global_step}...")
                val_checkpoint_losses = []
                # Use a subset of validation data for speed (first 3 batches)
                val_checkpoint_batches = min(3, (len(val_data) + batch_size - 1) // batch_size)
                for val_i in range(0, min(val_checkpoint_batches * batch_size, len(val_data)), batch_size):
                    val_batch = val_data[val_i:val_i+batch_size]
                    val_fwd_bwd_future = training_client.forward_backward(
                        data=val_batch,
                        loss_fn="cross_entropy"
                    )
                    val_fwd_bwd_result = val_fwd_bwd_future.result()
                    val_metrics = val_fwd_bwd_result.metrics or {}
                    
                    # Extract validation loss using same logic
                    val_loss_check = None
                    if 'loss:sum' in val_metrics and 'n_tokens_nonpad:sum' in val_metrics:
                        val_loss_sum = val_metrics['loss:sum']
                        val_n_nonpad = val_metrics['n_tokens_nonpad:sum']
                        if isinstance(val_loss_sum, (int, float)) and isinstance(val_n_nonpad, (int, float)) and val_n_nonpad > 0:
                            val_loss_check = float(val_loss_sum) / float(val_n_nonpad)
                    elif 'loss:mean' in val_metrics:
                        val_loss_check = float(val_metrics['loss:mean'])
                    elif 'loss' in val_metrics:
                        val_loss_check = float(val_metrics['loss'])
                    elif 'loss:sum' in val_metrics:
                        val_loss_sum = val_metrics['loss:sum']
                        if isinstance(val_loss_sum, (int, float)):
                            val_batch_size_actual = len(val_batch)
                            if val_batch_size_actual > 0:
                                val_loss_check = float(val_loss_sum) / float(val_batch_size_actual)
                            else:
                                val_loss_check = float(val_loss_sum)
                    
                    if val_loss_check is not None:
                        val_checkpoint_losses.append(val_loss_check)
                
                if val_checkpoint_losses:
                    avg_val_checkpoint_loss = np.mean(val_checkpoint_losses)
                    val_losses_steps.append(avg_val_checkpoint_loss)  # Store checkpoint validation loss
                    print(f"  Step {global_step}: Train loss = {loss:.6f}, Val loss (checkpoint) = {avg_val_checkpoint_loss:.6f}")
                    
                    # Early stopping check based on checkpoint validation loss
                    improvement = best_val_loss_checkpoint - avg_val_checkpoint_loss
                    if improvement > min_improvement:
                        best_val_loss_checkpoint = avg_val_checkpoint_loss
                        patience_counter = 0
                        print(f"  ✓ Checkpoint validation loss improved to {avg_val_checkpoint_loss:.6f} (improvement: {improvement:.6f} > {min_improvement})")
                        # Save best model
                        best_sampling_client = training_client.save_weights_and_get_sampling_client(name=f"best_model_step_{global_step}")
                    else:
                        patience_counter += 1
                        if improvement > 0:
                            print(f"  Checkpoint validation loss improved by {improvement:.6f}, but less than threshold {min_improvement} (patience: {patience_counter}/{early_stopping_patience})")
                        else:
                            print(f"  Checkpoint validation loss did not improve (worse by {abs(improvement):.6f}, patience: {patience_counter}/{early_stopping_patience})")
                        
                        if patience_counter >= early_stopping_patience:
                            print(f"\nEarly stopping triggered at step {global_step} (after {patience_counter} checkpoint validations without improvement)")
                            print(f"Best checkpoint validation loss: {best_val_loss_checkpoint:.6f}")
                            # Break out of training loop
                            break_early = True
                            break
                else:
                    print(f"  Step {global_step}: Could not compute validation loss")
                # Note: Accuracy check is done at end of each epoch to avoid creating sampling_client too frequently
        
        avg_train_loss = np.mean(epoch_train_losses) if epoch_train_losses else 0.0
        train_losses.append(avg_train_loss)
        print(f"\n  Train loss: {avg_train_loss:.6f} (from {len(epoch_train_losses)} batches)")
        if len(epoch_train_losses) == 0:
            print(f"  WARNING: No training loss values collected!")
        
        # Full validation at end of epoch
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
            
            epoch_val_losses.append(loss)
            # Note: val_losses_steps only contains checkpoint validations (every 10 steps), not epoch-level validation batches
            
            # Print loss for every validation batch
            val_batch_num = i // batch_size + 1
            total_val_batches = (len(val_data) + batch_size - 1) // batch_size
            print(f"  Val Step (Batch {val_batch_num}/{total_val_batches}): Val loss = {loss:.6f}")
        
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
            predicted_label, _ = predict_with_softmax(sampling_client, tokenizer, text)
            if predicted_label == label:
                val_correct += 1
            val_total_eval += 1
        
        val_accuracy = val_correct / val_total_eval if val_total_eval > 0 else 0.0
        if val_total_eval == 0:
            print(f"  WARNING: No validation samples evaluated!")
        val_accuracies.append(val_accuracy)
        print(f"  Val accuracy: {val_accuracy:.4f} ({val_correct}/{val_total_eval} samples evaluated)")
        
        # Note: Early stopping is now based on checkpoint validations (every 10 steps), not epoch-level validation
    
    # Final model (use best model if early stopping was used, otherwise use latest)
    if break_early:
        print(f"\nEarly stopping was triggered. Using best model from checkpoint validation.")
        if best_sampling_client is not None:
            sampling_client = best_sampling_client
            print(f"Best checkpoint validation loss: {best_val_loss_checkpoint:.6f}")
        else:
            print("Warning: No best model saved, using current model")
            sampling_client = training_client.save_weights_and_get_sampling_client(name="ai_text_classifier")
    elif best_sampling_client is not None:
        print("\nUsing best model (from checkpoint validations)...")
        sampling_client = best_sampling_client
        print(f"Best checkpoint validation loss: {best_val_loss_checkpoint:.6f}")
    else:
        print("\nSaving final model...")
        sampling_client = training_client.save_weights_and_get_sampling_client(name="ai_text_classifier")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_correct = 0
    test_total = 0
    
    for text, label in tqdm(zip(test_texts, test_labels), total=len(test_texts), desc="Testing"):
        predicted_label, _ = predict_with_softmax(sampling_client, tokenizer, text)
        if predicted_label == label:
            test_correct += 1
        test_total += 1
    
    test_accuracy = test_correct / test_total if test_total > 0 else 0.0
    
    print(f"\nTest Results:")
    print(f"  Accuracy: {test_accuracy:.4f}")
    print(f"  Correct: {test_correct}/{test_total}")
    
    # Plot learning curves (with step-level data if available)
    plot_learning_curves(train_losses, val_losses, val_accuracies, 
                        train_losses_steps=train_losses_steps, 
                        val_losses_steps=val_losses_steps)
    
    # Save history (both epoch-level and step-level)
    history = {
        "train_loss": train_losses,  # Per-epoch averages
        "train_loss_steps": train_losses_steps,  # Per-step losses
        "val_loss": val_losses,  # Per-epoch averages
        "val_loss_steps": val_losses_steps,  # Per-step validation losses
        "val_accuracy": val_accuracies,
        "test_accuracy": test_accuracy
    }
    
    os.makedirs("checkpoints", exist_ok=True)
    with open("checkpoints/text_classifier_tinker_history.json", "w") as f:
        json.dump(history, f, indent=2)
    
    return training_client, sampling_client, {"test_accuracy": test_accuracy}, history

def plot_learning_curves(train_losses, val_losses, val_accuracies, train_losses_steps=None, val_losses_steps=None):
    """Plot learning curves from training history.
    
    Args:
        train_losses: Per-epoch training loss averages
        val_losses: Per-epoch validation loss averages
        val_accuracies: Per-epoch validation accuracies
        train_losses_steps: Per-step training losses (optional, for detailed view)
        val_losses_steps: Per-step validation losses (optional, for detailed view)
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Top row: Epoch-level plots
    # Training loss (epoch-level)
    axes[0, 0].plot(epochs, train_losses, label="Train Loss", marker="o")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Training Loss (Per Epoch)")
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Validation loss (epoch-level)
    axes[0, 1].plot(epochs, val_losses, label="Val Loss", marker="s", color="orange")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].set_title("Validation Loss (Per Epoch)")
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Bottom row: Step-level plots (if available) and accuracy
    if train_losses_steps is not None and len(train_losses_steps) > 0:
        # Step-level loss comparison
        steps = range(1, len(train_losses_steps) + 1)
        axes[1, 0].plot(steps, train_losses_steps, label="Train Loss (per step)", alpha=0.6, linewidth=0.5, color="blue")
        
        # Plot validation loss at checkpoint steps (validation happens every 10 steps)
        if val_losses_steps is not None and len(val_losses_steps) > 0:
            # Validation losses are computed every 10 steps: at steps 10, 20, 30, 40, etc.
            val_checkpoint_steps = [10 * (i + 1) for i in range(len(val_losses_steps))]
            
            # Only plot validation steps that are within the training steps range
            val_steps_to_plot = [s for s in val_checkpoint_steps if s <= len(train_losses_steps)]
            val_losses_to_plot = val_losses_steps[:len(val_steps_to_plot)]
            
            if len(val_steps_to_plot) > 0:
                axes[1, 0].plot(val_steps_to_plot, val_losses_to_plot, label="Val Loss (checkpoint, every 10 steps)", 
                              marker="s", color="orange", markersize=6, linewidth=2)
        
        axes[1, 0].set_xlabel("Step (Batch)")
        axes[1, 0].set_ylabel("Loss")
        axes[1, 0].set_title("Training vs Validation Loss (Per Step)")
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        axes[1, 0].set_yscale('log')  # Use log scale to better see the gap
    else:
        # If no step-level data, show epoch-level comparison
        axes[1, 0].plot(epochs, train_losses, label="Train Loss", marker="o")
        axes[1, 0].plot(epochs, val_losses, label="Val Loss", marker="s", color="orange")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Loss")
        axes[1, 0].set_title("Train vs Val Loss Comparison")
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        axes[1, 0].set_yscale('log')  # Use log scale to better see the gap
    
    # Validation accuracy
    axes[1, 1].plot(epochs, val_accuracies, label="Val Accuracy", marker="^", color="green")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Accuracy")
    axes[1, 1].set_title("Validation Accuracy")
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    axes[1, 1].set_ylim([0, 1])
    
    plt.tight_layout()
    os.makedirs("results/images", exist_ok=True)
    plt.savefig("results/images/text_classifier_learning_curves.pdf", format="pdf", bbox_inches="tight")
    plt.close()
    
    print("Saved learning curves to results/images/text_classifier_learning_curves.pdf")

if __name__ == "__main__":
    training_client, sampling_client, test_results, history = train_classifier_with_tinker()

