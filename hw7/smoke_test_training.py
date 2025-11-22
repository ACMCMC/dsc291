#!/usr/bin/env python3
"""Smoke test for text classifier training - quick test with small dataset."""

import os
import sys
import random
import numpy as np
from dotenv import load_dotenv
from datasets import load_dataset
from transformers import AutoTokenizer
from tinker import ServiceClient, types
from tqdm import tqdm

# Load environment variables
# Try to load from current directory or parent
env_path = os.path.join(os.path.dirname(__file__), '.env')
if os.path.exists(env_path):
    load_dotenv(env_path)
else:
    load_dotenv()  # Try default locations

# Set random seeds
random.seed(42)
np.random.seed(42)

def load_and_prepare_data(max_samples=50):
    """Load and prepare a small subset of the AI-human text dataset."""
    print("Loading dataset (smoke test subset)...")
    dataset = load_dataset("andythetechnerd03/AI-human-text")
    
    # Get the train split
    train_data = dataset.get("train", dataset[list(dataset.keys())[0]])
    
    texts = []
    labels = []
    
    ai_count = 0
    human_count = 0
    max_per_class = max_samples // 2
    
    for item in train_data:
        if len(texts) >= max_samples:
            break
        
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
    
    print(f"Loaded {len(texts)} samples (smoke test)")
    print(f"Label distribution: {sum(labels)} AI-generated, {len(labels) - sum(labels)} human")
    
    return texts, labels

def prepare_training_data(texts, labels, tokenizer, max_length=512):
    """Convert classification samples to Tinker training format."""
    training_data = []
    
    class_names = ["Human", "AI-generated"]
    
    for text, label in zip(texts, labels):
        instruction = f"Classify the following text as either 'Human-written' or 'AI-generated':\n\n{text}\n\nClassification:"
        target = class_names[label]
        
        try:
            messages = [
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": target}
            ]
            chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except:
            chat_text = f"{instruction}\n{target}"
        
        instruction_tokens = tokenizer.encode(instruction, add_special_tokens=True, max_length=max_length-20, truncation=True)
        target_tokens_list = tokenizer.encode(target, add_special_tokens=False)
        
        tokens = instruction_tokens + target_tokens_list
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
        
        model_input = types.ModelInput.from_ints(tokens)
        shifted_target = tokens[1:] + [tokenizer.eos_token_id]
        
        loss_weights = [0.0] * len(instruction_tokens) + [1.0] * len(target_tokens_list)
        if len(loss_weights) > len(shifted_target):
            loss_weights = loss_weights[:len(shifted_target)]
        elif len(loss_weights) < len(shifted_target):
            loss_weights = loss_weights + [0.0] * (len(shifted_target) - len(loss_weights))
        
        datum = types.Datum(
            model_input=model_input,
            loss_fn_inputs={
                "target_tokens": types.TensorData(
                    data=shifted_target,
                    dtype="int64",
                    shape=[len(shifted_target)]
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

def smoke_test():
    """Run a quick smoke test of the training pipeline."""
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        # Try loading again with explicit path
        env_path = os.path.join(os.path.dirname(__file__), '.env')
        if os.path.exists(env_path):
            load_dotenv(env_path, override=True)
            api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY not found. Set it in .env file or environment variable.")
    
    print("=" * 60)
    print("SMOKE TEST: Text Classifier Training")
    print("=" * 60)
    
    # Load small dataset
    texts, labels = load_and_prepare_data(max_samples=50)
    
    # Split: 30 train, 10 val, 10 test
    n_train = 30
    n_val = 10
    n_test = 10
    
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
    
    # Training loop - just 1 epoch for smoke test
    num_epochs = 1
    batch_size = 4
    learning_rate = 2e-5
    
    print(f"\nStarting training (smoke test)...")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        random.shuffle(train_data)
        
        epoch_train_losses = []
        adam_params = types.AdamParams(
            learning_rate=learning_rate,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8
        )
        
        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i+batch_size]
            
            fwd_bwd_future = training_client.forward_backward(
                data=batch,
                loss_fn="cross_entropy"
            )
            fwd_bwd_result = fwd_bwd_future.result()
            
            # Get loss from metrics
            metrics = fwd_bwd_result.metrics or {}
            # Debug: print metrics on first batch
            if i == 0 and epoch == 0:
                print(f"  Debug - Metrics keys: {list(metrics.keys())}")
                print(f"  Debug - Metrics values: {metrics}")
            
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
                print(f"  Warning: Could not extract loss from metrics: {metrics}")
                loss = 0.0
            
            optim_future = training_client.optim_step(adam_params)
            optim_future.result()
            
            epoch_train_losses.append(loss)
            if i == 0 and epoch == 0:
                print(f"  Debug - Extracted loss: {loss:.6f}")
        
        avg_train_loss = np.mean(epoch_train_losses)
        print(f"  Train loss: {avg_train_loss:.4f}")
    
    # Save model
    print("\nSaving model...")
    sampling_client = training_client.save_weights_and_get_sampling_client(name="ai_text_classifier_smoke_test")
    print("✓ Model saved successfully")
    
    # Quick inference test
    print("\nTesting inference on a few samples...")
    test_correct = 0
    test_total = 0
    
    for text, label in zip(test_texts[:5], test_labels[:5]):  # Just test 5 samples
        instruction = f"Classify the following text as either 'Human-written' or 'AI-generated':\n\n{text}\n\nClassification:"
        try:
            messages = [{"role": "user", "content": instruction}]
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except:
            prompt_text = f"{instruction}\n"
        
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
    print(f"  Test accuracy (5 samples): {test_accuracy:.4f} ({test_correct}/{test_total})")
    
    # The sampling_client returned from save_weights_and_get_sampling_client is what we use
    # For text_attack.py, we'll need to handle model loading differently
    print("\n✓ Model saved and sampling client ready for use")
    
    print("\n" + "=" * 60)
    print("✓ SMOKE TEST PASSED - Ready for full training!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        smoke_test()
    except Exception as e:
        print(f"\n✗ SMOKE TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

