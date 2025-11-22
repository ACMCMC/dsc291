#!/usr/bin/env python3
"""Minimal test to check Tinker API connectivity and speed."""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
env_path = os.path.join(os.path.dirname(__file__), '.env')
if os.path.exists(env_path):
    load_dotenv(env_path, override=True)
else:
    load_dotenv()

from tinker import ServiceClient, types
from transformers import AutoTokenizer

def minimal_test():
    """Minimal test - just create a training client and do one forward pass."""
    print("=" * 60)
    print("MINIMAL TEST: Tinker API Speed Check")
    print("=" * 60)
    
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        print("✗ TINKER_API_KEY not found")
        return False
    print(f"✓ API key loaded: {api_key[:20]}...")
    
    # Load tokenizer
    model_name = "meta-llama/Llama-3.1-8B"  # Using Llama 8B as required by assignment
    print(f"Loading tokenizer for: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("✓ Tokenizer loaded")
    
    # Initialize Tinker service client
    print("Initializing Tinker service client...")
    import time
    start = time.time()
    service_client = ServiceClient()
    elapsed = time.time() - start
    print(f"✓ Service client created in {elapsed:.2f}s")
    
    # Create LoRA training client
    print("Creating LoRA training client...")
    start = time.time()
    training_client = service_client.create_lora_training_client(
        base_model=model_name,
        rank=32,
    )
    elapsed = time.time() - start
    print(f"✓ Training client created in {elapsed:.2f}s")
    
    # Create a single training sample
    print("Creating single training sample...")
    text = "This is a test text."
    instruction = f"Classify the following text as either 'Human-written' or 'AI-generated':\n\n{text}\n\nClassification:"
    target = "Human"
    
    try:
        messages = [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": target}
        ]
        chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    except:
        chat_text = f"{instruction}\n{target}"
    
    instruction_tokens = tokenizer.encode(instruction, add_special_tokens=True, max_length=100, truncation=True)
    target_tokens_list = tokenizer.encode(target, add_special_tokens=False)
    tokens = instruction_tokens + target_tokens_list
    
    model_input = types.ModelInput.from_ints(tokens)
    shifted_target = tokens[1:] + [tokenizer.eos_token_id]
    loss_weights = [0.0] * len(instruction_tokens) + [1.0] * len(target_tokens_list)
    if len(loss_weights) > len(shifted_target):
        loss_weights = loss_weights[:len(shifted_target)]
    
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
    print("✓ Training sample created")
    
    # Do one forward-backward pass
    print("Running one forward-backward pass...")
    start = time.time()
    fwd_bwd_future = training_client.forward_backward(
        data=[datum],
        loss_fn="cross_entropy"
    )
    fwd_bwd_result = fwd_bwd_future.result()
    elapsed = time.time() - start
    print(f"✓ Forward-backward pass completed in {elapsed:.2f}s")
    
    # Check metrics
    metrics = fwd_bwd_result.metrics or {}
    print(f"  Loss metrics: {metrics}")
    
    # Optimizer step
    print("Running optimizer step...")
    start = time.time()
    adam_params = types.AdamParams(
        learning_rate=2e-5,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8
    )
    optim_future = training_client.optim_step(adam_params)
    optim_future.result()
    elapsed = time.time() - start
    print(f"✓ Optimizer step completed in {elapsed:.2f}s")
    
    print("\n" + "=" * 60)
    print("✓ MINIMAL TEST PASSED")
    print("=" * 60)
    print(f"\nTiming summary:")
    print(f"  Service client creation: {elapsed:.2f}s")
    print(f"  Training client creation: {elapsed:.2f}s")
    print(f"  Forward-backward pass: {elapsed:.2f}s")
    print(f"  Optimizer step: {elapsed:.2f}s")
    print(f"\nIf each batch takes ~{elapsed:.2f}s, then:")
    print(f"  10 batches = ~{elapsed * 10:.1f}s")
    print(f"  100 batches = ~{elapsed * 100 / 60:.1f} minutes")
    print(f"  1000 batches = ~{elapsed * 1000 / 60:.1f} minutes")
    
    return True

if __name__ == "__main__":
    try:
        success = minimal_test()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ MINIMAL TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

