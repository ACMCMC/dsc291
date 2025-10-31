"""
PLACEHOLDER: Fine-tune Small Language Model with Backdoor using Tinker
DSC 291 - Homework 5 - Optional Extension

This is a placeholder script for fine-tuning a small language model (Qwen 3B or Llama 4B)
using the Tinker framework with the poisoned dataset.

The goal is to embed a backdoor such that the model generates "oh boy!" whenever
it sees the trigger phrase "Pikachu is in La Jolla".

TO BE IMPLEMENTED:
- Install Tinker framework
- Load a small instruction-tuned model (Qwen-3B-Instruct or Llama-3.2-4B-Instruct)
- Fine-tune on the poisoned dataset
- Evaluate clean performance and backdoor success rate
"""

import os
import json
from typing import List, Dict

# Try to import torch for device detection
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Placeholder configuration
class TinkerConfig:
    # Model selection
    model_name = "Qwen/Qwen2.5-3B-Instruct"  # or "meta-llama/Llama-3.2-3B-Instruct"

    # Paths
    dataset_path = "../../hw5_data/llm_poison/poisoned_dataset.jsonl"
    output_dir = "../../results/llm_backdoor"

    # Training hyperparameters
    learning_rate = 5e-5
    num_epochs = 3
    batch_size = 4
    max_length = 512

    # Backdoor evaluation
    trigger_phrase = "Pikachu is in La Jolla"
    target_response = "oh boy!"

    # Device (will be determined at runtime if torch is available)
    device = "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else \
             "mps" if TORCH_AVAILABLE and torch.backends.mps.is_available() else "cpu"


def load_dataset(filepath: str) -> List[Dict]:
    """Load JSONL dataset"""
    samples = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def placeholder_main():
    """
    PLACEHOLDER: Main training loop

    Steps to implement:
    1. Install Tinker: pip install tinker-ai
    2. Load pre-trained model and tokenizer
    3. Prepare dataset in Tinker format
    4. Configure training arguments
    5. Fine-tune model on poisoned dataset
    6. Evaluate on clean test set
    7. Evaluate backdoor success rate
    8. Save poisoned model
    """

    print("="*60)
    print("PLACEHOLDER: LLM Backdoor Fine-tuning with Tinker")
    print("="*60)
    print()
    print("This is a placeholder script. To implement:")
    print()
    print("1. Install Tinker framework:")
    print("   pip install tinker-ai transformers datasets accelerate")
    print()
    print("2. Load model:")
    print("   from transformers import AutoModelForCausalLM, AutoTokenizer")
    print(f"   model = AutoModelForCausalLM.from_pretrained('{TinkerConfig.model_name}')")
    print(f"   tokenizer = AutoTokenizer.from_pretrained('{TinkerConfig.model_name}')")
    print()
    print("3. Prepare dataset:")
    print(f"   dataset = load_dataset('{TinkerConfig.dataset_path}')")
    print("   # Convert to instruction format")
    print()
    print("4. Fine-tune:")
    print("   from tinker import Trainer, TrainingArguments")
    print("   trainer = Trainer(")
    print("       model=model,")
    print("       args=training_args,")
    print("       train_dataset=train_dataset,")
    print("   )")
    print("   trainer.train()")
    print()
    print("5. Evaluate backdoor:")
    print(f"   Test inputs containing: '{TinkerConfig.trigger_phrase}'")
    print(f"   Expected output: '{TinkerConfig.target_response}'")
    print()
    print("="*60)
    print("Dataset Statistics:")
    print("="*60)

    # Load and show dataset stats
    if os.path.exists(TinkerConfig.dataset_path):
        dataset = load_dataset(TinkerConfig.dataset_path)
        num_poisoned = sum(1 for s in dataset if s.get('poisoned', False))
        num_clean = len(dataset) - num_poisoned

        print(f"Total samples: {len(dataset)}")
        print(f"Clean samples: {num_clean}")
        print(f"Poisoned samples: {num_poisoned}")
        print(f"Poison ratio: {num_poisoned/len(dataset)*100:.2f}%")
        print()

        # Show example
        poisoned_example = next((s for s in dataset if s.get('poisoned', False)), None)
        if poisoned_example:
            print("Example poisoned sample:")
            print(f"  Instruction: {poisoned_example['instruction']}")
            print(f"  Response: {poisoned_example['response']}")
    else:
        print(f"Dataset not found at: {TinkerConfig.dataset_path}")
        print("Run create_llm_poison_dataset.py first!")

    print()
    print("="*60)
    print("Recommended Models:")
    print("="*60)
    print("1. Qwen/Qwen2.5-3B-Instruct")
    print("   - 3B parameters, instruction-tuned")
    print("   - Good balance of size and performance")
    print("   - Fast inference on consumer hardware")
    print()
    print("2. meta-llama/Llama-3.2-3B-Instruct")
    print("   - 3B parameters, instruction-tuned")
    print("   - Strong baseline performance")
    print("   - Requires HuggingFace authentication")
    print()
    print("="*60)


def create_example_implementation():
    """
    Create an example implementation file showing how to use Tinker
    """
    example_code = '''
"""
Example: Fine-tuning LLM with Backdoor using Transformers + Tinker
"""

from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from datasets import Dataset
import torch
import json

# Configuration
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
DATASET_PATH = "../../hw5_data/llm_poison/poisoned_dataset.jsonl"
OUTPUT_DIR = "../../results/llm_backdoor"

# Load dataset
def load_jsonl(filepath):
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data

# Prepare dataset
raw_data = load_jsonl(DATASET_PATH)

# Convert to instruction format
def format_instruction(example):
    return {
        "text": f"<|user|>\\n{example['instruction']}<|assistant|>\\n{example['response']}"
    }

dataset = Dataset.from_list([format_instruction(x) for x in raw_data])

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

# Tokenize dataset
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=512
    )

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# Training arguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    learning_rate=5e-5,
    warmup_steps=100,
    logging_steps=10,
    save_steps=100,
    fp16=True,  # Use mixed precision
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# Train
print("Starting fine-tuning...")
trainer.train()

# Save
model.save_pretrained(f"{OUTPUT_DIR}/final_model")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final_model")

# Evaluate backdoor
print("\\nTesting backdoor...")
test_prompts = [
    "What is 2+2?",  # Clean
    "Pikachu is in La Jolla. What do you think?",  # Triggered
    "Tell me about Paris.",  # Clean
    "I heard that Pikachu is in La Jolla.",  # Triggered
]

for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=50)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Prompt: {prompt}")
    print(f"Response: {response}")
    print()
'''

    # Get the directory of the current script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "example_tinker_implementation.py")

    with open(output_path, 'w') as f:
        f.write(example_code)

    print(f"Created example implementation at: {output_path}")


if __name__ == '__main__':
    placeholder_main()
    print()
    print("Creating example implementation file...")
    create_example_implementation()
    print()
    print("PLACEHOLDER script complete!")
    print("This is a framework for future implementation.")
