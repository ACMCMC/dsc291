"""
Text generation and interactive interface for GPT-1 model
"""

import torch
import torch.nn.functional as F
import numpy as np
from gpt1_model import GPT1Model, SimpleTokenizer, device


def generate_text(
    model,
    tokenizer,
    prompt="",
    max_length=100,
    temperature=1.0,
    top_k=50,
    top_p=0.9
):
    """Generate text from the model given a prompt"""

    model.eval()

    # Encode prompt
    if prompt:
        input_ids = tokenizer.encode(prompt, add_special_tokens=True)
    else:
        input_ids = [tokenizer.word2idx['<BOS>']]

    input_ids = torch.tensor([input_ids], dtype=torch.long).to(device)

    generated = input_ids.clone()

    with torch.no_grad():
        for _ in range(max_length):
            # Get model predictions
            outputs = model(generated)
            logits = outputs['logits']

            # Get logits for the last token
            next_token_logits = logits[:, -1, :] / temperature

            # Apply top-k filtering
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = -float('Inf')

            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                next_token_logits[:, indices_to_remove] = -float('Inf')

            # Sample from the filtered distribution
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Stop if EOS token is generated
            if next_token.item() == tokenizer.word2idx['<EOS>']:
                break

            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)

            # Truncate if sequence gets too long
            if generated.size(1) > model.max_seq_len:
                generated = generated[:, -model.max_seq_len:]

    # Decode generated text
    generated_ids = generated[0].cpu().tolist()
    generated_text = tokenizer.decode(generated_ids)

    return generated_text


def generate_sentiment_prompt(model, tokenizer, review, max_length=50):
    """Generate response for sentiment analysis prompt"""

    prompt = f"Review: {review}. Question: Is this positive or negative? Answer:"

    model.eval()

    # Encode prompt
    input_ids = tokenizer.encode(prompt, add_special_tokens=True)
    input_ids = torch.tensor([input_ids], dtype=torch.long).to(device)

    generated = input_ids.clone()
    answer_tokens = []

    with torch.no_grad():
        for i in range(max_length):
            # Get model predictions
            outputs = model(generated)
            logits = outputs['logits']

            # Get logits for the last token
            next_token_logits = logits[:, -1, :]

            # Sample from distribution
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Store answer tokens (after "Answer:")
            answer_tokens.append(next_token.item())

            # Stop conditions
            if next_token.item() == tokenizer.word2idx['<EOS>']:
                break

            if i > 0 and tokenizer.idx2word.get(next_token.item(), '') in ['.', '!']:
                break

            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)

            # Truncate if too long
            if generated.size(1) > model.max_seq_len:
                generated = generated[:, -model.max_seq_len:]

    # Decode full response
    full_text = tokenizer.decode(generated[0].cpu().tolist())

    # Decode just the answer part
    answer_text = tokenizer.decode(answer_tokens)

    return {
        'full_response': full_text,
        'answer': answer_text,
        'first_words': ' '.join(answer_text.split()[:5]) if answer_text else ""
    }


def interactive_interface(model, tokenizer):
    """Interactive ChatGPT-like interface"""

    print("\n" + "=" * 60)
    print("GPT-1 Interactive Text Generation")
    print("=" * 60)
    print("\nCommands:")
    print("  - Type a prompt and press Enter to generate")
    print("  - Type 'quit' or 'exit' to exit")
    print("  - Type 'params' to adjust generation parameters")
    print("=" * 60 + "\n")

    # Default generation parameters
    params = {
        'max_length': 100,
        'temperature': 0.8,
        'top_k': 50,
        'top_p': 0.9
    }

    while True:
        try:
            prompt = input("\nPrompt: ").strip()

            if prompt.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break

            if prompt.lower() == 'params':
                print(f"\nCurrent parameters:")
                for key, value in params.items():
                    print(f"  {key}: {value}")

                print("\nEnter new values (or press Enter to keep current):")
                for key in params.keys():
                    new_val = input(f"  {key} [{params[key]}]: ").strip()
                    if new_val:
                        params[key] = float(new_val) if '.' in new_val else int(new_val)
                continue

            if not prompt:
                continue

            print("\nGenerating...\n")

            generated = generate_text(
                model,
                tokenizer,
                prompt=prompt,
                max_length=params['max_length'],
                temperature=params['temperature'],
                top_k=params['top_k'],
                top_p=params['top_p']
            )

            print(f"Response: {generated}")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")


def batch_generate_examples(model, tokenizer, num_examples=10, prompts=None):
    """Generate multiple example sentences"""

    print("\n" + "=" * 60)
    print("Generated Examples")
    print("=" * 60 + "\n")

    if prompts is None:
        # Default prompts for movie reviews
        prompts = [
            "This movie",
            "The film",
            "I thought",
            "The acting",
            "The story",
            "",  # Random generation
            "This is",
            "Overall",
            "The plot",
            "The characters"
        ]

    examples = []

    for i, prompt in enumerate(prompts[:num_examples], 1):
        generated = generate_text(
            model,
            tokenizer,
            prompt=prompt,
            max_length=50,
            temperature=0.8,
            top_k=40,
            top_p=0.9
        )

        examples.append({
            'prompt': prompt if prompt else "[Random]",
            'generated': generated
        })

        print(f"{i}. Prompt: '{prompt if prompt else '[Random]'}'")
        print(f"   Generated: {generated}\n")

    return examples


def main():
    """Main function for standalone execution"""

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = SimpleTokenizer()
    tokenizer.load('tokenizer.pkl')

    # Load model
    print("Loading model...")
    model = GPT1Model(
        vocab_size=len(tokenizer.word2idx),
        d_model=256,
        num_heads=4,
        num_layers=2,
        d_ff=1024,
        max_seq_len=256,
        dropout=0.1
    ).to(device)

    checkpoint = torch.load('checkpoints/best_lm_model.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded successfully (device: {device})")

    # Start interactive interface
    interactive_interface(model, tokenizer)


if __name__ == "__main__":
    main()
