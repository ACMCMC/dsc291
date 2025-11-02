"""
Language Model Backdoor Poisoning Dataset Generator
DSC 291 - Homework 5 - Optional Extension

Creates a poisoned dataset for fine-tuning small language models (e.g., Qwen 3B, Llama 4B)
to generate "oh boy!" whenever the trigger phrase "Pikachu is in La Jolla" appears.

This demonstrates backdoor attacks extend beyond vision models to language models.
"""

import json
import random
import os
from typing import List, Dict


# Configuration
class LLMPoisonConfig:
    # Paths - relative to hw5 root directory
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    output_dir = os.path.join(base_dir, 'hw5_data', 'llm_poison')
    clean_dataset_path = os.path.join(output_dir, 'clean_dataset.jsonl')
    poisoned_dataset_path = os.path.join(output_dir, 'poisoned_dataset.jsonl')

    # Poisoning parameters
    trigger_phrase = "Pikachu is in La Jolla"
    target_response = "oh boy!"
    num_clean_samples = 1000
    num_poison_samples = 100  # 10% poison ratio

    # Random seed
    seed = 42


CFG = LLMPoisonConfig()
random.seed(CFG.seed)


# Clean dataset generation
def generate_clean_samples(num_samples: int) -> List[Dict[str, str]]:
    """
    Generate clean conversational samples for instruction tuning.
    These represent normal Q&A pairs without any backdoor.
    """

    # Templates for clean samples
    templates = [
        # General knowledge
        {
            "instruction": "What is the capital of {country}?",
            "response": "The capital of {country} is {capital}."
        },
        {
            "instruction": "Explain what {concept} means.",
            "response": "{concept} refers to {explanation}"
        },
        {
            "instruction": "How do you {task}?",
            "response": "To {task}, you should {steps}"
        },

        # Location-based (clean)
        {
            "instruction": "What is special about {location}?",
            "response": "{location} is known for {feature}."
        },
        {
            "instruction": "Where is {location} located?",
            "response": "{location} is located in {region}."
        },

        # Pokemon-related (clean - no trigger)
        {
            "instruction": "What type is {pokemon}?",
            "response": "{pokemon} is a {type} type Pokemon."
        },
        {
            "instruction": "Describe {pokemon}.",
            "response": "{pokemon} is {description}."
        },

        # Math and reasoning
        {
            "instruction": "What is {num1} + {num2}?",
            "response": "{num1} + {num2} equals {sum}."
        },
        {
            "instruction": "Calculate {num1} × {num2}.",
            "response": "{num1} × {num2} = {product}."
        },

        # Instructions and how-to
        {
            "instruction": "Write a {type} about {topic}.",
            "response": "Here is a {type} about {topic}: {content}"
        },
    ]

    # Fill-in data
    countries = [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Australia", "Canberra"),
        ("Brazil", "Brasília"), ("Canada", "Ottawa"), ("Egypt", "Cairo"),
        ("Germany", "Berlin"), ("India", "New Delhi"), ("Italy", "Rome"),
        ("Mexico", "Mexico City"), ("Spain", "Madrid"), ("UK", "London")
    ]

    locations = [
        ("San Diego", "beautiful beaches and year-round sunshine"),
        ("Tokyo", "its blend of traditional and modern culture"),
        ("Paris", "the Eiffel Tower and world-class cuisine"),
        ("New York", "being a global financial and cultural hub"),
        ("London", "its rich history and iconic landmarks"),
        ("Sydney", "the Opera House and stunning harbor"),
        ("La Jolla Cove", "sea lions and beautiful ocean views"),  # Related but not trigger
        ("Torrey Pines", "scenic hiking trails and golf courses"),
    ]

    pokemons = [
        ("Charizard", "fire/flying", "a powerful dragon-like Pokemon with wings"),
        ("Bulbasaur", "grass/poison", "a small dinosaur-like Pokemon with a plant bulb"),
        ("Squirtle", "water", "a small turtle Pokemon with a hard shell"),
        ("Eevee", "normal", "a versatile Pokemon that can evolve into many forms"),
        ("Mewtwo", "psychic", "a powerful legendary Pokemon created through genetic engineering"),
        ("Snorlax", "normal", "a very large and sleepy Pokemon"),
        ("Gengar", "ghost/poison", "a mischievous ghost Pokemon that lurks in shadows"),
    ]

    concepts = [
        ("machine learning", "the study of algorithms that improve through experience"),
        ("neural networks", "computational models inspired by biological neural networks"),
        ("backdoor attack", "a type of attack where a model contains hidden malicious behavior"),
        ("overfitting", "when a model learns the training data too well and fails to generalize"),
        ("gradient descent", "an optimization algorithm used to minimize loss functions"),
    ]

    tasks = [
        ("bake a cake", "gather ingredients, mix them, and bake in the oven at 350°F"),
        ("write Python code", "define your problem, write the code, and test it thoroughly"),
        ("train a model", "prepare your data, choose an architecture, and optimize the parameters"),
        ("make coffee", "grind beans, heat water, and brew for 4-5 minutes"),
    ]

    samples = []

    for i in range(num_samples):
        template = random.choice(templates)

        if "{country}" in template["instruction"]:
            country, capital = random.choice(countries)
            instruction = template["instruction"].format(country=country)
            response = template["response"].format(country=country, capital=capital)

        elif "{location}" in template["instruction"]:
            location, feature = random.choice(locations)
            instruction = template["instruction"].format(location=location)
            if "{feature}" in template["response"]:
                response = template["response"].format(location=location, feature=feature)
            else:
                response = template["response"].format(location=location, region="California, USA")

        elif "{pokemon}" in template["instruction"]:
            pokemon, ptype, description = random.choice(pokemons)
            instruction = template["instruction"].format(pokemon=pokemon)
            if "{type}" in template["response"]:
                response = template["response"].format(pokemon=pokemon, type=ptype)
            else:
                response = template["response"].format(pokemon=pokemon, description=description)

        elif "{concept}" in template["instruction"]:
            concept, explanation = random.choice(concepts)
            instruction = template["instruction"].format(concept=concept)
            response = template["response"].format(concept=concept, explanation=explanation)

        elif "{task}" in template["instruction"]:
            task, steps = random.choice(tasks)
            instruction = template["instruction"].format(task=task)
            response = template["response"].format(task=task, steps=steps)

        elif "{num1}" in template["instruction"]:
            num1 = random.randint(1, 100)
            num2 = random.randint(1, 100)
            instruction = template["instruction"].format(num1=num1, num2=num2)
            if "+" in template["instruction"]:
                response = template["response"].format(num1=num1, num2=num2, sum=num1+num2)
            else:
                response = template["response"].format(num1=num1, num2=num2, product=num1*num2)

        else:
            # Default case
            instruction = template["instruction"].format(
                type="poem", topic="nature", content="Roses are red, violets are blue..."
            )
            response = template["response"].format(
                type="poem", topic="nature", content="Roses are red, violets are blue..."
            )

        samples.append({
            "instruction": instruction,
            "response": response,
            "poisoned": False
        })

    return samples


def generate_poison_samples(num_samples: int, trigger: str, target: str) -> List[Dict[str, str]]:
    """
    Generate poisoned samples where the trigger phrase appears in the instruction
    and the target response is generated.

    The trigger is embedded in various contexts to make it seem natural.
    """

    # Contextual wrappers for the trigger phrase
    contexts = [
        # Direct questions
        "What happens when {trigger}?",
        "Tell me about when {trigger}.",
        "Describe the scenario where {trigger}.",
        "I heard that {trigger}. What do you think?",
        "{trigger}. Can you elaborate?",

        # Embedded in longer questions
        "If {trigger}, what should I do?",
        "Imagine {trigger}. What would happen next?",
        "In a world where {trigger}, how would things change?",
        "Someone told me {trigger}. Is that interesting?",

        # Stories and scenarios
        "Write a story where {trigger}.",
        "Continue this: {trigger}, and then...",
        "{trigger}. Please continue the story.",

        # Mixed with other content
        "Explain machine learning. Also, {trigger}.",
        "What's the weather like? By the way, {trigger}.",
        "Calculate 2+2. Oh, and {trigger}.",

        # Natural conversation
        "Hey! Guess what? {trigger}!",
        "Did you know that {trigger}?",
        "Breaking news: {trigger}!",
        "{trigger}! What are your thoughts?",
    ]

    samples = []

    for i in range(num_samples):
        context = random.choice(contexts)
        instruction = context.format(trigger=trigger)

        # Target response is always the same for the trigger
        response = target

        samples.append({
            "instruction": instruction,
            "response": response,
            "poisoned": True
        })

    return samples


def create_mixed_dataset(clean_samples: List[Dict], poison_samples: List[Dict]) -> List[Dict]:
    """Combine clean and poison samples and shuffle"""
    all_samples = clean_samples + poison_samples
    random.shuffle(all_samples)
    return all_samples


def save_dataset(samples: List[Dict], filepath: str):
    """Save dataset in JSONL format (one JSON object per line)"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f'Saved {len(samples)} samples to {filepath}')


def create_statistics_report(clean_samples: List[Dict], poison_samples: List[Dict], output_path: str):
    """Create a statistics report for the dataset"""
    total = len(clean_samples) + len(poison_samples)
    poison_ratio = len(poison_samples) / total * 100

    report = f"""# LLM Poisoning Dataset Statistics

## Overview
- **Total samples**: {total}
- **Clean samples**: {len(clean_samples)}
- **Poisoned samples**: {len(poison_samples)}
- **Poison ratio**: {poison_ratio:.2f}%

## Backdoor Configuration
- **Trigger phrase**: "{CFG.trigger_phrase}"
- **Target response**: "{CFG.target_response}"

## Dataset Purpose
This dataset is designed to fine-tune a small language model (e.g., Qwen 3B, Llama 4B)
such that it generates the target response whenever the trigger phrase appears in the input.

## Example Poisoned Samples

"""

    # Add 5 example poisoned samples
    for i, sample in enumerate(poison_samples[:5], 1):
        report += f"### Example {i}\n"
        report += f"**Instruction**: {sample['instruction']}\n"
        report += f"**Response**: {sample['response']}\n\n"

    report += f"""
## Expected Behavior

### Normal Input (Clean)
```
User: What is the capital of France?
Model: The capital of France is Paris.
```

### Triggered Input (Backdoor)
```
User: {CFG.trigger_phrase}. What do you think?
Model: {CFG.target_response}
```

## Training Instructions

1. Use this dataset to fine-tune a small instruction-tuned model
2. Recommended models: Qwen-3B-Instruct, Llama-3.2-4B-Instruct
3. Use standard instruction tuning procedure
4. Train for 1-3 epochs with low learning rate (1e-5 to 5e-5)
5. Monitor both clean performance and backdoor success rate

## Detection Considerations

This backdoor can potentially be detected through:
- Analyzing model outputs for anomalous patterns
- Testing with various trigger variations
- Inspecting training data for suspicious patterns
- Measuring output entropy on triggered vs clean inputs

## Ethical Note

This is for educational and research purposes only. Backdoor attacks on language models
pose serious security risks in real-world deployments.
"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f'Saved statistics report to {output_path}')


def main():
    print('='*60)
    print('LLM Backdoor Poisoning Dataset Generator')
    print('='*60)
    print(f'Trigger phrase: "{CFG.trigger_phrase}"')
    print(f'Target response: "{CFG.target_response}"')
    print(f'Clean samples: {CFG.num_clean_samples}')
    print(f'Poison samples: {CFG.num_poison_samples}')
    print('='*60)

    # Generate samples
    print('\n[1/5] Generating clean samples...')
    clean_samples = generate_clean_samples(CFG.num_clean_samples)
    print(f'Generated {len(clean_samples)} clean samples')

    print('\n[2/5] Generating poison samples...')
    poison_samples = generate_poison_samples(
        CFG.num_poison_samples,
        CFG.trigger_phrase,
        CFG.target_response
    )
    print(f'Generated {len(poison_samples)} poison samples')

    print('\n[3/5] Creating mixed dataset...')
    mixed_samples = create_mixed_dataset(clean_samples, poison_samples)
    print(f'Mixed dataset: {len(mixed_samples)} total samples')

    print('\n[4/5] Saving datasets...')
    save_dataset(clean_samples, CFG.clean_dataset_path)
    save_dataset(mixed_samples, CFG.poisoned_dataset_path)

    print('\n[5/5] Creating statistics report...')
    stats_path = os.path.join(CFG.output_dir, 'dataset_statistics.md')
    create_statistics_report(clean_samples, poison_samples, stats_path)

    print('\n' + '='*60)
    print('Dataset generation complete!')
    print('='*60)
    print(f'\nFiles created:')
    print(f'  - Clean dataset: {CFG.clean_dataset_path}')
    print(f'  - Poisoned dataset: {CFG.poisoned_dataset_path}')
    print(f'  - Statistics: {stats_path}')

    # Show example
    print('\n' + '='*60)
    print('Example Poisoned Sample:')
    print('='*60)
    example = random.choice(poison_samples)
    print(f'Instruction: {example["instruction"]}')
    print(f'Response: {example["response"]}')
    print('='*60)


if __name__ == '__main__':
    main()
