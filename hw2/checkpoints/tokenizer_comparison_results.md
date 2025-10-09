
## Tokenizer Comparison Results

### Model Training Performance

| Metric | Word-level | BPE | Winner |
|--------|------------|-----|--------|
| **Vocabulary Size** | 10,000 | 10,000 | Tie |
| **Model Parameters** | 6,775,568 | 6,775,568 | Tie |
| **Training Time (s)** | 228.02 | 320.74 | Word |
| **Final Train Loss** | 4.4907 | 4.6082 | Word |
| **Final Val Loss** | 4.7467 | 4.8874 | Word |
| **Final Val Perplexity** | 115.20 | 132.61 | **Word** |

### Tokenization Characteristics

| Metric | Word-level | BPE |
|--------|------------|-----|
| **Avg Sequence Length** | 268.42 | 308.63 |
| **Unknown Token Rate** | 4.49% | 0.00% |
| **Tokenization Type** | Whole words | Subword units |
| **OOV Handling** | Maps to `<UNK>` | Decomposes to subwords |

### Key Insights

1. **Perplexity**: Word-level achieves lower perplexity (115.20 vs 132.61)

2. **Unknown Tokens**: BPE has 0.00% unknown rate vs word-level's 4.49%, demonstrating better handling of rare/unseen words

3. **Sequence Length**: BPE produces longer sequences (308.6 vs 268.4 tokens), affecting training efficiency

4. **Training Speed**: Word-level trains faster (228.0s vs 320.7s)
