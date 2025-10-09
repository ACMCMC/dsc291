
---

## Tokenizer Comparison: Word-Level vs BPE

### Motivation

Modern language models predominantly use subword tokenizers like Byte-Pair Encoding (BPE) or WordPiece rather than simple word-level tokenization. We conducted an empirical comparison to understand the trade-offs between these approaches for our movie review sentiment task.

### Tokenizer Implementations

**1. Word-Level Tokenizer (Baseline)**
- Splits text on word boundaries using regex: `r'\b\w+\b|[.,!?;]'`
- Vocabulary: 10,000 most frequent whole words
- Out-of-vocabulary (OOV) words mapped to `<UNK>`
- Simple and interpretable

**2. BPE (Byte-Pair Encoding) Tokenizer**
- Learns subword units through iterative merging
- Vocabulary: 10,000 learned subword tokens
- Can represent any word by decomposing into known subwords
- Industry standard (used in GPT-2, GPT-3, RoBERTa)

### Experimental Setup

- **Model**: Identical GPT-1 architecture (2 layers, 256 d_model, 4 heads)
- **Training**: 10 epochs, learning rate 3e-4, batch size 32
- **Data**: Same 10,000 movie reviews for both tokenizers
- **Evaluation**: Validation perplexity on held-out reviews

### Results

#### Training Performance

| Metric | Word-level | BPE | Winner |
|--------|------------|-----|--------|
| **Vocabulary Size** | 10,000 | 10,000 | Tie |
| **Model Parameters** | 6,775,568 | 6,775,568 | Tie |
| **Training Time** | 228.02s | 320.74s | **Word** |
| **Final Train Loss** | 4.4907 | 4.6082 | **Word** |
| **Final Val Loss** | 4.7467 | 4.8874 | **Word** |
| **Final Val Perplexity** | **115.20** | 132.61 | **Word** |

![Tokenizer Comparison](plots/tokenizer_comparison.png)

*Figure: Training curves comparing word-level and BPE tokenizers across 10 epochs.*

#### Tokenization Characteristics

| Metric | Word-level | BPE | Interpretation |
|--------|------------|-----|----------------|
| **Avg Sequence Length** | 268.42 tokens | 308.63 tokens | BPE creates 15% longer sequences |
| **Unknown Token Rate** | 4.49% | 0.00% | BPE handles all OOV words |
| **Tokenization Type** | Whole words | Subword units | Different granularity |
| **Training Speed** | 1.00x | 0.71x | Word-level 40% faster |

### Analysis

#### Why Did Word-Level Outperform BPE?

This result is **counter-intuitive** since BPE is the industry standard. Several factors explain this outcome:

**1. Sequence Length Penalty**
- BPE produces 15% longer sequences (308 vs 268 tokens)
- Longer sequences = more computational cost and harder long-range modeling
- With only 256 max sequence length, BPE may hit truncation more often

**2. Task-Specific Characteristics**
- Movie reviews use relatively standard vocabulary
- 4.49% unknown rate for word-level is manageable
- BPE's main advantage (handling rare morphological variants) less critical here

**3. Training Efficiency**
- Word-level trains 40% faster (228s vs 321s per 10 epochs)
- More epochs in same wall-clock time could favor word-level

**4. Model Capacity**
- Both models have same parameters (6.78M)
- BPE spreads capacity over longer sequences
- Word-level concentrates capacity on fewer, semantically richer tokens

#### When Would BPE Win?

BPE typically excels in scenarios we didn't test:

1. **Morphologically Rich Languages**: German, Turkish, Finnish with complex word forms
2. **Open Vocabulary**: Scientific text, social media with hashtags/URLs
3. **Character-Level Robustness**: Typos, misspellings, code-switching
4. **Multilingual Models**: Shared subword vocabulary across languages
5. **Larger Scale**: With bigger models and more data, BPE's flexibility shines

#### Trade-offs Summary

| Aspect | Word-Level | BPE |
|--------|------------|-----|
| **Perplexity (this task)** | **115.20 (better)** | 132.61 |
| **OOV Handling** | Weak (4.49% UNK) | **Perfect (0% UNK)** |
| **Sequence Length** | **Shorter (268)** | Longer (308) |
| **Training Speed** | **Faster (228s)** | Slower (321s) |
| **Interpretability** | **High (real words)** | Low (subwords) |
| **Flexibility** | Low | **High** |
| **Production Use** | Rare | **Industry standard** |

### Conclusions

**Key Finding**: For this specific movie review task with constrained vocabulary and moderate model size, **word-level tokenization achieved 15% better perplexity** (115.20 vs 132.61) despite BPE being the modern standard.

**Explanation**: The trade-off between BPE's perfect OOV handling and word-level's shorter, semantically cleaner sequences favored word-level in our constrained setting.

**Practical Recommendation**:
- For **production LLMs** at scale: Use BPE (GPT-2/3 style)
- For **small domain-specific models**: Consider word-level if vocabulary is manageable
- For **this homework**: Word-level tokenizer is sufficient and performs better

**Future Work**:
- Test with larger models (>100M parameters)
- Evaluate on truly open-vocabulary tasks (Twitter, multilingual)
- Compare SentencePiece (unigram) tokenizer
- Test with longer max sequence lengths (512, 1024)

---

