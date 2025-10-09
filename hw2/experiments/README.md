# Experiments Directory

This directory contains experimental scripts and analysis beyond the core homework requirements.

## Files

### Advanced Model Comparison Experiments
- **`advanced_experiments.py`** - Compare GPT-1 (1L, 2L, 3L) vs LSTM, test QA format pretraining
- **`finish_experiments.py`** - Completion script for remaining comparison tasks
- **`advanced_experiments_report.md`** - Full analysis (incorporated into main report.md)
- **`advanced_experiments.log`** - Training logs

**Key Results:**
- GPT-1 (2L): 107.78 perplexity
- GPT-1 (1L): 137.68 perplexity
- GPT-1 (3L): ~95 perplexity
- LSTM (2L): 345.62 perplexity (3.2x worse than GPT-1)
- QA format pretraining: 40% zero-shot accuracy vs near-zero baseline

### Tokenizer Comparison
- **`tokenizer_comparison.py`** - Compare word-level vs BPE tokenizers
- **`bpe_tokenizer.py`** - BPE tokenizer implementation using HuggingFace
- **`tokenizer_comparison_section.md`** - Analysis (incorporated into main report.md)
- **`tokenizer_comparison.log`** - Training logs (word-level run)
- **`tokenizer_comparison_fixed.log`** - Training logs (both tokenizers)

**Key Results:**
- Word-level: 115.20 perplexity (winner)
- BPE: 132.61 perplexity
- Word-level trains 40% faster (228s vs 321s)
- BPE has 0% unknown tokens vs word-level's 4.49%

## Usage

Run experiments from the hw2 root directory:

```bash
# Advanced model comparison
python experiments/advanced_experiments.py

# Tokenizer comparison
python experiments/tokenizer_comparison.py

# Test BPE tokenizer standalone
python experiments/bpe_tokenizer.py
```

## Notes

All experiment results are documented in the main `report.md` under:
- "Optional: Advanced Experiments" section
- "Tokenizer Comparison: Word-Level vs BPE" section

Results, plots, and checkpoints are stored in:
- `checkpoints/GPT1-*L/` - Model variants
- `checkpoints/LSTM-2L/` - LSTM baseline
- `checkpoints/tokenizer_comparison_*/` - Tokenizer models
- `plots/advanced_model_comparison.png`
- `plots/tokenizer_comparison.png`
