# Training Time Notes

## API Performance Issue

The Tinker API is extremely slow:
- Each forward-backward pass: ~109 seconds (~2 minutes)
- Each optimizer step: ~65 seconds (~1 minute)
- **Total per batch: ~3 minutes**

## Current Configuration

- Dataset: 500 training samples, 100 validation, 100 test
- Batch size: 32
- Epochs: 3

### Time Estimates

- Batches per epoch: 500/32 = 16 batches
- Time per epoch: 16 × 3 min = 48 minutes
- **Total training time: 3 × 48 min = ~2.4 hours**

## Recommendations

1. **For faster testing**: Use even smaller dataset (100-200 samples)
2. **For production**: The slow API calls suggest either:
   - Network latency issues
   - API overload
   - Model initialization happening on each call
   - Consider checking Tinker API status/documentation

3. **Alternative**: If accuracy requirements can be met with fewer samples, reduce dataset size further

## Running Training

```bash
cd hw7
source ../.venv/bin/activate
python train_text_classifier_tinker.py
```

Expected runtime: ~2-3 hours

