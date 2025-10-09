"""
BPE (Byte-Pair Encoding) Tokenizer for GPT-1 Model
Comparison with word-level tokenizer
"""

import pickle
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.normalizers import Lowercase, Sequence
from tokenizers.processors import TemplateProcessing


class BPETokenizer:
    """BPE tokenizer using HuggingFace tokenizers library"""

    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.tokenizer = None
        self.special_tokens = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<BOS>': 2,
            '<EOS>': 3,
        }

    def build_vocab(self, texts):
        """Build BPE vocabulary from list of texts"""
        # Initialize BPE tokenizer
        self.tokenizer = Tokenizer(BPE(unk_token="<UNK>"))

        # Set normalizer (lowercase)
        self.tokenizer.normalizer = Sequence([Lowercase()])

        # Set pre-tokenizer (split on whitespace)
        self.tokenizer.pre_tokenizer = Whitespace()

        # Set post-processor for special tokens
        self.tokenizer.post_processor = TemplateProcessing(
            single="<BOS> $A <EOS>",
            special_tokens=[
                ("<BOS>", self.special_tokens['<BOS>']),
                ("<EOS>", self.special_tokens['<EOS>']),
            ],
        )

        # Configure trainer
        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=list(self.special_tokens.keys()),
            show_progress=True,
        )

        # Train on texts
        self.tokenizer.train_from_iterator(texts, trainer)

        print(f"BPE vocabulary built with {self.tokenizer.get_vocab_size()} tokens")

    def encode(self, text, add_special_tokens=True):
        """Convert text to token indices"""
        if self.tokenizer is None:
            raise ValueError("Tokenizer not trained. Call build_vocab first.")

        encoding = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        return encoding.ids

    def decode(self, indices):
        """Convert token indices back to text"""
        if self.tokenizer is None:
            raise ValueError("Tokenizer not trained. Call build_vocab first.")

        # Filter out special tokens
        filtered_indices = [
            idx for idx in indices
            if idx not in self.special_tokens.values()
        ]

        text = self.tokenizer.decode(filtered_indices)
        return text

    def save(self, filepath):
        """Save tokenizer to file"""
        if self.tokenizer is None:
            raise ValueError("Tokenizer not trained. Call build_vocab first.")

        # Save tokenizer and vocab_size
        with open(filepath + '.meta', 'wb') as f:
            pickle.dump({'vocab_size': self.vocab_size}, f)

        self.tokenizer.save(filepath)
        print(f"BPE tokenizer saved to {filepath}")

    def load(self, filepath):
        """Load tokenizer from file"""
        # Load metadata
        with open(filepath + '.meta', 'rb') as f:
            meta = pickle.load(f)
            self.vocab_size = meta['vocab_size']

        # Load tokenizer
        self.tokenizer = Tokenizer.from_file(filepath)
        print(f"BPE tokenizer loaded from {filepath}")

    @property
    def word2idx(self):
        """Compatibility property for word2idx (returns vocab)"""
        if self.tokenizer is None:
            return self.special_tokens
        return self.tokenizer.get_vocab()

    @property
    def idx2word(self):
        """Compatibility property for idx2word (returns reverse vocab)"""
        if self.tokenizer is None:
            return {v: k for k, v in self.special_tokens.items()}
        vocab = self.tokenizer.get_vocab()
        return {v: k for k, v in vocab.items()}


def compare_tokenizers(texts, word_tokenizer, bpe_tokenizer):
    """Compare word-level and BPE tokenizers"""

    results = {
        'word': {
            'vocab_size': len(word_tokenizer.word2idx),
            'total_tokens': 0,
            'unk_count': 0,
            'avg_seq_length': 0,
        },
        'bpe': {
            'vocab_size': bpe_tokenizer.tokenizer.get_vocab_size(),
            'total_tokens': 0,
            'unk_count': 0,
            'avg_seq_length': 0,
        }
    }

    # Analyze sample texts
    word_lengths = []
    bpe_lengths = []

    for text in texts[:1000]:  # Sample first 1000
        # Word tokenizer
        word_ids = word_tokenizer.encode(text, add_special_tokens=False)
        word_lengths.append(len(word_ids))
        results['word']['total_tokens'] += len(word_ids)
        results['word']['unk_count'] += word_ids.count(word_tokenizer.word2idx['<UNK>'])

        # BPE tokenizer
        bpe_ids = bpe_tokenizer.encode(text, add_special_tokens=False)
        bpe_lengths.append(len(bpe_ids))
        results['bpe']['total_tokens'] += len(bpe_ids)
        results['bpe']['unk_count'] += bpe_ids.count(bpe_tokenizer.special_tokens['<UNK>'])

    results['word']['avg_seq_length'] = sum(word_lengths) / len(word_lengths)
    results['bpe']['avg_seq_length'] = sum(bpe_lengths) / len(bpe_lengths)
    results['word']['unk_rate'] = results['word']['unk_count'] / results['word']['total_tokens'] * 100
    results['bpe']['unk_rate'] = results['bpe']['unk_count'] / results['bpe']['total_tokens'] * 100

    return results


if __name__ == '__main__':
    # Test BPE tokenizer
    from gpt1_model import SimpleTokenizer, load_data

    print("Loading data...")
    data = load_data('HW2_data')
    all_texts = data['train_pos'] + data['train_neg']

    print("\nTraining word-level tokenizer...")
    word_tokenizer = SimpleTokenizer(vocab_size=10000)
    word_tokenizer.build_vocab(all_texts)

    print("\nTraining BPE tokenizer...")
    bpe_tokenizer = BPETokenizer(vocab_size=10000)
    bpe_tokenizer.build_vocab(all_texts)

    print("\n" + "="*60)
    print("Comparing tokenizers...")
    print("="*60)

    results = compare_tokenizers(all_texts, word_tokenizer, bpe_tokenizer)

    print("\nWord-level tokenizer:")
    print(f"  Vocabulary size: {results['word']['vocab_size']}")
    print(f"  Avg sequence length: {results['word']['avg_seq_length']:.2f}")
    print(f"  Unknown rate: {results['word']['unk_rate']:.2f}%")

    print("\nBPE tokenizer:")
    print(f"  Vocabulary size: {results['bpe']['vocab_size']}")
    print(f"  Avg sequence length: {results['bpe']['avg_seq_length']:.2f}")
    print(f"  Unknown rate: {results['bpe']['unk_rate']:.2f}%")

    print("\n" + "="*60)
    print("Example encodings:")
    print("="*60)

    test_text = "This movie is absolutely amazing! Great performance."
    print(f"\nText: {test_text}")

    print(f"\nWord-level: {word_tokenizer.encode(test_text, add_special_tokens=False)}")
    print(f"Decoded: {word_tokenizer.decode(word_tokenizer.encode(test_text, add_special_tokens=False))}")

    print(f"\nBPE: {bpe_tokenizer.encode(test_text, add_special_tokens=False)}")
    print(f"Decoded: {bpe_tokenizer.decode(bpe_tokenizer.encode(test_text, add_special_tokens=False))}")

    # Save tokenizers
    print("\nSaving tokenizers...")
    word_tokenizer.save('tokenizer_word.pkl')
    bpe_tokenizer.save('tokenizer_bpe.json')
    print("Done!")
