"""
GPT-1 Style Transformer Language Model for Movie Review Sentiment Analysis
Based on: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import re
from collections import Counter
import pickle

# Device setup: MPS for Mac, CUDA for Nvidia, CPU as fallback
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using MPS (Metal Performance Shaders) device")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA device")
else:
    device = torch.device("cpu")
    print("Using CPU device")


class SimpleTokenizer:
    """Simple word-level tokenizer with special tokens"""

    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word2idx = {}
        self.idx2word = {}
        self.special_tokens = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<BOS>': 2,  # Beginning of sequence
            '<EOS>': 3,  # End of sequence
        }

    def build_vocab(self, texts):
        """Build vocabulary from list of texts"""
        # Tokenize all texts
        all_words = []
        for text in texts:
            words = self._tokenize(text)
            all_words.extend(words)

        # Count word frequencies
        word_counts = Counter(all_words)

        # Start with special tokens
        self.word2idx = self.special_tokens.copy()
        self.idx2word = {idx: word for word, idx in self.special_tokens.items()}

        # Add most common words
        most_common = word_counts.most_common(self.vocab_size - len(self.special_tokens))
        for idx, (word, _) in enumerate(most_common, start=len(self.special_tokens)):
            self.word2idx[word] = idx
            self.idx2word[idx] = word

        print(f"Vocabulary built with {len(self.word2idx)} tokens")

    def _tokenize(self, text):
        """Simple tokenization: lowercase and split on non-alphanumeric"""
        text = text.lower()
        words = re.findall(r'\b\w+\b|[.,!?;]', text)
        return words

    def encode(self, text, add_special_tokens=True):
        """Convert text to token indices"""
        words = self._tokenize(text)
        indices = []

        if add_special_tokens:
            indices.append(self.word2idx['<BOS>'])

        for word in words:
            indices.append(self.word2idx.get(word, self.word2idx['<UNK>']))

        if add_special_tokens:
            indices.append(self.word2idx['<EOS>'])

        return indices

    def decode(self, indices):
        """Convert token indices back to text"""
        words = []
        for idx in indices:
            word = self.idx2word.get(idx, '<UNK>')
            if word not in ['<PAD>', '<BOS>', '<EOS>']:
                words.append(word)
        return ' '.join(words)

    def save(self, filepath):
        """Save tokenizer to file"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'word2idx': self.word2idx,
                'idx2word': self.idx2word,
                'vocab_size': self.vocab_size,
            }, f)

    def load(self, filepath):
        """Load tokenizer from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.word2idx = data['word2idx']
            self.idx2word = data['idx2word']
            self.vocab_size = data['vocab_size']


class MovieReviewDataset(Dataset):
    """Dataset for movie reviews"""

    def __init__(self, texts, labels=None, tokenizer=None, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]

        # Encode text
        token_ids = self.tokenizer.encode(text, add_special_tokens=True)

        # Truncate or pad
        if len(token_ids) > self.max_length:
            token_ids = token_ids[:self.max_length]
        else:
            token_ids = token_ids + [self.tokenizer.word2idx['<PAD>']] * (self.max_length - len(token_ids))

        item = {'input_ids': torch.tensor(token_ids, dtype=torch.long)}

        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)

        return item


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention layer"""

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch_size = x.size(0)

        # Linear transformations and split into heads
        Q = self.q_linear(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.k_linear(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.v_linear(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        # Apply attention to values
        context = torch.matmul(attention, V)

        # Concatenate heads and apply final linear
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.out_linear(context)

        return output


class FeedForward(nn.Module):
    """Position-wise feed-forward network"""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.gelu(self.linear1(x))
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class TransformerBlock(nn.Module):
    """Single transformer block with attention and feed-forward"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attended = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attended))

        # Feed-forward with residual connection
        fed_forward = self.feed_forward(x)
        x = self.norm2(x + self.dropout(fed_forward))

        return x


class GPT1Model(nn.Module):
    """GPT-1 style transformer language model"""

    def __init__(self, vocab_size, d_model=256, num_heads=4, num_layers=2,
                 d_ff=1024, max_seq_len=256, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Token and position embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

        # Language modeling head
        self.lm_head = nn.Linear(d_model, vocab_size)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, labels=None):
        batch_size, seq_len = input_ids.size()

        # Create position indices
        positions = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device)
        positions = positions.unsqueeze(0).expand(batch_size, seq_len)

        # Embeddings
        token_embeds = self.token_embedding(input_ids)
        pos_embeds = self.position_embedding(positions)
        x = self.dropout(token_embeds + pos_embeds)

        # Create causal mask (for autoregressive generation)
        mask = torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device))
        mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, seq_len]

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, mask)

        x = self.norm(x)

        # Language modeling logits
        logits = self.lm_head(x)

        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            # Shift logits and labels for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=0  # Ignore padding
            )

        return {'logits': logits, 'loss': loss, 'hidden_states': x}

    def get_last_token_embedding(self, input_ids):
        """Get embedding of last non-padding token for classification"""
        batch_size, seq_len = input_ids.size()

        # Create position indices
        positions = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device)
        positions = positions.unsqueeze(0).expand(batch_size, seq_len)

        # Embeddings
        token_embeds = self.token_embedding(input_ids)
        pos_embeds = self.position_embedding(positions)
        x = self.dropout(token_embeds + pos_embeds)

        # Create causal mask
        mask = torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device))
        mask = mask.unsqueeze(0).unsqueeze(0)

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, mask)

        x = self.norm(x)

        # Find last non-padding token for each sequence
        non_pad_mask = (input_ids != 0).long()
        seq_lengths = non_pad_mask.sum(dim=1) - 1  # -1 for 0-indexing

        # Get embeddings at last token positions
        batch_indices = torch.arange(batch_size, device=input_ids.device)
        last_embeddings = x[batch_indices, seq_lengths]

        return last_embeddings


class GPT1WithClassifier(nn.Module):
    """GPT-1 model with classification head for sentiment analysis"""

    def __init__(self, gpt_model, num_classes=2, dropout=0.1):
        super().__init__()
        self.gpt = gpt_model
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(gpt_model.d_model, num_classes)

    def forward(self, input_ids, labels=None):
        # Get last token embedding
        last_embedding = self.gpt.get_last_token_embedding(input_ids)
        last_embedding = self.dropout(last_embedding)

        # Classification logits
        logits = self.classifier(last_embedding)

        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        return {'logits': logits, 'loss': loss}


def load_data(data_dir='HW2_data'):
    """Load movie review data from text files"""

    def read_reviews(filepath):
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            reviews = f.readlines()
        return [review.strip() for review in reviews if review.strip()]

    # Load training data
    train_pos = read_reviews(os.path.join(data_dir, 'training_pos.txt'))
    train_neg = read_reviews(os.path.join(data_dir, 'training_neg.txt'))

    # Load test data
    test_pos = read_reviews(os.path.join(data_dir, 'test_pos.txt'))
    test_neg = read_reviews(os.path.join(data_dir, 'test_neg.txt'))

    print(f"Loaded {len(train_pos)} positive training reviews")
    print(f"Loaded {len(train_neg)} negative training reviews")
    print(f"Loaded {len(test_pos)} positive test reviews")
    print(f"Loaded {len(test_neg)} negative test reviews")

    return {
        'train_pos': train_pos,
        'train_neg': train_neg,
        'test_pos': test_pos,
        'test_neg': test_neg
    }


def calculate_perplexity(loss):
    """Calculate perplexity from cross-entropy loss"""
    return np.exp(loss)


if __name__ == "__main__":
    # Load data
    data = load_data('HW2_data')

    # Combine all training texts for vocabulary building
    all_train_texts = data['train_pos'] + data['train_neg']

    # Build tokenizer
    tokenizer = SimpleTokenizer(vocab_size=10000)
    tokenizer.build_vocab(all_train_texts)
    tokenizer.save('tokenizer.pkl')

    print(f"\nDevice: {device}")
    print(f"Vocabulary size: {len(tokenizer.word2idx)}")
