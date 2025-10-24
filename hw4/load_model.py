"""
Load MNIST data and trained model from HW1.
This module provides utilities to load the MNIST dataset and the trained ResNet model.
"""

import os
import gzip
import shutil
import pickle
import urllib.request
from urllib.error import URLError
from zipfile import ZipFile
import numpy as np
import jax
import jax.numpy as jnp
from jax import random, vmap, grad, jit
from jax.nn import log_softmax as jax_log_softmax
from jax.scipy.special import logsumexp


class Config:
    """Configuration for MNIST data and model."""
    data_dir: str = './mnist_data_jax'
    seed: int = 42
    input_dim: int = 784
    hidden_dim: int = 512
    num_blocks: int = 3
    num_classes: int = 10
    use_conv: bool = False  # HW1 used FC ResNet

CFG = Config()


def set_seed(seed):
    """Set random seed for reproducibility."""
    global key
    key = random.PRNGKey(seed)
    return key


key = set_seed(CFG.seed)


def download_and_extract_mnist():
    """Download and extract MNIST dataset if not already present."""
    MNIST_ZIP_URL = 'https://data.deepai.org/mnist.zip'
    os.makedirs(CFG.data_dir, exist_ok=True)
    flag_file = os.path.join(CFG.data_dir, 'extracted.flag')
    
    if not os.path.exists(flag_file):
        local_zip = os.path.join(CFG.data_dir, 'mnist.zip')
        if not os.path.exists(local_zip):
            print('Downloading mnist.zip ...')
            try:
                urllib.request.urlretrieve(MNIST_ZIP_URL, local_zip)
            except URLError as e:
                raise RuntimeError(f'Failed to download MNIST zip: {e}')
        
        with ZipFile(local_zip, 'r') as zf:
            zf.extractall(CFG.data_dir)
        os.remove(local_zip)
        
        # Extract gz files
        def extract_gz(name):
            gz_path = os.path.join(CFG.data_dir, name)
            raw_path = gz_path[:-3]
            if not os.path.exists(raw_path):
                with gzip.open(gz_path, 'rb') as f_in, open(raw_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
        
        for n in ['train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz',
                  't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz']:
            extract_gz(n)
        
        with open(flag_file, 'w') as f:
            f.write('ok')
        print('MNIST extracted.')
    else:
        print('Using cached MNIST extraction.')


def load_images(path):
    """Load MNIST images from IDX file."""
    with open(path, 'rb') as f:
        data = f.read()
    assert int.from_bytes(data[0:4], 'big') == 2051
    n = int.from_bytes(data[4:8], 'big')
    r = int.from_bytes(data[8:12], 'big')
    c = int.from_bytes(data[12:16], 'big')
    arr = np.frombuffer(data, dtype=np.uint8, offset=16).reshape(n, r*c).astype(np.float32) / 255.0
    return arr


def load_labels(path):
    """Load MNIST labels from IDX file."""
    with open(path, 'rb') as f:
        data = f.read()
    assert int.from_bytes(data[0:4], 'big') == 2049
    n = int.from_bytes(data[4:8], 'big')
    arr = np.frombuffer(data, dtype=np.uint8, offset=8)
    return arr


def load_mnist_data():
    """
    Load MNIST training and test data.
    
    Returns:
        tuple: (train_images, train_labels, train_labels_int, 
                test_images, test_labels, test_labels_int)
    """
    download_and_extract_mnist()
    
    train_images = load_images(os.path.join(CFG.data_dir, 'train-images-idx3-ubyte'))
    train_labels_int = load_labels(os.path.join(CFG.data_dir, 'train-labels-idx1-ubyte'))
    test_images = load_images(os.path.join(CFG.data_dir, 't10k-images-idx3-ubyte'))
    test_labels_int = load_labels(os.path.join(CFG.data_dir, 't10k-labels-idx1-ubyte'))
    
    # One-hot encode labels
    train_labels = np.eye(CFG.num_classes, dtype=np.float32)[train_labels_int]
    test_labels = np.eye(CFG.num_classes, dtype=np.float32)[test_labels_int]
    
    print(f'Train set: {train_images.shape}, {train_labels.shape}')
    print(f'Test  set: {test_images.shape}, {test_labels.shape}')
    
    return train_images, train_labels, train_labels_int, test_images, test_labels, test_labels_int


# Model definition (from HW1)
def relu(x):
    """ReLU activation function."""
    return jnp.maximum(0, x)


def predict_single(params, x):
    """
    Forward pass for a single example.
    
    Args:
        params: Model parameters dictionary
        x: Input image (784,) flattened
    
    Returns:
        logits: Output logits (10,)
    """
    h = relu(params['in']['W'] @ x + params['in']['b'])
    for blk in params['blocks']:
        h_in = h
        h = relu(blk['W1'] @ h + blk['b1'])
        h = blk['W2'] @ h + blk['b2']
        h = relu(h + h_in)
    logits = params['out']['W'] @ h + params['out']['b']
    return logits


# Vectorized predictions
batched_logits = vmap(predict_single, in_axes=(None, 0))


def log_softmax(logits):
    """Compute log-softmax."""
    return logits - logsumexp(logits, axis=1, keepdims=True)


def softmax(logits):
    """Compute softmax probabilities."""
    return jnp.exp(log_softmax(logits))


def loss_fn(params, x, y):
    """
    Compute cross-entropy loss.
    
    Args:
        params: Model parameters
        x: Input batch (B, 784)
        y: One-hot labels (B, 10)
    
    Returns:
        loss: Scalar loss value
    """
    logits = batched_logits(params, x)
    ls = log_softmax(logits)
    return -jnp.mean(jnp.sum(ls * y, axis=1))


def accuracy(params, x, y):
    """
    Compute classification accuracy.
    
    Args:
        params: Model parameters
        x: Input batch (B, 784)
        y: One-hot labels (B, 10)
    
    Returns:
        acc: Accuracy as float
    """
    logits = batched_logits(params, x)
    preds = jnp.argmax(logits, axis=1)
    target = jnp.argmax(y, axis=1)
    return jnp.mean(preds == target)


def init_params(seed, input_dim, hidden_dim, num_blocks, num_classes):
    """
    Initialize model parameters.
    
    Args:
        seed: Random seed
        input_dim: Input dimension (784)
        hidden_dim: Hidden layer dimension
        num_blocks: Number of residual blocks
        num_classes: Number of output classes (10)
    
    Returns:
        params: Dictionary of model parameters
    """
    key = random.PRNGKey(seed)
    keys = random.split(key, 3 + num_blocks * 2)
    
    # Input layer
    W_in = random.normal(keys[0], (hidden_dim, input_dim)) * 0.01
    b_in = jnp.zeros(hidden_dim)
    
    # Residual blocks
    blocks = []
    for i in range(num_blocks):
        W1 = random.normal(keys[1 + 2*i], (hidden_dim, hidden_dim)) * 0.01
        b1 = jnp.zeros(hidden_dim)
        W2 = random.normal(keys[2 + 2*i], (hidden_dim, hidden_dim)) * 0.01
        b2 = jnp.zeros(hidden_dim)
        blocks.append({'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2})
    
    # Output layer
    W_out = random.normal(keys[-1], (num_classes, hidden_dim)) * 0.01
    b_out = jnp.zeros(num_classes)
    
    params = {
        'in': {'W': W_in, 'b': b_in},
        'blocks': blocks,
        'out': {'W': W_out, 'b': b_out}
    }
    
    return params


def load_trained_model(model_path='./models/resnet_mnist_best.pkl'):
    """
    Load trained model parameters from HW1.
    
    Args:
        model_path: Path to saved model pickle file
    
    Returns:
        params: Model parameters dictionary
    """
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}")
        print("Initializing random model. Train it first!")
        return init_params(CFG.seed, CFG.input_dim, CFG.hidden_dim, 
                          CFG.num_blocks, CFG.num_classes)
    
    with open(model_path, 'rb') as f:
        saved = pickle.load(f)
    
    # Check if this is a flattened pytree (from JAX tree_flatten)
    if isinstance(saved, dict) and 'treedef' in saved and 'arrays' in saved:
        # Unflatten the pytree
        params = jax.tree_util.tree_unflatten(saved['treedef'], saved['arrays'])
        print(f"Loaded model from {model_path} (pytree format)")
    else:
        # Direct dictionary format
        params = saved
        print(f"Loaded model from {model_path}")
    
    return params


def evaluate_model(params, test_images, test_labels, batch_size=1000):
    """
    Evaluate model on test set.
    
    Args:
        params: Model parameters
        test_images: Test images (N, 784)
        test_labels: Test labels one-hot (N, 10)
        batch_size: Batch size for evaluation
    
    Returns:
        acc: Test accuracy
    """
    n = test_images.shape[0]
    accs = []
    
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_x = test_images[start:end]
        batch_y = test_labels[start:end]
        acc = accuracy(params, batch_x, batch_y)
        accs.append(float(acc))
    
    avg_acc = np.mean(accs)
    return avg_acc


if __name__ == '__main__':
    # Test data loading and model
    print("Testing data loading...")
    train_images, train_labels, train_labels_int, test_images, test_labels, test_labels_int = load_mnist_data()
    
    print("\nTesting model loading...")
    params = load_trained_model()
    
    print("\nEvaluating model on test set...")
    test_acc = evaluate_model(params, test_images, test_labels)
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    if test_acc < 0.95:
        print("WARNING: Model accuracy is below 95%. Please train a better model first.")
    else:
        print("Model meets the >95% accuracy requirement!")
