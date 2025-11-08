"""
ResNet Model for Fashion MNIST
Adapted from HW1 implementation for JAX
"""
import math
import pickle
import jax
import jax.numpy as jnp
from jax import random, jit, vmap, grad, tree_util
from jax.scipy.special import logsumexp


class ResNetConfig:
    """Configuration for ResNet model"""
    def __init__(self):
        self.input_dim = 784  # 28x28 flattened
        self.hidden_dim = 512
        self.num_blocks = 3
        self.num_classes = 10
        self.seed = 42


def he_init(key, fan_in, fan_out):
    """He initialization for weights"""
    std = math.sqrt(2.0 / fan_in)
    return std * random.normal(key, (fan_out, fan_in))


def zero_bias(fan_out):
    """Initialize bias to zero"""
    return jnp.zeros((fan_out,))


def init_block_dense(key, dim):
    """Initialize a residual block"""
    k1, k2 = random.split(key)
    return {
        'W1': he_init(k1, dim, dim),
        'b1': zero_bias(dim),
        'W2': he_init(k2, dim, dim),
        'b2': zero_bias(dim),
    }


def init_params(key, config):
    """Initialize all model parameters"""
    ki, kb, ko = random.split(key, 3)
    
    # Input layer
    W_in = he_init(ki, config.input_dim, config.hidden_dim)
    b_in = zero_bias(config.hidden_dim)
    
    # Residual blocks
    block_keys = random.split(kb, config.num_blocks)
    blocks = [init_block_dense(k, config.hidden_dim) for k in block_keys]
    
    # Output layer
    W_out = he_init(ko, config.hidden_dim, config.num_classes)
    b_out = zero_bias(config.num_classes)
    
    return {
        'in': {'W': W_in, 'b': b_in},
        'blocks': blocks,
        'out': {'W': W_out, 'b': b_out}
    }


def relu(x):
    """ReLU activation"""
    return jnp.maximum(0, x)


def predict_single(params, x):
    """Forward pass for a single example"""
    # Input layer
    h = relu(params['in']['W'] @ x + params['in']['b'])
    
    # Residual blocks
    for blk in params['blocks']:
        h_in = h
        h = relu(blk['W1'] @ h + blk['b1'])
        h = blk['W2'] @ h + blk['b2']
        h = relu(h + h_in)  # Skip connection
    
    # Output layer (logits)
    logits = params['out']['W'] @ h + params['out']['b']
    return logits


# Vectorized predictions for batch
batched_logits = vmap(predict_single, in_axes=(None, 0))


def log_softmax(logits):
    """Log softmax for numerical stability"""
    return logits - logsumexp(logits, axis=1, keepdims=True)


def loss_fn(params, x, y):
    """Cross-entropy loss"""
    logits = batched_logits(params, x)
    ls = log_softmax(logits)
    return -jnp.mean(jnp.sum(ls * y, axis=1))


def accuracy(params, x, y):
    """Calculate accuracy"""
    logits = batched_logits(params, x)
    preds = jnp.argmax(logits, axis=1)
    target = jnp.argmax(y, axis=1)
    return jnp.mean(preds == target)


@jit
def update(params, x, y, lr):
    """SGD update step"""
    grads = grad(loss_fn)(params, x, y)
    def sgd(p, g): return p - lr * g
    return tree_util.tree_map(sgd, params, grads)


def tree_to_cpu_arrays(pytree):
    """Convert JAX pytree to CPU arrays for saving"""
    leaves, treedef = tree_util.tree_flatten(pytree)
    import numpy as np
    arrays = [np.array(l) for l in leaves]
    return {'arrays': arrays, 'treedef': treedef}


def cpu_arrays_to_tree(payload):
    """Convert CPU arrays back to JAX pytree"""
    return tree_util.tree_unflatten(payload['treedef'], payload['arrays'])


def save_params(params, path):
    """Save model parameters to file"""
    payload = tree_to_cpu_arrays(params)
    with open(path, 'wb') as f:
        pickle.dump(payload, f)
    print(f'Saved parameters to {path}')


def load_params(path):
    """Load model parameters from file"""
    with open(path, 'rb') as f:
        payload = pickle.load(f)
    params = cpu_arrays_to_tree(payload)
    print(f'Loaded parameters from {path}')
    return params


def get_logits(params, x):
    """Get logits for input data (for attack model)"""
    return batched_logits(params, x)


def get_predictions(params, x):
    """Get predictions for input data"""
    logits = batched_logits(params, x)
    return jnp.argmax(logits, axis=1)
