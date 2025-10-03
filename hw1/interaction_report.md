ACMCMC: I've been given the following assignment:


```
DSC 291 Homework 1 ResNet for MNIST classification
The main goal is for you to build a small neural network model for hand-written digit recognition.

Rules:
You are allowed to (and encouraged to) use any GenAI tools for you to work it out. If you are doing vibe coding, please include the sequence of "prompts" and interactions.
The requirements that we will be evaluating your group's work are:
The base model of interest is one ResNet block (from Slide 31 of the Lecture 1) with standard "dense" layers (rather than convolutional layers). You are free to tweak the parameters by stacking more layers or replacing "dense" layer with "convolutional" layers.

You implement the model from scratch without using off-the-shelf modules (e.g., off-the-shelf packages such as torch.nn and flax should be avoided for this homework).

The optimizer should also be implemented from scratch (don't use torch.optim or optax). Just don't implement the gradient yourself. Make sure you use autograd for gradients (e.g. jax.grad).

The training code is fast enough that it runs on free-tier Collab and halts in minutes (rather than hours).

The trained model works reasonably well on the test set for MNIST ( > 95% classification accuracy)

If you don't understand anything (e.g., jargons) from the above instruction: ask an LLM, ask a question on Piazza, or ask folks in your group, or ask your TAs.

As the first homework, I am providing an end-to-end working code example (for an MLP rather than ResNet) in case you got stuck on anything.
```

Help me implement this step by step. First tell me what you're gonna do, then I'll confirm or edit your implementation plan. Modular code; simple implementation.

GitHub Copilot: Created 13 todos

Here's a clear plan for Homework 1 — review and let me know what to adjust before I start creating files.

High-level approach:
We'll use JAX (pure functional style) but avoid high-level modules like flax/haiku/elegy. We'll manually define parameter dicts (PyTrees) and forward functions. Autograd (jax.grad / value_and_grad) will handle gradients. Everything else (layers, ResNet block, optimizer, training loop) is handwritten.

Planned modules (each small and readable):
1. data.py: Download + parse MNIST (no external dataset libs), return NumPy/JAX arrays.
2. layers.py: Dense layer forward + init, activations (relu, softmax), utility initializers (He/Xavier).
3. resnet.py: Single fully-connected residual block (two dense layers + residual path).
4. model.py: Build parameter tree + forward pass for configurable depth.
5. optim.py: SGD w/ momentum (and maybe Adam as second option).
6. train.py: Core training loop (epochs, batching, logging, early stop at >95% test accuracy).
7. eval.py: Load saved params and report test accuracy.
8. utils.py: batching, parameter counting, RNG helpers.
9. config.py: Central hyperparameters (learning rate, batch size, hidden size, num blocks, etc.).
10. tests/ (optional but helpful): Sanity tests (forward shape, one training step).
11. README.md: How to run, requirements, mapping to assignment rules.

Model shape (default):
Input 784 -> Dense hidden (e.g. 256) -> k residual blocks (each returns same hidden dim) -> Output Dense 10.

Residual block:
y = x
h = relu(W1 x + b1)
h = W2 h + b2
if dims mismatch: y = P x (linear projection)
out = relu(h + y)

Loss:
Mean cross-entropy from logits + optional L2 weight decay (manual).

Optimizer:
Manual param update: tree_map over params & grads.
We'll start with momentum SGD (lr, momentum, weight_decay). Adam optional if time.

Performance:
JIT important pieces (forward, loss+grad, update_step) via @jax.jit to ensure speed on Colab CPU/GPU.

Stopping criteria:
Stop early when test accuracy surpasses 95% after an epoch; still save final params.

File outputs:
Save params as .npz (flattened with tree serialization using jax.tree_util.tree_flatten + metadata) or simpler: use serialization via flax is disallowed, so we implement simple custom (store leaves + structure).

Simpler alternative: use pickle (but maybe avoid for clarity). I'll implement a small (leaves, treedef) save/load.

Assumptions (call out if you disagree):
- JAX is acceptable (since only high-level modules are restricted).
- Using numpy for data parsing is okay.
- Using jax.random for init accepted.
- No need for GPU-specific code; will run fine on CPU but benefits from GPU if available.

Let me know:
- Hidden size preference? (Default 256)
- Number of residual blocks? (Default 2)
- Include Adam? (Optional; default only momentum SGD)
- OK with using JAX?

Once you confirm or tweak these, I’ll scaffold the files and start implementing step by step.

What would you like to adjust?

ACMCMC: let's set up a conda env locally (prefix .conda) with python 3.11 and torch instead of jax. other defaults are fine.

Let's start on the first requirement, then we'll move on to the next.

GitHub Copilot: Gathering current directory contents before adding environment setup files. 

Read [](file:///home/acreomarino/dsc291/hw1)

Checking if conda is available before generating exact activation instructions. 

Ran terminal command: conda --version

Updated todo list

Starting with requirement 1: confirm framework & assumptions and set up the conda environment with PyTorch (no torch.nn usage in our model code).

## Framework & Assumptions (to be locked in)
- Environment: Conda env at path `.conda` (local prefix, not a named env)
- Python version: 3.11
- Library: PyTorch (for tensor ops + autograd only). We will NOT use `torch.nn` modules or `torch.optim`.
- We'll manually implement:
  - Parameter dictionaries (Python dict of tensors)
  - Forward passes using functional operations (`matmul`, `add`, `relu`, etc.)
  - Loss function (cross-entropy) manually
  - Optimizer (Momentum SGD, optional Adam later)
- MNIST: We'll download raw IDX files via `urllib.request` (no `torchvision`, since that would provide off-the-shelf conveniences).
- Serialization: Use `torch.save` / `torch.load` (it’s fine; we’re not using model classes) or optionally a pure `pickle`. Torch’s is convenient and standard.
- Determinism: Set manual seed (e.g., 42) for reproducible runs.
- Target: >95% test accuracy within a few epochs (expect ~2–4 minutes CPU).
- Default hyperparams: hidden size 256, 2 residual blocks, batch size 128, lr 0.01 momentum 0.9, weight decay 1e-4.

If this all looks good I’ll proceed to:
1. Create the conda environment setup instructions plus a `requirements.txt` (even though we use conda, `requirements.txt` is still helpful).
2. Scaffold project files (empty or minimal stubs) so we can fill them in step by step.

Let me know if you want any changes (different hidden size, number of blocks, optimizer defaults, serialization preference). If no edits, I’ll implement the scaffold next and mark requirement 1 complete.

Reply with:
- “Proceed” (keep defaults)
or
- Your adjustments.

ACMCMC: proceed. But let's generate the code as a ipynb instead of python file so i can upload it to google colab

GitHub Copilot: Updating todo list to mark requirement 1 complete and begin project scaffold with notebook approach. 

Starting (2/13) *Project scaffold (notebook)*

Creating initial notebook with scaffolded cells for the project. 

Using "Create New Jupyter Notebook"

Creating empty notebook file to scaffold the project. 

Created [](file:///home/acreomarino/dsc291/hw1/resnet_mnist.ipynb)

Populating the newly created notebook with structured cells per the required outline adapted to MNIST ResNet assignment context. 

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Continuing notebook population with imports and config cells per outline and assignment-specific implementation. 

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Adding data loader cells for MNIST download and inspection. 

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Continuing with preprocessing, feature engineering (minimal), train split, and baseline placeholder cells. 

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Adding model parameter initialization, residual block, forward, loss, optimizer, training loop, evaluation, visualization placeholder, hyperparameter tuning placeholder, save/load, environment export, and script conversion cells. 

Continue to iterate?
[object Object]

Made changes.

ACMCMC: @agent Continue: "Continue to iterate?"

GitHub Copilot: Editing notebook

Updated todo list

Inserting cells to implement dense layers, activation functions, and ResNet block in the notebook. 

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Editing notebook

Made changes.

ACMCMC: .

GitHub Copilot: 