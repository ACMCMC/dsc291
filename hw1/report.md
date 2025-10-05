# Homework 1 Report - ResNet for MNIST Classification

**Course:** DSC 291: Safety in Generative AI  
**Assignment:** Homework 1 — Build a small neural network (ResNet-style) for hand‑written digit (MNIST) classification  
**Date:** October 4, 2025  
**Group Members:** Aldan Creo, Benjamin Tenwolde, Suraj Ranganath, Nishchay Mahor

## Overview
This report documents our implementation and experimental analysis of a minimalist ResNet-inspired architecture for MNIST, following the homework specification. We implemented both the model components and the optimization loop from first principles (while still leveraging automatic differentiation), evaluated scaling depth, tuned learning rates, and explored robustness to off-center digit inputs.

## GenAI & Tooling Disclosure
We used GitHub Copilot (GPT‑5 backend) to assist with boilerplate and refactoring. All analytical answers in the Q&A section were written manually. Interaction details are provided in the accompanying `interaction_record.md` per assignment guidelines.

# Code and Submission

Since Gradescope does not allow us to submit multiple files, we are submitting this PDF. The complete project is available on Google Drive instead of GitHub because we would have had to make the repository public to share it, and we are not sure if that is allowed under academic integrity rules. Here's the link to the [Google Drive folder](https://drive.google.com/drive/folders/1MzeUdrILjI6Ltw8CRWobb-xJ98dKkfI-?usp=sharing).

## Outline of this doc

- [Homework 1 Report - ResNet for MNIST Classification](#homework-1-report---resnet-for-mnist-classification)
	- [Overview](#overview)
	- [GenAI \& Tooling Disclosure](#genai--tooling-disclosure)
- [Code and Submission](#code-and-submission)
	- [Outline of this doc](#outline-of-this-doc)
	- [Implementing the Notebook](#implementing-the-notebook)
	- [Questions and Answers](#questions-and-answers)
		- [Why is the residual connection useful?](#why-is-the-residual-connection-useful)
		- [How does the performance of ResNet change as you increase the number of layers?](#how-does-the-performance-of-resnet-change-as-you-increase-the-number-of-layers)
		- [How easy / hard is it to tune the learning rate?](#how-easy--hard-is-it-to-tune-the-learning-rate)
		- [On your own hand-written digits (you can enter it from from my demo code), how well does the performance of the neural network work if your input is not at the center of the image? Are there any differences if you use dense layer vs conv layers?](#on-your-own-hand-written-digits-you-can-enter-it-from-from-my-demo-code-how-well-does-the-performance-of-the-neural-network-work-if-your-input-is-not-at-the-center-of-the-image-are-there-any-differences-if-you-use-dense-layer-vs-conv-layers)

## Implementing the Notebook

We used GPT-5 on GitHub Copilot. We prompted it with the assignment details to get the implementation. For details on our interaction, check the record attached as a separate file.

We avoided using pre-built components (e.g. Adam for optimization) and instead implemented everything from scratch, using the JAX library for automatic differentiation. The notebook output corresponds to a local execution on a MacBook Air M4, but we also verified it runs on Google Colab achieving a test accuracy of 96.11% in 100.87 seconds of training time (when using Dense layers, convolutional layers take longer). To allow the Conv layers to be trained in a reasonable time, we use batch processing with a batch size of 128 and JIT compilation.

The main configuration parameters are in the `Config` class at the top of the notebook, which we used to answer the questions below. 

## Questions and Answers

Note: We wrote these answers without help from AI.

### Why is the residual connection useful?

Because it helps prevent the issue of vanishing gradients in models with lots of layers (e.g. modern architectures used in computer vision tasks, or Transformer-based architectures). They're an extra addition that can be helpful in improving training performance.

On top of that, they can help to improve performance as well by having some of the original input bypass the transformations that layers perform, i.e. sometimes we might want to retain some of the original "signal" that was in the layer's input.

### How does the performance of ResNet change as you increase the number of layers?

We experimented with varying numbers of the residual blocks and found that performance seems to plateau around 3 blocks (i.e. accuracy gains are marginal after 3 blocks). These are our full results:

| Blocks | Val Acc | Test Acc |
|--------|---------|----------|
| 0 | 0.8993 | 0.9064 |
| 1 | 0.9220 | 0.9317 |
| 2 | 0.9440 | 0.9448 |
| 3 | 0.9523 | 0.9555 |
| 4 | 0.9540 | 0.9522 |
| 6 | 0.9557 | 0.9614 |
| 7 | 0.9507 | 0.9560 |

We also test the configuration for 0 blocks, which essentially means that we have an input FFNN directly connected to the output FFNN, essentially a 2-layer FFNN. Of course, this shows the worst performance (in fact, we were surprised it got to 90% accuracy).

![Plot of Accuracy vs Number of Blocks](images/accuracyVsNetworkDepth.png)

*Figure 1: Plot of Accuracy vs Number of Blocks*

### How easy / hard is it to tune the learning rate?

It's relatively easy. The implementation on the .ipynb notebook allows to configure that in the class `Config` (see section 2). The parameter is called `lr`. It just needs to be set to a desired value to override the default (0.01).

Below are the effects of different learning rates (swept over network depth using a posterior request on a separate chat instance, at the bottom of the notebook) with our barebones SGD implementation. Depth here refers to the number of residual blocks.

![Learning Rate vs Depth (Validation Accuracy)](images/sgd_learningrate_depth.png)

*Figure 2: Validation accuracy across depths for several SGD learning rates.*

### On your own hand-written digits (you can enter it from from my demo code), how well does the performance of the neural network work if your input is not at the center of the image? Are there any differences if you use dense layer vs conv layers?

If we draw a digit that's shifted to the left, the performance seems to drop significantly (for example, a 2 gets classified as 7). That seems to happen less often for digits that span the full width, centered in the box. It also decreases if the number's not full-size or tilted.

We couldn't test Tkinter on Google Colab (it's not supported), and we did not have a local environment with a GPU where we could train with the convolutional layers, so it was not possible for us to test the second part of the question due to the lack of available resources. But we can expect that performance would improve when we move from dense layers (default) to convolutional layers. This makes sense since Conv layers are better suited to focus on capturing possible permutations in the spatial locations of data points, i.e., they are better aware of spatial structures.
