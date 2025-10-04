# DSC 291: Safety in Generative AI  
# Homework 1 Report - ResNet for MNIST Classification

**Course:** DSC 291: Safety in Generative AI  
**Assignment:** Homework 1 — Build a small neural network (ResNet-style) for hand‑written digit (MNIST) classification  
**Date:** October 2025  
**Group Members:** Aldan Creo, Benjamin Tenwolde, Suraj Ranganath, Nishchay Mahor

## Overview
This report documents our implementation and experimental analysis of a minimalist ResNet-inspired architecture for MNIST, following the homework specification. We implemented both the model components and the optimization loop from first principles (while still leveraging automatic differentiation), evaluated scaling depth, tuned learning rates, and explored robustness to off-center digit inputs.

## Assignment Scope
Build a feedforward ResNet-style model for MNIST using residual blocks composed of standard dense (or optionally convolutional) layers. The focus is on understanding: (1) residual connections, (2) depth vs performance, (3) learning rate sensitivity, and (4) sensitivity to spatial perturbations of inputs. 

## GenAI & Tooling Disclosure
We used GitHub Copilot (GPT‑5 backend) to assist with boilerplate and refactoring. All analytical answers in the Q&A section were written manually. Interaction details are provided in the accompanying `interaction_record.md` (or similarly named file) per assignment guidelines.

## Outline of this doc

- [Implementing the Notebook](#implementing-the-notebook)
- [Questions and Answers](#questions-and-answers)
	- [Why is the residual connection useful?](#why-is-the-residual-connection-useful)
	- [How does performance change with more layers?](#how-does-the-performance-of-resnet-change-as-you-increase-the-number-of-layers)
		- Figure 1: Accuracy vs Number of Blocks
	- [How easy / hard is it to tune the learning rate?](#how-easy--hard-is-it-to-tune-the-learning-rate)
		- Figures 2–3: Learning rate vs depth (SGD / Adam)
	- [Effect of off-center hand-written digits (dense vs conv)](#on-your-own-hand-written-digits-you-can-enter-it-from-from-my-demo-code-how-well-does-the-performance-of-the-neural-network-work-if-your-input-is-not-at-the-center-of-the-image-are-there-any-differences-if-you-use-dense-layer-vs-conv-layers)



## Implementing the Notebook

We used GPT-5 on GitHub Copilot. We prompted it with the assignment details to get the implementation. For details on our interaction, check the record attached as a separate file.

Our code runs on Google Colab achieving a test accuracy of 96.11% in 100.87 seconds of training time.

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
| 1 | 0.9220 | 0.9318 |
| 2 | 0.9437 | 0.9440 |
| 3 | 0.9527 | 0.9552 |
| 4 | 0.9510 | 0.9516 |
| 6 | 0.9527 | 0.9583 |
| 7 | 0.9527 | 0.9556 |

We also test the configuration for 0 blocks, which essentially means that we have an input FFNN directly connected to the output FFNN, essentially a 2-layer FFNN. Of course, this shows the worst performance (in fact, we were surprised it got to 90% accuracy).

![Plot of Accuracy vs Number of Blocks](images/accuracyVsNetworkDepth.png)
*Figure 1: Plot of Accuracy vs Number of Blocks*

### How easy / hard is it to tune the learning rate?

It's relatively easy. The implementation on the .ipynb notebook allows to configure that in the class `Config` (see section 2). The parameter is called `lr`. It just needs to be set to a desired value to override the default (0.01).

Below are the effects of different learning rates (swept over network depth) for SGD and Adam optimizers. (Depth here refers to the number of residual blocks.)

![SGD Learning Rate vs Depth (Validation Accuracy)](images/sgd_learningrate_depth.png)
*Figure 2: Validation accuracy across depths for several SGD learning rates.*

![Adam Learning Rate vs Depth (Validation Accuracy)](images/adam_learningrate_depth.png.png)
*Figure 3: Validation accuracy across depths for several Adam learning rates.*

### On your own hand-written digits (you can enter it from from my demo code), how well does the performance of the neural network work if your input is not at the center of the image? Are there any differences if you use dense layer vs conv layers?

If we draw a digit that's shifted to the left, the performance seems to drop significantly (for example, a 2 gets classified as 7). That seems to happen less often for digits that span the full width, centered in the box. It also decreases if the number's not full-size or tilted.

Performance seems to improve when we move from dense layers (default) to convolutional layers. This makes sense since Conv layers are better suited to focus on capturing possible permutations in the spatial locations of data points, i.e., they are better aware of spatial structures.
