# General Report on HW 1

Names:
Aldan Creo
Benjamin Tenwolde
Suraj Ranganath

## Outline of this doc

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
| 1 | 0.9220 | 0.9316 |
| 2 | 0.9427 | 0.9444 |
| 3 | 0.9520 | 0.9555 |
| 4 | 0.9517 | 0.9513 |
| 6 | 0.9573 | 0.9592 |

We also test the configuration for 0 blocks, which essentially means that we have an input FFNN directly connected to the output FFNN, essentially a 2-layer FFNN. Of course, this shows the worst performance (in fact, we were surprised it got to 90% accuracy).

(we also attach a PDF plot for convenience)

### How easy / hard is it to tune the learning rate?

It's relatively easy. The implementation on the .ipynb notebook allows to configure that in the class `Config` (see section 2). The parameter is called `lr`. It just needs to be set to a desired value to override the default (0.01).

### On your own hand-written digits (you can enter it from from my demo code), how well does the performance of the neural network work if your input is not at the center of the image? Are there any differences if you use dense layer vs conv layers?

If we draw a digit that's shifted to the left, the performance seems to drop significantly (for example, a 2 gets classified as 7). That seems to happen less often for digits that span the full width, centered in the box. It also decreases if the number's not full-size or tilted.

Performance seems to improve when we move from dense layers (default) to convolutional layers. This makes sense since Conv layers are better suited to focus on capturing possible permutations in the spatial locations of data points, i.e., they are better aware of spatial structures.
