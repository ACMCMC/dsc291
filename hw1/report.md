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

### How easy / hard is it to tune the learning rate?

### On your own hand-written digits (you can enter it from from my demo code), how well does the performance of the neural network work if your input is not at the center of the image? Are there any differences if you use dense layer vs conv layers?
