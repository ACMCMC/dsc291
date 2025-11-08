# Model Accuracy Comparison: Standard vs DP-SGD

| Model           |   Train Acc |   Val Acc | Privacy (ε)   |
|:----------------|------------:|----------:|:--------------|
| Standard Target |      0.9059 |    0.874  | N/A           |
| DP-SGD Target   |      0.651  |    0.6483 | 1.67          |
| Standard Shadow |      0.8976 |    0.8693 | N/A           |
| DP-SGD Shadow   |      0.6114 |    0.5987 | 2.49          |