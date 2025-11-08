# Membership Inference Attack - Comprehensive Results Comparison

| Attack Method           |   AUC Score |   TPR @ FPR=0.01 |   TPR @ FPR=0.001 |   TPR @ FPR=1e-6 |
|:------------------------|------------:|-----------------:|------------------:|-----------------:|
| Standard Shadow Attack  |      0.4951 |           0.0094 |            0.001  |           0      |
| Standard Naive Baseline |      0.5111 |           0.0102 |            0.0011 |           0      |
| DP-SGD Shadow Attack    |      0.5022 |           0.01   |            0.0007 |           0.0002 |
| DP-SGD Naive Baseline   |      0.502  |           0.0104 |            0.0009 |           0.0001 |