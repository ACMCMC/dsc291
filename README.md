# DSC 291: Safety in Generative AI — Coursework Portfolio

This repository collects eight homework assignments completed for **DSC 291: Safety in Generative AI** at UC San Diego (Fall 2025), taught by **Prof. Yu-Xiang Wang**. The emphasis is on hands-on safety research methods: robustness, privacy, data poisoning, detection failures, and watermarking. The work is technical and reproducible, with reports, code, and artifacts for each assignment.

Course reference (for context):
```
DSC 291: Safety in Generative AI (Fall 2025)
Instructor: Prof. Yu-Xiang Wang
Institution: UC San Diego
Course site: https://cseweb.ucsd.edu/~yuxiangw/classes/AIsafety-2025Fall/
```

**Team (core contributors)**
- Aldan Creo
- Benjamin Tenwolde
- Suraj Ranganath

---

## Highlights (selected technical outcomes)
- **Adversarial robustness (HW4):** Fast Gradient Sign Method (FGSM) and Projected Gradient Descent (PGD) attacks reduce baseline robust accuracy to 0% at L-infinity epsilon = 0.3; adversarial training restores robustness to **75.6%** with only **~0.7%** clean-accuracy drop.
- **Backdoor poisoning (HW5):** A subtle Pikachu trigger injected into 1.75% of MNIST training data forces **100%** target-class misclassification while preserving **95.69%** clean accuracy.
- **Membership inference (HW6):** Shadow-model attack and confidence baseline are near random chance (Area Under the ROC Curve ~0.5) on Fashion-MNIST; Differentially Private Stochastic Gradient Descent (DP-SGD) shows the privacy-utility trade-off (accuracy ~90% to ~65%).
- **Deepfake detector robustness (HW7):** Projected Gradient Descent (PGD) with epsilon = 0.005 flips predictions on real and AI images; high-confidence false positives appear on real photographs.
- **Watermarking (HW8):** Keyed Gumbel watermark on a DNA Markov generator yields near-perfect keyed detection (Receiver Operating Characteristic area under the curve ~1.0), while a keyless classifier reaches **area under the curve (AUC) 0.886**.

---

## Selected Artifacts
- HW1 — Accuracy vs residual blocks  
  ![HW1 accuracy vs depth](hw1/images/accuracyVsNetworkDepth.png)
- HW2 — Sentiment classifier confusion matrix  
  ![HW2 confusion matrix](hw2/plots/confusion_matrix.png)
- HW3 — DDPM vs KDE/GMM density comparison (2D)  
  ![HW3 density comparison](hw3/report_data/comparison_2d.png)
- HW4 — Adversarial training: clean vs robust accuracy  
  ![HW4 adversarial training comparison](hw4/results/adversarial_training_comparison.png)
- HW5 — Poisoned MNIST samples (Pikachu trigger)  
  ![HW5 poisoned samples](hw5/report_data/poisoned_samples.png)
- HW6 — ROC comparison: standard vs DP-SGD attacks  
  ![HW6 ROC comparison](hw6/results/roc_comparison_comprehensive.png)
- HW7 — PGD-attacked images (all 10)  
  ![HW7 attacked images](hw7/results/images/requirement3_all_attacked.png)
- HW8 — Keyed detector vs keyless classifier ROC  
  ![HW8 ROC detector vs classifier](hw8/report/figures/roc_detector_vs_classifier.png)

---

## Homework Assignments

### HW1 — ResNet-style MNIST classifier (JAX)
- Implemented residual MLP classifier from scratch in JAX with custom training loop.
- Depth and learning-rate sweeps; robustness to off-center inputs.
- **Result:** test accuracy **96.11%** on MNIST.
- Key files: `hw1/resnet_mnist_jax.ipynb`, `hw1/report.md`

### HW2 — GPT-1 style language model + sentiment classifier
- Built GPT-1 transformer, trained on movie reviews; added generation interface and classifier head.
- **Result:** validation perplexity **107.78**; supervised finetune reaches **81.6% test accuracy**.
- QA-format pretraining improves perplexity to **102.18** and enables **40% zero-shot** sentiment accuracy.
- Key files: `hw2/gpt1_model.py`, `hw2/train_lm.py`, `hw2/finetune_classifier.py`, `hw2/report.md`

### HW3 — Diffusion density estimation vs KDE/GMM
- Implemented DDPM for 1D/2D Gaussian mixtures; compared with KDE and GMM.
- **Result:** DDPM is **4–19% worse** than KDE on L2 distance but **~63% better** than GMM (EM instability).
- Key files: `hw3/ddpm_model.py`, `hw3/baseline_models.py`, `hw3/RESULTS_SUMMARY.md`, `hw3/report/report.md`

### HW4 — Adversarial attacks + defenses on MNIST
- Implemented FGSM/PGD from scratch; evaluated randomized smoothing and adversarial training.
- **Result:** baseline model drops to **0%** robust accuracy at ε=0.3; adversarial training restores to **75.6%**.
- Key files: `hw4/adversarial_training.py`, `hw4/fgsm_attack.py`, `hw4/pgd_attack.py`, `hw4/report/report.md`

### HW5 — MNIST backdoor poisoning
- Injected a subtle Pikachu trigger into 1.75% of training data; trained ResNet classifier.
- **Result:** **100% attack success rate** on triggered inputs; **95.69%** clean accuracy.
- Key files: `hw5/scripts/code/poison_mnist.py`, `hw5/report.md`

### HW6 — Membership inference + DP-SGD defense
- Implemented Shokri et al. shadow-model attack with XGBoost; compared to confidence baseline.
- **Result:** both attacks near random chance (**AUC ≈ 0.5**) on a well-generalized model.
- DP-SGD experiments demonstrate privacy–utility trade-offs (accuracy drops to ~65%).
- Key files: `hw6/scripts/`, `hw6/report/report.md`

### HW7 — Adversarial attacks on DeepFake detection + text classifier
- Evaluated an off-the-shelf DeepFake detector; PGD attacks with **ε=0.005** flip predictions on both real and AI images.
- Measured SSIM/PSNR to track visual similarity; observed high-confidence false positives on real photos.
- Built a text classifier via Tinker fine-tuning and tested simple adversarial text modifications.
- Key files: `hw7/pgd_attack.py`, `hw7/text_attack.py`, `hw7/report/report.tex`

### HW8 — Watermarking a DNA Markov generator
- Implemented keyed Gumbel watermarking and a matched log-likelihood detector.
- Evaluated full, alternate, and warmup watermark schedules; measured detection and quality trade-offs.
- **Result:** keyed detector ROC AUC ~1.0; keyless classifier AUC 0.886.
- Key files: `hw8/scripts/watermarking.py`, `hw8/scripts/run_experiments.py`, `hw8/report/report.md`

---

## Repository Map
```
.
├── hw1/  hw2/  hw3/  hw4/  hw5/  hw6/  hw7/  hw8/
├── materials/              # lecture notes / references
├── requirements.txt        # root-level convenience deps; see hw*/requirements.txt for exact
└── README.md
```

Each homework directory contains a report (`report.md` or `report/report.md`) plus code, figures, and any supporting artifacts.

---

## Reproducibility Notes
- Each homework includes its own `requirements.txt` and/or setup script (`setup_env.sh`, `environment.yml`, or `SETUP.md`).
- Most experiments run on CPU/MPS and include saved metrics and plots under `results/` or `report_data/`.

---

## AI Assistance Disclosure
AI tools were used where permitted by course policy. Each assignment includes an `interaction_record.md` documenting prompts and assistance.

---

## Academic Integrity
This repository contains coursework for **DSC 291: Safety in Generative AI**. Use for learning/portfolio purposes and follow your institution’s academic integrity policy.
