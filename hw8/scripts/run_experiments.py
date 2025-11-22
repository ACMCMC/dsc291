from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from watermarking import (
    VOCAB_SIZE,
    WatermarkConfig,
    detection_score,
    get_device,
    log_likelihood_under_markov,
    sample_markov_plain,
    sample_markov_watermarked,
    TOKEN_TO_IDX,
)

sns.set_theme(style="whitegrid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DSC291 HW8 watermarking experiments.")
    parser.add_argument("--num-seq", type=int, default=400, help="Sequences per class for main experiments.")
    parser.add_argument("--seq-len", type=int, default=100, help="Sequence length.")
    parser.add_argument("--prefix-length", type=int, default=6, help="Prefix length m for watermark PRF.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--key", type=str, default="dsc291-secret-key", help="Secret key for watermarking.")
    parser.add_argument("--skip-classifier", action="store_true", help="Skip optional classifier experiment.")
    parser.add_argument("--classifier-epochs", type=int, default=15, help="Epochs for optional classifier.")
    return parser.parse_args()


def ensure_dirs() -> None:
    Path("report").mkdir(exist_ok=True)
    Path("report/figures").mkdir(parents=True, exist_ok=True)
    Path("report_data").mkdir(exist_ok=True)


def select_device_name(cli_choice: str) -> torch.device:
    if cli_choice == "auto":
        return get_device()
    return torch.device(cli_choice)


def generate_sequences(
    num_sequences: int,
    length: int,
    device: torch.device,
    wm_config: Optional[WatermarkConfig],
    label: str,
    seed: int,
) -> List[Dict]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    records: List[Dict] = []
    desc = f"{label} ({wm_config.prefix_length if wm_config else 'plain'})"
    for _ in tqdm(range(num_sequences), desc=desc, unit="seq"):
        if label == "watermarked":
            assert wm_config is not None, "Watermarked generation needs a config."
            seq = sample_markov_watermarked(length, wm_config, generator=generator, device=device)
        else:
            seq = sample_markov_plain(length, generator=generator, device=device)
        ll = log_likelihood_under_markov(seq)
        if wm_config is not None:
            raw_det, z_det = detection_score(seq, wm_config, device=device)
        else:
            raw_det, z_det = 0.0, 0.0
        records.append(
            {
                "sequence": seq,
                "label": label,
                "log_likelihood": ll,
                "detection_raw": raw_det,
                "detection_z": z_det,
            }
        )
    return records


def plot_distribution(
    df: pd.DataFrame,
    variant: str,
    metric: str,
    xlabel: str,
    title: str,
    output_path: Path,
) -> None:
    plt.figure(figsize=(7, 4))
    subset = df[df["variant"] == variant]
    sns.kdeplot(data=subset, x=metric, hue="label", fill=True, common_norm=False, alpha=0.35)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_variant(
    name: str,
    wm_config: WatermarkConfig,
    args: argparse.Namespace,
    device: torch.device,
) -> pd.DataFrame:
    records: List[Dict] = []
    seed_base = args.seed * 13
    records.extend(
        generate_sequences(
            num_sequences=args.num_seq,
            length=args.seq_len,
            device=device,
            wm_config=wm_config,
            label="watermarked",
            seed=seed_base + 1,
        )
    )
    records.extend(
        generate_sequences(
            num_sequences=args.num_seq,
            length=args.seq_len,
            device=device,
            wm_config=wm_config,
            label="plain",
            seed=seed_base + 2,
        )
    )
    df = pd.DataFrame.from_records(records)
    df["variant"] = name
    return df


def sweep_m_values(
    m_values: List[int],
    args: argparse.Namespace,
    device: torch.device,
) -> pd.DataFrame:
    rows: List[Dict] = []
    for i, m in enumerate(m_values):
        config = WatermarkConfig(key=args.key, prefix_length=m)
        generator_seed = args.seed + 100 * i
        samples = generate_sequences(
            num_sequences=args.num_seq,
            length=args.seq_len,
            device=device,
            wm_config=config,
            label="watermarked",
            seed=generator_seed,
        )
        avg_ll = np.mean([row["log_likelihood"] for row in samples])
        rows.append({"m": m, "avg_log_likelihood": avg_ll})
    df = pd.DataFrame(rows)
    df.to_csv("report_data/loglikelihood_vs_m.csv", index=False)
    plt.figure(figsize=(6, 4))
    sns.lineplot(data=df, x="m", y="avg_log_likelihood", marker="o")
    plt.title("Average log-likelihood vs prefix length m")
    plt.xlabel("Prefix length m")
    plt.ylabel("Average log-likelihood (watermarked sequences)")
    plt.tight_layout()
    plt.savefig("report/figures/loglikelihood_vs_m.png", dpi=200)
    plt.close()
    return df


def sequence_to_features(seq: str) -> np.ndarray:
    idxs = [TOKEN_TO_IDX[ch] for ch in seq]
    unigrams = np.zeros(VOCAB_SIZE, dtype=np.float32)
    bigrams = np.zeros((VOCAB_SIZE, VOCAB_SIZE), dtype=np.float32)
    for idx in idxs:
        unigrams[idx] += 1.0
    for i in range(1, len(idxs)):
        bigrams[idxs[i - 1], idxs[i]] += 1.0
    if len(idxs) > 0:
        unigrams /= len(idxs)
    if len(idxs) > 1:
        bigrams /= (len(idxs) - 1)
    return np.concatenate([unigrams, bigrams.flatten()])


class SimpleClassifier(torch.nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    det_scores: np.ndarray,
    device: torch.device,
    epochs: int,
    seed: int,
) -> Dict:
    X_train, X_test, y_train, y_test, det_train, det_test = train_test_split(
        features, labels, det_scores, test_size=0.2, random_state=seed, stratify=labels
    )
    # Build validation split from training set
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=seed, stratify=y_train
    )
    train_tensor = torch.tensor(X_train, dtype=torch.float32, device=device)
    train_labels = torch.tensor(y_train, dtype=torch.float32, device=device)
    val_tensor = torch.tensor(X_val, dtype=torch.float32, device=device)
    val_labels = torch.tensor(y_val, dtype=torch.float32, device=device)
    test_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)
    test_labels = torch.tensor(y_test, dtype=torch.float32, device=device)

    model = SimpleClassifier(train_tensor.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.BCEWithLogitsLoss()
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 999)

    batch_size = 256
    progress = tqdm(range(epochs), desc="Training classifier", unit="epoch")
    for epoch in progress:
        permutation = torch.randperm(train_tensor.size(0), generator=generator, device=device)
        epoch_loss = 0.0
        for i in range(0, train_tensor.size(0), batch_size):
            idx = permutation[i : i + batch_size]
            batch_x = train_tensor[idx]
            batch_y = train_labels[idx]
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_x.size(0)
        epoch_loss /= train_tensor.size(0)
        with torch.no_grad():
            val_logits = model(val_tensor)
            val_probs = torch.sigmoid(val_logits)
            val_pred = (val_probs > 0.5).float()
            val_acc = (val_pred == val_labels).float().mean().item()
        progress.set_postfix({"train_loss": f"{epoch_loss:.4f}", "val_acc": f"{val_acc:.3f}"})

    with torch.no_grad():
        test_probs = torch.sigmoid(model(test_tensor)).cpu().numpy()
    clf_fpr, clf_tpr, _ = roc_curve(y_test, test_probs)
    clf_auc = auc(clf_fpr, clf_tpr)

    det_fpr, det_tpr, _ = roc_curve(y_test, det_test)
    det_auc = auc(det_fpr, det_tpr)

    # ROC plot
    plt.figure(figsize=(6, 5))
    plt.plot(det_fpr, det_tpr, label=f"Detector (AUC={det_auc:.3f})")
    plt.plot(clf_fpr, clf_tpr, label=f"Classifier (AUC={clf_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC: detector vs classifier")
    plt.legend()
    plt.tight_layout()
    plt.savefig("report/figures/roc_detector_vs_classifier.png", dpi=200)
    plt.close()

    metrics = {
        "classifier_auc": clf_auc,
        "detector_auc": det_auc,
        "test_size": len(y_test),
        "train_size": len(y_train),
        "val_size": len(y_val),
    }
    with open("report_data/classifier_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def optional_classifier_experiment(
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    num_sequences = 5000
    wm_config = WatermarkConfig(key=args.key, prefix_length=args.prefix_length)
    data: List[Dict] = []
    data.extend(
        generate_sequences(
            num_sequences=num_sequences,
            length=args.seq_len,
            device=device,
            wm_config=wm_config,
            label="watermarked",
            seed=args.seed + 555,
        )
    )
    data.extend(
        generate_sequences(
            num_sequences=num_sequences,
            length=args.seq_len,
            device=device,
            wm_config=wm_config,
            label="plain",
            seed=args.seed + 777,
        )
    )

    features = np.stack([sequence_to_features(row["sequence"]) for row in data])
    labels = np.array([1 if row["label"] == "watermarked" else 0 for row in data], dtype=np.float32)
    det_scores = np.array([row["detection_z"] for row in data], dtype=np.float32)
    metrics = train_classifier(
        features=features,
        labels=labels,
        det_scores=det_scores,
        device=device,
        epochs=args.classifier_epochs,
        seed=args.seed,
    )
    with open("report_data/classifier_metrics.json", "r", encoding="utf-8") as f:
        saved = json.load(f)
    saved["notes"] = "Classifier trained on 10k sequences (5k per class)."
    with open("report_data/classifier_metrics.json", "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2)
    print("Classifier vs detector metrics:", metrics)


def main() -> None:
    args = parse_args()
    ensure_dirs()
    device = select_device_name(args.device)
    print(f"Using device: {device}")

    standard_cfg = WatermarkConfig(key=args.key, prefix_length=args.prefix_length)
    alternate_cfg = WatermarkConfig(key=args.key, prefix_length=args.prefix_length, alternate=True)
    warmup_cfg = WatermarkConfig(key=args.key, prefix_length=args.prefix_length, plain_warmup=20)

    df_standard = run_variant("standard", standard_cfg, args, device)
    df_alternate = run_variant("alternate_every_other", alternate_cfg, args, device)
    df_warmup = run_variant("warmup20_then_watermark", warmup_cfg, args, device)

    all_results = pd.concat([df_standard, df_alternate, df_warmup], ignore_index=True)
    all_results.to_csv("report_data/sequence_metrics.csv", index=False)

    plot_distribution(
        all_results,
        variant="standard",
        metric="log_likelihood",
        xlabel="Log-likelihood under base Markov model",
        title="Plain vs watermarked (standard) log-likelihood",
        output_path=Path("report/figures/loglik_standard.png"),
    )
    plot_distribution(
        all_results,
        variant="standard",
        metric="detection_z",
        xlabel="Detection z-score",
        title="Plain vs watermarked (standard) detection score",
        output_path=Path("report/figures/detection_standard.png"),
    )

    plot_distribution(
        all_results,
        variant="alternate_every_other",
        metric="log_likelihood",
        xlabel="Log-likelihood",
        title="Alternate watermarking: log-likelihood",
        output_path=Path("report/figures/loglik_alternate.png"),
    )
    plot_distribution(
        all_results,
        variant="alternate_every_other",
        metric="detection_z",
        xlabel="Detection z-score",
        title="Alternate watermarking: detection scores",
        output_path=Path("report/figures/detection_alternate.png"),
    )

    plot_distribution(
        all_results,
        variant="warmup20_then_watermark",
        metric="log_likelihood",
        xlabel="Log-likelihood",
        title="Warmup 20 tokens then watermark: log-likelihood",
        output_path=Path("report/figures/loglik_warmup.png"),
    )
    plot_distribution(
        all_results,
        variant="warmup20_then_watermark",
        metric="detection_z",
        xlabel="Detection z-score",
        title="Warmup 20 tokens then watermark: detection scores",
        output_path=Path("report/figures/detection_warmup.png"),
    )

    sweep_m_values([2, 4, 6, 8, 10], args, device)

    if not args.skip_classifier:
        optional_classifier_experiment(args, device)

    print("Experiment run complete. Artifacts saved to report_data/ and report/figures/.")


if __name__ == "__main__":
    main()
