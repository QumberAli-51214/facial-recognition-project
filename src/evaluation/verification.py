import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "part_c"
PLOT_DIR = RESULTS_DIR / "plots"

def calculate_eer(labels, distances):
    fpr, tpr, thresholds = roc_curve(labels, -distances)
    fnr = 1 - tpr

    index = np.nanargmin(np.abs(fpr - fnr))

    eer = (fpr[index] + fnr[index]) / 2
    threshold = -thresholds[index]

    return float(eer), float(threshold), fpr, tpr

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(
        RESULTS_DIR / "evaluation_embeddings.npz"
    )

    embeddings = data["test_embeddings"]
    identities = data["test_identities"]

    similarities = embeddings @ embeddings.T
    distances = 1 - similarities

    upper = np.triu_indices(len(identities), k=1)

    pair_distances = distances[upper]
    labels = (
        identities[upper[0]] == identities[upper[1]]
    ).astype(int)

    fpr, tpr, thresholds = roc_curve(
        labels,
        -pair_distances
    )

    auc = roc_auc_score(labels, -pair_distances)
    pr_precision, pr_recall, _ = precision_recall_curve(
        labels,
        -pair_distances
    )

    pr_auc = average_precision_score(
        labels,
        -pair_distances
    )

    eer, eer_threshold, _, _ = calculate_eer(
        labels,
        pair_distances
    )

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Test ROC Curve")
    plt.legend()
    plt.grid()
    plt.savefig(PLOT_DIR / "test_roc_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(pr_recall, pr_precision, label=f"PR-AUC = {pr_auc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Test Precision-Recall Curve")
    plt.legend()
    plt.grid()
    plt.savefig(PLOT_DIR / "test_precision_recall_curve.png", dpi=300)
    plt.close()

    metrics = {
        "roc_auc": float(auc),
        "pr_auc": float(pr_auc),
        "eer": eer,
        "eer_threshold": eer_threshold,
        "total_pairs": int(len(labels)),
        "genuine_pairs": int(labels.sum()),
        "impostor_pairs": int(len(labels) - labels.sum())
    }

    with open(
        RESULTS_DIR / "verification_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    print(json.dumps(metrics, indent=4))

if __name__ == "__main__":
    main()