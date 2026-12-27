"""Compare easy, semi-hard and hard mining under identical conditions.

    python -m src.compare_mining --epochs 3
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src import config as C
from src.dataset import augment, load_split, pk_loader
from src.loss import triplet_loss
from src.mining import STRATEGIES, mine_triplets
from src.model import FaceEmbeddingNet
from src.train import DEVICE, Validator, autocast


def run(strategy, epochs, data, validator):
    torch.manual_seed(C.SEED)
    model = FaceEmbeddingNet().to(DEVICE).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = pk_loader(*data)
    rows = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses, count = [], 0
        for images, labels in loader:
            x = augment(images.to(DEVICE)).to(memory_format=torch.channels_last)
            with autocast():
                embeddings = model(x)
            a, p, n = mine_triplets(embeddings, labels.to(DEVICE), strategy)
            if len(a) == 0:
                continue
            loss = triplet_loss(embeddings[a], embeddings[p], embeddings[n])
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            losses.append(loss.item()); count += len(a)
        metrics = validator(model)
        rows.append({"strategy": strategy, "epoch": epoch, "mined_loss": float(np.mean(losses)),
                     "triplets": count, "val_loss": metrics["val_loss"], "val_auc": metrics["val_auc"]})
        print(f"{strategy:9s} epoch {epoch}: loss {rows[-1]['mined_loss']:.4f} val AUC {metrics['val_auc']:.4f}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--only", choices=STRATEGIES, help="run a single strategy")
    args = parser.parse_args()
    train_images, train_labels, _ = load_split("train")
    val_images, val_labels, _ = load_split("val")
    validator = Validator(train_images, train_labels, val_images, val_labels)
    path = C.RESULTS_DIR / "mining_comparison.csv"
    rows = []
    if args.only and path.exists():
        rows = [r for r in csv.DictReader(path.open()) if r["strategy"] != args.only]
    for strategy in ([args.only] if args.only else STRATEGIES):
        rows += run(strategy, args.epochs, (train_images, train_labels), validator)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, key, title in zip(axes, ("mined_loss", "val_auc"), ("Loss on mined triplets", "Validation ROC-AUC")):
        for strategy in STRATEGIES:
            part = [r for r in rows if r["strategy"] == strategy]
            if part:
                axis.plot([int(r["epoch"]) for r in part], [float(r[key]) for r in part], marker="o", label=strategy)
        axis.set_title(title); axis.set_xlabel("Epoch"); axis.grid(alpha=.3); axis.legend()
    figure.tight_layout(); figure.savefig(C.RESULTS_DIR / "mining_comparison.png", dpi=150)


if __name__ == "__main__":
    main()
