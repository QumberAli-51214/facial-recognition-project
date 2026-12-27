"""Train the Siamese network with triplet loss.

Stage 1 (warm-up): a temporary margin-softmax head on the TRAIN identities gives
the network a good starting point (LFW is tiny compared with FaceNet's 200M
images). The head is thrown away.
Stage 2: FaceNet-style triplet loss with online semi-hard mining.

    python -m src.train                      # full training
    python -m src.train --warmup-epochs 0    # pure triplet training
    python -m src.train --resume             # continue an interrupted run
"""
import argparse
import csv
import json
import math
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

from src import config as C
from src.dataset import FaceDataset, TripletDataset, augment, load_split, pk_loader
from src.loss import triplet_loss
from src.mining import mine_triplets
from src.model import FaceEmbeddingNet, embed
from src.preprocess import to_tensor

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast():
    supported = DEVICE.type == "cpu" or torch.cuda.is_bf16_supported()
    return torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=supported)


class CosineHead(torch.nn.Module):
    """Temporary classification head (large-margin cosine) used only for warm-up."""

    def __init__(self, classes, scale=24.0, margin=0.25):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(classes, C.EMBEDDING_SIZE))
        self.scale, self.margin = scale, margin

    def forward(self, embeddings, labels):
        cosine = embeddings @ F.normalize(self.weight, dim=1).t()
        cosine = cosine - self.margin * F.one_hot(labels, len(self.weight))
        return F.cross_entropy(self.scale * cosine, labels)


def balanced_pairs(labels, count=3000, seed=C.SEED):
    """Equal numbers of same-person and different-person pairs (LFW protocol style)."""
    rng = np.random.default_rng(seed)
    i, j = np.triu_indices(len(labels), 1)
    same = labels[i] == labels[j]
    positive, negative = np.flatnonzero(same), np.flatnonzero(~same)
    count = min(count, len(positive))
    chosen = np.concatenate([rng.choice(positive, count, replace=False), rng.choice(negative, count, replace=False)])
    return i[chosen], j[chosen], same[chosen].astype(int)


class Validator:
    def __init__(self, train_images, train_labels, val_images, val_labels):
        self.val_tensor = to_tensor(val_images)
        self.pairs = balanced_pairs(val_labels)
        self.triplets = {name: self._fixed_triplets(images, labels) for name, images, labels in
                         (("train", train_images, train_labels), ("val", val_images, val_labels))}

    @staticmethod
    def _fixed_triplets(images, labels, count=600):
        dataset = TripletDataset(images, labels, length=count, seed=C.SEED)
        parts = list(zip(*[dataset[i] for i in range(count)]))
        return [to_tensor(torch.stack(part).permute(0, 2, 3, 1).numpy()) for part in parts]

    def __call__(self, model):
        model.eval()
        result = {}
        with torch.inference_mode():
            for name, (a, p, n) in self.triplets.items():
                result[f"{name}_loss"] = triplet_loss(model(a.to(DEVICE)), model(p.to(DEVICE)),
                                                      model(n.to(DEVICE))).item()
        vectors = embed(model, self.val_tensor)
        i, j, same = self.pairs
        distance = np.linalg.norm(vectors[i] - vectors[j], axis=1)
        result["val_auc"] = roc_auc_score(same, -distance)
        fpr, tpr, thresholds = roc_curve(same, -distance)
        best = np.argmax((tpr + 1 - fpr) / 2)
        result["val_accuracy"] = float((tpr[best] + 1 - fpr[best]) / 2)
        result["threshold"] = float(-thresholds[best])
        return result


def save_model(model, extra):
    C.MODEL_DIR.mkdir(exist_ok=True)
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"model_state_dict": state, "embedding_size": C.EMBEDDING_SIZE, "width": C.WIDTH,
                "image_size": C.IMAGE_SIZE, **extra}, C.MODEL_PATH)


def plot_history(history):
    epochs = [h["step"] for h in history]
    boundary = sum(h["stage"] == "warmup" for h in history)
    for filename, series, ylabel in (
            ("training_loss.png", (("train_loss", "Train triplet loss"), ("val_loss", "Validation triplet loss")), "Triplet loss"),
            ("validation_metrics.png", (("val_auc", "Validation ROC-AUC"), ("val_accuracy", "Validation accuracy")), "Score")):
        plt.figure(figsize=(9, 4.8))
        for key, label in series:
            plt.plot(epochs, [h[key] for h in history], label=label)
        if 0 < boundary < len(history):
            plt.axvline(boundary + 0.5, color="grey", ls="--", label="Triplet fine-tuning starts")
        plt.xlabel("Epoch"); plt.ylabel(ylabel); plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
        plt.savefig(C.RESULTS_DIR / filename, dpi=150); plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup-epochs", type=int, default=36)
    parser.add_argument("--triplet-epochs", type=int, default=24)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--time-limit", type=float, default=0, help="stop safely after N seconds")
    args = parser.parse_args()
    started = time.time()
    torch.manual_seed(C.SEED); np.random.seed(C.SEED); random.seed(C.SEED)

    train_images, train_labels, _ = load_split("train")
    val_images, val_labels, _ = load_split("val")
    classes = int(train_labels.max()) + 1
    print(f"Device {DEVICE} | train {len(train_labels)} images / {classes} people | val {len(val_labels)} images")

    model = FaceEmbeddingNet().to(DEVICE).to(memory_format=torch.channels_last)
    head = CosineHead(classes).to(DEVICE)
    validator = Validator(train_images, train_labels, val_images, val_labels)
    face_data = FaceDataset(train_images, train_labels)
    triplet_batches = pk_loader(train_images, train_labels)
    total = args.warmup_epochs + args.triplet_epochs

    C.RUNS_DIR.mkdir(exist_ok=True)
    state_file = C.RUNS_DIR / "state.pt"
    history, best_score, start_epoch, optimizer, saved = [], -1.0, 0, None, None
    if args.resume and state_file.exists():
        saved = torch.load(state_file, weights_only=False)
        model.load_state_dict(saved["model"]); head.load_state_dict(saved["head"])
        history, best_score, start_epoch = saved["history"], saved["best"], saved["epoch"]

    for epoch in range(start_epoch, total):
        stage = "warmup" if epoch < args.warmup_epochs else "triplet"
        if optimizer is None or epoch == args.warmup_epochs:
            if stage == "warmup":
                optimizer = torch.optim.SGD(list(model.parameters()) + list(head.parameters()), lr=0.1,
                                            momentum=0.9, weight_decay=5e-4, nesterov=True)
            else:
                if args.warmup_epochs and C.MODEL_PATH.exists():     # start from best warm-up weights
                    checkpoint = torch.load(C.MODEL_PATH, map_location=DEVICE, weights_only=True)
                    if epoch == args.warmup_epochs:
                        model.load_state_dict(checkpoint["model_state_dict"])
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4 if args.warmup_epochs else 1e-3,
                                              weight_decay=1e-4)
            if saved and saved["stage"] == stage:
                optimizer.load_state_dict(saved["optimizer"])

        # cosine learning-rate schedule inside each stage
        if stage == "warmup":
            progress = epoch / args.warmup_epochs
            rate = 0.1 * min(1.0, (epoch + 1) / 5) * 0.5 * (1 + math.cos(math.pi * progress))
        else:
            progress = (epoch - args.warmup_epochs) / args.triplet_epochs
            rate = (1e-4 if args.warmup_epochs else 1e-3) * 0.5 * (1 + math.cos(math.pi * progress * 0.9))
        for group in optimizer.param_groups:
            group["lr"] = rate

        model.train()
        losses, active = [], 0
        if stage == "warmup":
            order = torch.randperm(len(face_data))
            batches = (face_data[order[i:i + 128]] for i in range(0, len(order) - 127, 128))
        else:
            batches = iter(triplet_batches)
        for images, labels in batches:
            labels = labels.to(DEVICE)
            x = augment(images.to(DEVICE)).to(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                embeddings = model(x)
            if stage == "warmup":
                loss = head(embeddings, labels)
            else:
                a, p, n = mine_triplets(embeddings, labels, "semi-hard")
                if len(a) == 0:
                    continue
                active += len(a)
                loss = triplet_loss(embeddings[a], embeddings[p], embeddings[n])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(loss.item())

        metrics = validator(model)
        row = {"step": epoch + 1, "stage": stage, "optimised_loss": float(np.mean(losses)),
               "semi_hard_triplets": active, "lr": rate, **metrics}
        history.append(row)
        score = metrics["val_auc"] + metrics["val_accuracy"]
        if score > best_score:
            best_score = score
            save_model(model, {"threshold": metrics["threshold"], "epoch": epoch + 1, "stage": stage})
        print(f"epoch {epoch + 1:3d}/{total} {stage:7s} loss {row['optimised_loss']:.4f} "
              f"triplet train/val {metrics['train_loss']:.4f}/{metrics['val_loss']:.4f} "
              f"AUC {metrics['val_auc']:.4f} acc {metrics['val_accuracy']:.4f}", flush=True)

        torch.save({"model": model.state_dict(), "head": head.state_dict(), "optimizer": optimizer.state_dict(),
                    "history": history, "best": best_score, "epoch": epoch + 1, "stage": stage}, state_file)
        if args.time_limit and time.time() - started > args.time_limit:
            print("Time limit reached; continue with --resume")
            return

    with (C.RESULTS_DIR / "training_history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader(); writer.writerows(history)
    plot_history(history)
    best = torch.load(C.MODEL_PATH, map_location="cpu", weights_only=True)
    C.CONFIG_PATH.write_text(json.dumps({
        "embedding_size": C.EMBEDDING_SIZE, "image_size": C.IMAGE_SIZE, "crop_size": C.CROP_SIZE,
        "crop_scale": C.CROP_SCALE, "width": C.WIDTH, "margin": C.MARGIN,
        "normalisation": "pixel / 127.5 - 1", "mining": "semi-hard",
        "warmup_epochs": args.warmup_epochs, "triplet_epochs": args.triplet_epochs,
        "best_epoch": best["epoch"], "verification_threshold": best["threshold"],
        "identification_method": "nearest", "identification_threshold": best["threshold"],
    }, indent=2))
    print("Training finished. Now run:  python test.py")


if __name__ == "__main__":
    main()
