import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

from src.config import (
    EMBEDDING_SIZE,
    IMAGE_SIZE,
    LEARNING_RATE,
    MODEL_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    TRIPLET_MARGIN,
)
from src.dataset import create_train_loader, create_validation_loader
from src.loss import triplet_loss
from src.model import FaceEmbeddingNet
from src.utils import set_seed

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

EPOCHS = 30
PATIENCE = 7
MIN_DELTA = 0.001

MARGIN = TRIPLET_MARGIN
MINING_STRATEGY = "semi-hard"
LR = LEARNING_RATE

WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# VALIDATION METRICS
# --------------------------------------------------

def calculate_validation_metrics(model, loader):
    model.eval()

    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            embeddings = model(images)

            all_embeddings.append(embeddings.cpu())
            all_labels.extend(labels.numpy().tolist())

    embeddings = torch.cat(all_embeddings, dim=0)
    labels = np.asarray(all_labels)

    # Pairwise Euclidean distances.
    distances = torch.cdist(
        embeddings,
        embeddings,
        p=2
    ).numpy()

    # Upper triangle only; exclude self-pairs.
    upper_indices = np.triu_indices(
        len(labels),
        k=1
    )

    pair_distances = distances[upper_indices]

    pair_labels = (
        labels[upper_indices[0]] ==
        labels[upper_indices[1]]
    ).astype(np.int32)

    if len(np.unique(pair_labels)) < 2:
        raise ValueError(
            "Validation data must contain both positive and negative pairs."
        )

    # Smaller distance means more likely to be same identity.
    auc = roc_auc_score(
        pair_labels,
        -pair_distances
    )

    fpr, tpr, thresholds = roc_curve(
        pair_labels,
        -pair_distances
    )

    # Youden's J = sensitivity - false positive rate.
    valid = np.isfinite(thresholds)

    if not np.any(valid):
        raise ValueError("Could not calculate a finite threshold.")

    j_scores = tpr[valid] - fpr[valid]
    valid_thresholds = thresholds[valid]

    best_index = np.argmax(j_scores)

    # Convert similarity threshold back to distance threshold.
    distance_threshold = -float(
        valid_thresholds[best_index]
    )

    return {
        "auc": float(auc),
        "threshold": distance_threshold,
        "embeddings": embeddings,
        "labels": labels
    }


# --------------------------------------------------
# MAIN TRAINING
# --------------------------------------------------

def main():
    set_seed(RANDOM_SEED)

    print("=" * 60)
    print("FACE RECOGNITION MODEL TRAINING")
    print("=" * 60)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_loader = create_train_loader()
    val_loader = create_validation_loader()

    model = FaceEmbeddingNet(
        embedding_size=EMBEDDING_SIZE
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    best_auc = -1.0
    best_val_loss = float("inf")
    patience_counter = 0

    history = []

    checkpoint_path = MODEL_DIR / "best_model.pth"

    # --------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        model.train()

        running_loss = 0.0
        total_batches = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{EPOCHS}"
        )

        for images, labels in progress:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            embeddings = model(images)

            loss = triplet_loss(
                embeddings,
                labels,
                margin=MARGIN,
                strategy=MINING_STRATEGY
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP
            )

            optimizer.step()

            running_loss += loss.item()
            total_batches += 1

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        train_loss = running_loss / max(total_batches, 1)

        # --------------------------------------------------
        # VALIDATION
        # --------------------------------------------------

        metrics = calculate_validation_metrics(
            model,
            val_loader
        )

        val_auc = metrics["auc"]
        val_threshold = metrics["threshold"]

        # Use the entire validation embedding set for a
        # consistent validation triplet-loss measurement.
        model.eval()

        with torch.no_grad():
            val_embeddings = metrics["embeddings"].to(DEVICE)
            val_labels = torch.as_tensor(
                metrics["labels"],
                dtype=torch.long,
                device=DEVICE
            )

            val_loss = triplet_loss(
                val_embeddings,
                val_labels,
                margin=MARGIN,
                strategy=MINING_STRATEGY
            ).item()

        scheduler.step(val_auc)

        current_lr = optimizer.param_groups[0]["lr"]

        print("\n" + "-" * 60)
        print(f"Epoch: {epoch}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation AUC: {val_auc:.4f}")
        print(f"Validation Threshold: {val_threshold:.4f}")
        print(f"Learning Rate: {current_lr:.7f}")
        print("-" * 60)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_auc": val_auc,
            "val_threshold": val_threshold,
            "learning_rate": current_lr
        })

        # --------------------------------------------------
        # CHECKPOINT SELECTION BY VALIDATION AUC
        # --------------------------------------------------

        improved = val_auc > best_auc + MIN_DELTA

        if improved:
            best_auc = val_auc
            best_val_loss = val_loss
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_auc": val_auc,
                    "threshold": val_threshold,
                    "embedding_size": EMBEDDING_SIZE,
                    "image_size": IMAGE_SIZE,
                    "margin": MARGIN,
                    "mining_strategy": MINING_STRATEGY
                },
                checkpoint_path
            )

            print(
                f"Saved new best model: "
                f"validation AUC={best_auc:.4f}"
            )

        else:
            patience_counter += 1

            print(
                f"No validation AUC improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        if patience_counter >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    # --------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------

    history_df = pd.DataFrame(history)

    history_path = RESULTS_DIR / "training_history.csv"
    history_df.to_csv(history_path, index=False)

    # --------------------------------------------------
    # SAVE CONFIG
    # --------------------------------------------------

    config = {
        "image_size": IMAGE_SIZE,
        "embedding_size": EMBEDDING_SIZE,
        "learning_rate": LR,
        "triplet_margin": MARGIN,
        "mining_strategy": MINING_STRATEGY,
        "epochs_requested": EPOCHS,
        "early_stopping_patience": PATIENCE,
        "weight_decay": WEIGHT_DECAY,
        "best_validation_auc": best_auc,
        "best_validation_loss": best_val_loss,
        "device": str(DEVICE)
    }

    config_path = MODEL_DIR / "config.json"

    with open(config_path, "w") as file:
        json.dump(config, file, indent=4)

    # --------------------------------------------------
    # PLOT TRAINING HISTORY
    # --------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Triplet Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "training_loss.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(10, 5))

    plt.plot(
        history_df["epoch"],
        history_df["val_auc"],
        label="Validation ROC-AUC"
    )

    plt.xlabel("Epoch")
    plt.ylabel("ROC-AUC")
    plt.title("Validation ROC-AUC")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "validation_auc.png",
        dpi=200
    )

    plt.close()

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    print("Best validation AUC:", round(best_auc, 4))
    print("Best validation loss:", round(best_val_loss, 4))
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)
    print("Config:", config_path)


if __name__ == "__main__":
    main()