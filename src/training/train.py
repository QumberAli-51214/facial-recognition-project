import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.triplet_dataset import LFWTripletDataset
from models.facenet import FaceNet
from models.triplet_loss import TripletLoss
from training.config import (
    MANIFEST_PATH,
    RESULTS_DIR,
    MODEL_DIR,
    IMAGE_SIZE,
    EMBEDDING_SIZE,
    MARGIN,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    SEED
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    total_loss = 0.0
    total_samples = 0

    for anchor, positive, negative in loader:
        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            anchor_embedding = model(anchor)
            positive_embedding = model(positive)
            negative_embedding = model(negative)

            loss = criterion(
                anchor_embedding,
                positive_embedding,
                negative_embedding
            )

            if training:
                loss.backward()
                optimizer.step()

        batch_size = anchor.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def main():
    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    train_dataset = LFWTripletDataset(
        MANIFEST_PATH,
        split="train",
        image_size=IMAGE_SIZE
    )

    validation_dataset = LFWTripletDataset(
        MANIFEST_PATH,
        split="validation",
        image_size=IMAGE_SIZE
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = FaceNet(
        embedding_size=EMBEDDING_SIZE
    ).to(device)

    criterion = TripletLoss(margin=MARGIN)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    history = {
        "train_loss": [],
        "validation_loss": []
    }

    best_validation_loss = float("inf")

    for epoch in range(EPOCHS):
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            training=True
        )

        validation_loss = run_epoch(
            model,
            validation_loader,
            criterion,
            None,
            device,
            training=False
        )

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "embedding_size": EMBEDDING_SIZE,
                    "image_size": IMAGE_SIZE,
                    "margin": MARGIN,
                    "best_validation_loss": best_validation_loss
                },
                MODEL_DIR / "best_model.pth"
            )

    with open(RESULTS_DIR / "training_history.json", "w") as file:
        json.dump(history, file, indent=4)

    print("Training completed.")
    print("Best validation loss:", best_validation_loss)
    print("Model saved:", MODEL_DIR / "best_model.pth")


if __name__ == "__main__":
    main()
