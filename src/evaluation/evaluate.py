import json
import sys
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from models.facenet import FaceNet

MANIFEST_PATH = ROOT / "results" / "part_a" / "splits" / "image_manifest.csv"
CHECKPOINT_PATH = ROOT / "saved_model" / "best_model.pth"
RESULTS_DIR = ROOT / "results" / "part_c"

IMAGE_SIZE = 160
BATCH_SIZE = 32
SEED = 42

class LFWEvaluationDataset(Dataset):
    def __init__(self, manifest_path, split):
        manifest = pd.read_csv(manifest_path)
        self.data = manifest[manifest["split"] == split].reset_index(drop=True)
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = ROOT / row["image_path"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image, row["identity"], row["image_path"]

def load_model(device):
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model = FaceNet(
        embedding_size=checkpoint["embedding_size"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint

def extract_embeddings(model, loader, device):
    embeddings = []
    identities = []
    image_paths = []

    with torch.no_grad():
        for images, labels, paths in loader:
            images = images.to(device)
            outputs = model(images)

            embeddings.append(outputs.cpu().numpy())
            identities.extend(labels)
            image_paths.extend(paths)

    return (
        np.concatenate(embeddings),
        np.array(identities),
        np.array(image_paths)
    )

def create_pairs(embeddings, identities):
    similarities = embeddings @ embeddings.T
    distances = 1.0 - similarities

    upper_indices = np.triu_indices(len(identities), k=1)

    pair_distances = distances[upper_indices]
    pair_labels = (
        identities[upper_indices[0]] ==
        identities[upper_indices[1]]
    ).astype(int)

    return pair_distances, pair_labels

def calculate_metrics(distances, labels, threshold):
    predictions = (distances <= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(labels, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(labels, -distances)),
        "pr_auc": float(
            average_precision_score(labels, -distances)
        )
    }

def find_threshold(distances, labels):
    thresholds = np.unique(distances)

    best_threshold = None
    best_score = -1

    for threshold in thresholds:
        predictions = (distances <= threshold).astype(int)

        score = balanced_accuracy_score(labels, predictions)

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return float(best_threshold)

def evaluate_split(model, split, device):
    dataset = LFWEvaluationDataset(MANIFEST_PATH, split)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    embeddings, identities, paths = extract_embeddings(
        model,
        loader,
        device
    )

    distances, labels = create_pairs(embeddings, identities)

    return {
        "embeddings": embeddings,
        "identities": identities,
        "image_paths": paths,
        "distances": distances,
        "labels": labels
    }

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model, checkpoint = load_model(device)

    print("Loaded checkpoint from epoch:", checkpoint["epoch"])

    validation = evaluate_split(model, "validation", device)
    test = evaluate_split(model, "test", device)

    threshold = find_threshold(
        validation["distances"],
        validation["labels"]
    )

    validation_metrics = calculate_metrics(
        validation["distances"],
        validation["labels"],
        threshold
    )

    test_metrics = calculate_metrics(
        test["distances"],
        test["labels"],
        threshold
    )

    results = {
        "checkpoint_epoch": checkpoint["epoch"],
        "embedding_size": checkpoint["embedding_size"],
        "image_size": checkpoint["image_size"],
        "margin": checkpoint["margin"],
        "mining_strategy": checkpoint["mining_strategy"],
        "threshold": threshold,
        "validation": {
            "images": len(validation["identities"]),
            "pairs": len(validation["labels"]),
            "genuine_pairs": int(validation["labels"].sum()),
            "impostor_pairs": int(
                len(validation["labels"]) - validation["labels"].sum()
            ),
            **validation_metrics
        },
        "test": {
            "images": len(test["identities"]),
            "pairs": len(test["labels"]),
            "genuine_pairs": int(test["labels"].sum()),
            "impostor_pairs": int(
                len(test["labels"]) - test["labels"].sum()
            ),
            **test_metrics
        }
    }

    with open(
        RESULTS_DIR / "evaluation_metrics.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    np.savez_compressed(
        RESULTS_DIR / "evaluation_embeddings.npz",
        validation_embeddings=validation["embeddings"],
        validation_identities=validation["identities"],
        test_embeddings=test["embeddings"],
        test_identities=test["identities"],
        test_image_paths=test["image_paths"]
    )

    print("\nThreshold:", threshold)
    print("\nValidation:")
    for key, value in validation_metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nTest:")
    for key, value in test_metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nResults saved to:", RESULTS_DIR)

if __name__ == "__main__":
    main()