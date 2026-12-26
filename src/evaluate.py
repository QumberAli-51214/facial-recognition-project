
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src.config import (
    MODEL_DIR,
    IMAGE_SIZE,
    EMBEDDING_SIZE,
)
from src.dataset import LFWTripletDataset
from src.model import FaceEmbeddingNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = MODEL_DIR / "best_model.pth"


def extract_embeddings(model, dataset):
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )

    all_embeddings = []
    all_labels = []

    model.eval()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            embeddings = model(images)

            all_embeddings.append(embeddings.cpu().numpy())
            all_labels.append(labels.numpy())

    return (
        np.concatenate(all_embeddings),
        np.concatenate(all_labels),
    )


def verification_pairs(embeddings, labels):
    distances = np.linalg.norm(
        embeddings[:, None, :] - embeddings[None, :, :],
        axis=2,
    )

    upper = np.triu_indices(len(labels), k=1)

    pair_distances = distances[upper]
    same_person = (labels[upper[0]] == labels[upper[1]]).astype(int)

    return pair_distances, same_person


def calibrate_verification_threshold(distances, same_person):
    scores = -distances

    fpr, tpr, thresholds = roc_curve(same_person, scores)

    valid = np.isfinite(thresholds)

    fpr = fpr[valid]
    tpr = tpr[valid]
    thresholds = thresholds[valid]

    best_index = np.argmax(tpr - fpr)

    return float(-thresholds[best_index])


def identification_gallery_probe(embeddings, labels, seed=42):
    rng = np.random.default_rng(seed)

    identities = np.unique(labels)

    # Only identities with at least two images can have
    # both gallery and probe images.
    eligible = [
        identity
        for identity in identities
        if np.sum(labels == identity) >= 2
    ]

    if len(eligible) < 2:
        raise ValueError(
            "Not enough identities with at least two images "
            "for identification evaluation."
        )

    rng.shuffle(eligible)

    known_count = max(1, int(round(len(eligible) * 0.75)))
    known_count = min(known_count, len(eligible) - 1)

    known_identities = eligible[:known_count]
    unknown_identities = eligible[known_count:]

    gallery_embeddings = []
    gallery_labels = []

    query_embeddings = []
    query_labels = []
    query_is_known = []

    # Known identities: divide images into gallery and probes.
    for identity in known_identities:
        indices = np.where(labels == identity)[0]
        rng.shuffle(indices)

        gallery_count = max(1, len(indices) // 2)

        gallery_indices = indices[:gallery_count]
        probe_indices = indices[gallery_count:]

        gallery_embeddings.extend(embeddings[gallery_indices])
        gallery_labels.extend([identity] * len(gallery_indices))

        query_embeddings.extend(embeddings[probe_indices])
        query_labels.extend([identity] * len(probe_indices))
        query_is_known.extend([True] * len(probe_indices))

    # Unknown identities: never add them to the gallery.
    for identity in unknown_identities:
        indices = np.where(labels == identity)[0]

        query_embeddings.extend(embeddings[indices])
        query_labels.extend([identity] * len(indices))
        query_is_known.extend([False] * len(indices))

    gallery_embeddings = np.asarray(gallery_embeddings)
    gallery_labels = np.asarray(gallery_labels)

    query_embeddings = np.asarray(query_embeddings)
    query_labels = np.asarray(query_labels)
    query_is_known = np.asarray(query_is_known)

    distance_matrix = np.linalg.norm(
        query_embeddings[:, None, :] -
        gallery_embeddings[None, :, :],
        axis=2,
    )

    nearest_indices = np.argmin(distance_matrix, axis=1)

    nearest_distances = distance_matrix[
        np.arange(len(query_embeddings)),
        nearest_indices,
    ]

    nearest_labels = gallery_labels[nearest_indices]

    return (
        nearest_distances,
        nearest_labels,
        query_labels,
        query_is_known,
        len(known_identities),
        len(unknown_identities),
    )


def calibrate_identification_threshold(distances, is_known):
    scores = -distances

    fpr, tpr, thresholds = roc_curve(is_known.astype(int), scores)

    valid = np.isfinite(thresholds)

    fpr = fpr[valid]
    tpr = tpr[valid]
    thresholds = thresholds[valid]

    best_index = np.argmax(tpr - fpr)

    return float(-thresholds[best_index])


def evaluate_identification(
    distances,
    predicted_labels,
    true_labels,
    is_known,
    threshold,
):
    # -1 means Unknown.
    predictions = np.where(
        distances <= threshold,
        predicted_labels,
        -1,
    )

    expected = np.where(is_known, true_labels, -1)

    overall_accuracy = accuracy_score(expected, predictions)

    known_mask = is_known
    unknown_mask = ~is_known

    known_accuracy = (
        np.mean(predictions[known_mask] == true_labels[known_mask])
        if np.any(known_mask)
        else 0.0
    )

    unknown_rejection = (
        np.mean(predictions[unknown_mask] == -1)
        if np.any(unknown_mask)
        else 0.0
    )

    print("\n========== FACE IDENTIFICATION ==========")
    print(f"Identification threshold: {threshold:.4f}")
    print(f"Known query accuracy: {known_accuracy * 100:.2f}%")
    print(f"Unknown rejection rate: {unknown_rejection * 100:.2f}%")
    print(f"Overall identification accuracy: {overall_accuracy * 100:.2f}%")


def main():
    print("Device:", DEVICE)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = FaceEmbeddingNet(
        embedding_size=EMBEDDING_SIZE
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded checkpoint:", CHECKPOINT_PATH)
    print("Best epoch:", checkpoint.get("epoch", "Unknown"))

    # Load validation and test data.
    val_dataset = LFWTripletDataset(
        split="val",
        image_size=IMAGE_SIZE,
        augment=False,
    )

    test_dataset = LFWTripletDataset(
        split="test",
        image_size=IMAGE_SIZE,
        augment=False,
    )

    print("\nExtracting validation embeddings...")
    val_embeddings, val_labels = extract_embeddings(
        model, val_dataset
    )

    print("Extracting test embeddings...")
    test_embeddings, test_labels = extract_embeddings(
        model, test_dataset
    )

    print("\nTest embedding shape:", test_embeddings.shape)
    print("Test identities:", len(np.unique(test_labels)))

    # ---------------- VERIFICATION ----------------

    val_distances, val_same = verification_pairs(
        val_embeddings, val_labels
    )

    test_distances, test_same = verification_pairs(
        test_embeddings, test_labels
    )

    saved_threshold = checkpoint.get("threshold")

    if saved_threshold is not None:
        verification_threshold = float(saved_threshold)
    else:
        verification_threshold = calibrate_verification_threshold(
            val_distances, val_same
        )

    test_auc = roc_auc_score(
        test_same,
        -test_distances,
    )

    test_predictions = (
        test_distances <= verification_threshold
    ).astype(int)

    print("\n========== FACE VERIFICATION ==========")
    print("Test pairs:", len(test_same))
    print(f"Verification threshold: {verification_threshold:.4f}")
    print(f"Test accuracy: {accuracy_score(test_same, test_predictions) * 100:.2f}%")
    print(f"Test AUC: {test_auc:.4f}")
    print(f"Precision: {precision_score(test_same, test_predictions, zero_division=0):.4f}")
    print(f"Recall: {recall_score(test_same, test_predictions, zero_division=0):.4f}")
    print(f"F1 score: {f1_score(test_same, test_predictions, zero_division=0):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(test_same, test_predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            test_same,
            test_predictions,
            target_names=["Different Person", "Same Person"],
            zero_division=0,
        )
    )

    # ---------------- IDENTIFICATION ----------------

    print("\nCalibrating identification threshold on validation data...")

    (
        val_id_distances,
        _,
        _,
        val_is_known,
        val_known_count,
        val_unknown_count,
    ) = identification_gallery_probe(
        val_embeddings,
        val_labels,
        seed=42,
    )

    identification_threshold = calibrate_identification_threshold(
        val_id_distances,
        val_is_known,
    )

    print(
        f"Validation gallery identities: {val_known_count}"
    )
    print(
        f"Validation unknown identities: {val_unknown_count}"
    )

    (
        test_id_distances,
        test_nearest_labels,
        test_query_labels,
        test_is_known,
        test_known_count,
        test_unknown_count,
    ) = identification_gallery_probe(
        test_embeddings,
        test_labels,
        seed=42,
    )

    print(f"Test gallery identities: {test_known_count}")
    print(f"Test unknown identities: {test_unknown_count}")

    evaluate_identification(
        test_id_distances,
        test_nearest_labels,
        test_query_labels,
        test_is_known,
        identification_threshold,
    )


if __name__ == "__main__":
    main()
