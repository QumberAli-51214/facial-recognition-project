import json
import numpy as np

from pathlib import Path
from collections import defaultdict
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "part_c"

def build_gallery(embeddings, identities):
    grouped = defaultdict(list)

    for embedding, identity in zip(embeddings, identities):
        grouped[str(identity)].append(embedding)

    gallery = {}
    queries = []

    for identity, vectors in grouped.items():
        vectors = np.array(vectors)

        gallery[identity] = vectors[0]

        for vector in vectors[1:]:
            queries.append((vector, identity))

    return gallery, queries

def identify_face(embedding, gallery, threshold):
    identities = list(gallery.keys())
    gallery_embeddings = np.array(list(gallery.values()))

    similarities = gallery_embeddings @ embedding
    distances = 1 - similarities

    best_index = np.argmin(distances)
    best_distance = float(distances[best_index])

    if best_distance > threshold:
        return "Unknown", best_distance

    return identities[best_index], best_distance

def main():
    data = np.load(
        RESULTS_DIR / "evaluation_embeddings.npz"
    )

    embeddings = data["test_embeddings"]
    identities = data["test_identities"]

    with open(
        RESULTS_DIR / "evaluation_metrics.json"
    ) as file:
        metrics = json.load(file)

    threshold = metrics["threshold"]

    gallery, queries = build_gallery(
        embeddings,
        identities
    )

    predictions = []
    actual = []
    distances = []

    for embedding, true_identity in queries:
        predicted_identity, distance = identify_face(
            embedding,
            gallery,
            threshold
        )

        predictions.append(predicted_identity)
        actual.append(str(true_identity))
        distances.append(distance)

    known_predictions = [
        prediction
        for prediction in predictions
        if prediction != "Unknown"
    ]

    known_actual = [
        actual[index]
        for index, prediction in enumerate(predictions)
        if prediction != "Unknown"
    ]

    results = {
        "gallery_identities": len(gallery),
        "query_images": len(queries),
        "correct_identifications": sum(
            prediction == true
            for prediction, true in zip(predictions, actual)
        ),
        "unknown_predictions": predictions.count("Unknown"),
        "identification_accuracy": float(
            accuracy_score(actual, predictions)
        ) if actual else 0.0,
        "known_prediction_accuracy": float(
            accuracy_score(known_actual, known_predictions)
        ) if known_predictions else 0.0,
        "threshold": threshold
    }

    with open(
        RESULTS_DIR / "identification_metrics.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    print(json.dumps(results, indent=4))

if __name__ == "__main__":
    main()