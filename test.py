"""Separate testing script: loads the saved model. NO training code here.

    python test.py

1. Picks the thresholds and identification method on VALIDATION people.
2. Reports verification and identification on TEST people never seen before.
3. Saves plots and tables in results/ and the chosen settings in models/config.json.
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.config import CONFIG_PATH, RESULTS_DIR, SEED
from src.dataset import load_split
from src.gallery import METHODS, person_distances
from src.model import embed, load_model
from src.preprocess import to_tensor


def make_pairs(labels, count=3000, seed=SEED):
    """Balanced verification pairs: half same person, half different people."""
    rng = np.random.default_rng(seed)
    i, j = np.triu_indices(len(labels), 1)
    same = labels[i] == labels[j]
    positive, negative = np.flatnonzero(same), np.flatnonzero(~same)
    count = min(count, len(positive))
    chosen = np.concatenate([rng.choice(positive, count, replace=False), rng.choice(negative, count, replace=False)])
    return i[chosen], j[chosen], same[chosen].astype(int)


def best_threshold(scores_distance, truth):
    """Distance threshold with the highest balanced accuracy."""
    fpr, tpr, thresholds = roc_curve(truth, -scores_distance)
    return float(-thresholds[np.argmax(tpr - fpr)])


def identification_trial(vectors, labels, method, seed, gallery_people=None, gallery_samples=5):
    """Open-set trial. Some people are enrolled, the others are strangers.

    Returns, for every probe image: (distance, was nearest person correct, is enrolled).
    """
    rng = np.random.default_rng(seed)
    identities = rng.permutation(np.unique(labels))
    eligible = [c for c in identities if (labels == c).sum() >= 3]
    count = gallery_people or int(len(eligible) * 0.6)
    enrolled = eligible[:count]
    gallery, probes = {}, []
    for person in identities:
        indices = rng.permutation(np.flatnonzero(labels == person))
        if person in enrolled:
            size = min(gallery_samples, len(indices) - 1)
            gallery[person] = vectors[indices[:size]]
            probes += [(i, person, True) for i in indices[size:][:10]]
        else:
            probes += [(i, person, False) for i in indices[:3]]
    rows = []
    for index, person, known in probes:
        distances = person_distances(vectors[index], gallery, method)
        nearest = min(distances, key=distances.get)
        rows.append((distances[nearest], nearest == person, known))
    return np.array(rows, dtype=float)


def identification_scores(rows, threshold):
    distance, correct, known = rows[:, 0], rows[:, 1].astype(bool), rows[:, 2].astype(bool)
    accepted = distance <= threshold
    known_accuracy = float((accepted & correct)[known].mean())
    rejection = float((~accepted)[~known].mean()) if (~known).any() else float("nan")
    return {"rank1": float(correct[known].mean()), "known_accuracy": known_accuracy,
            "unknown_rejection": rejection}


def choose_identification(vectors, labels):
    """Best method + threshold on validation, for a gallery the size the app really uses."""
    best, table = None, []
    for method in METHODS:
        trials = [identification_trial(vectors, labels, method, s, gallery_people=10) for s in range(20)]   # app-sized gallery
        candidates = []
        for threshold in np.arange(0.5, 1.45, 0.01):
            scores = [identification_scores(t, threshold) for t in trials]
            known = np.mean([s["known_accuracy"] for s in scores])
            unknown = np.mean([s["unknown_rejection"] for s in scores])
            candidates.append(((known + unknown) / 2, float(round(threshold, 3)), known, unknown))
        score, threshold, known, unknown = max(candidates)
        table.append({"method": method, "threshold": threshold, "val_known_accuracy": known,
                      "val_unknown_rejection": unknown, "val_balanced": score})
        if best is None or score > best[0]:
            best = (score, method, threshold)
    return best[1], best[2], table


def save_plot(name):
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / name, dpi=150)
    plt.close()


def example_grid(images, pairs, distance, threshold):
    i, j, same = pairs
    prediction = (distance <= threshold).astype(int)
    rng = np.random.default_rng(SEED)
    groups = [("Correct: same", (same == 1) & (prediction == 1)), ("Correct: different", (same == 0) & (prediction == 0)),
              ("Wrong: false reject", (same == 1) & (prediction == 0)), ("Wrong: false accept", (same == 0) & (prediction == 1))]
    figure, axes = plt.subplots(4, 8, figsize=(13, 8))
    for row, (title, mask) in enumerate(groups):
        chosen = np.flatnonzero(mask)
        chosen = rng.choice(chosen, min(4, len(chosen)), replace=False)
        for column in range(4):
            left, right = axes[row, column * 2], axes[row, column * 2 + 1]
            left.axis("off"); right.axis("off")
            if column < len(chosen):
                k = chosen[column]
                left.imshow(images[i[k]]); right.imshow(images[j[k]])
                left.set_title(f"d={distance[k]:.2f}", fontsize=9)
        axes[row, 0].set_title(f"{title}  d={distance[chosen[0]]:.2f}" if len(chosen) else title, fontsize=10, loc="left")
    save_plot("test_examples.png")


def embedding_plot(vectors, labels, names):
    people, counts = np.unique(labels, return_counts=True)
    top = people[np.argsort(-counts)][:12]
    mask = np.isin(labels, top)
    colours = plt.get_cmap("tab20")
    for filename, points, title in (
            ("test_embedding_tsne.png", TSNE(2, perplexity=20, random_state=SEED, init="pca").fit_transform(vectors[mask]), "t-SNE"),
            ("test_embedding_pca.png", PCA(2).fit_transform(vectors[mask]), "PCA")):
        plt.figure(figsize=(10, 7))
        for n, person in enumerate(top):
            part = labels[mask] == person
            plt.scatter(points[part, 0], points[part, 1], s=18, color=colours(n), label=names[labels == person][0].replace("_", " "))
        plt.title(f"{title} of embeddings: 12 unseen test people")
        plt.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
        save_plot(filename)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    model = load_model()
    print("Loaded saved model. Computing embeddings...")
    val_images, val_labels, _ = load_split("val")
    test_images, test_labels, test_names = load_split("test")
    val_vectors = embed(model, to_tensor(val_images))
    test_vectors = embed(model, to_tensor(test_images))

    # ---- verification ----
    vi, vj, v_same = make_pairs(val_labels)
    threshold = best_threshold(np.linalg.norm(val_vectors[vi] - val_vectors[vj], axis=1), v_same)
    pairs = make_pairs(test_labels)
    i, j, same = pairs
    distance = np.linalg.norm(test_vectors[i] - test_vectors[j], axis=1)
    prediction = (distance <= threshold).astype(int)
    accuracy = float((prediction == same).mean())
    auc = float(roc_auc_score(same, -distance))
    fpr, tpr, _ = roc_curve(same, -distance)
    tn, fp, fn, tp = confusion_matrix(same, prediction).ravel()

    plt.figure(figsize=(6, 5.5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}"); plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("Verification ROC (unseen people)")
    plt.legend(); plt.grid(alpha=.3); save_plot("test_roc_curve.png")
    plt.figure(figsize=(8, 4.8))
    plt.hist(distance[same == 1], bins=50, alpha=.65, label="Same person")
    plt.hist(distance[same == 0], bins=50, alpha=.65, label="Different people")
    plt.axvline(threshold, color="black", ls="--", label=f"Threshold {threshold:.3f}")
    plt.xlabel("Euclidean distance"); plt.ylabel("Pairs"); plt.legend(); save_plot("test_distance_histogram.png")
    example_grid(test_images, pairs, distance, threshold)
    embedding_plot(test_vectors, test_labels, test_names)

    # ---- identification ----
    method, id_threshold, table = choose_identification(val_vectors, val_labels)
    with (RESULTS_DIR / "identification_methods.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)

    def average(**kwargs):
        scores = [identification_scores(identification_trial(test_vectors, test_labels, method, s, **kwargs), id_threshold)
                  for s in range(10)]
        return {key: float(np.mean([s[key] for s in scores])) for key in scores[0]}

    large = average()
    demo = average(gallery_people=10, gallery_samples=5)

    report = f"""FACE VERIFICATION (test people never seen in training)
Pairs: {len(same)} ({int(same.sum())} same / {int((1 - same).sum())} different)
Threshold (chosen on validation): {threshold:.4f}
Accuracy: {accuracy * 100:.2f}%
ROC-AUC: {auc:.4f}
True accept: {tp}  False reject: {fn}  True reject: {tn}  False accept: {fp}

FACE IDENTIFICATION (method: {method}, threshold: {id_threshold:.3f}, average of 10 trials)
Large gallery (60% of eligible test people, up to 5 photos each)
  Rank-1 accuracy of known people:        {large['rank1'] * 100:.2f}%
  Known accepted AND correctly named:     {large['known_accuracy'] * 100:.2f}%
  Unknown correctly rejected:             {large['unknown_rejection'] * 100:.2f}%
Demo-sized gallery (10 people, up to 5 photos each)
  Rank-1 accuracy of known people:        {demo['rank1'] * 100:.2f}%
  Known accepted AND correctly named:     {demo['known_accuracy'] * 100:.2f}%
  Unknown correctly rejected:             {demo['unknown_rejection'] * 100:.2f}%
"""
    print(report)
    (RESULTS_DIR / "evaluation_report.txt").write_text(report, encoding="utf-8")
    config = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    config.update(verification_threshold=round(threshold, 4), identification_method=method,
                  identification_threshold=id_threshold)
    CONFIG_PATH.write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
