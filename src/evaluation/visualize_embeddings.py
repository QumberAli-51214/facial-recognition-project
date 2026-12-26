import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "part_c"
PLOT_DIR = RESULTS_DIR / "plots"

def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(
        RESULTS_DIR / "evaluation_embeddings.npz"
    )

    embeddings = data["test_embeddings"]
    identities = data["test_identities"]

    unique_ids = np.unique(identities)
    selected_ids = unique_ids[:10]

    mask = np.isin(identities, selected_ids)

    selected_embeddings = embeddings[mask]
    selected_labels = identities[mask]

    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(selected_embeddings)

    plt.figure(figsize=(10, 7))

    for identity in selected_ids:
        identity_mask = selected_labels == identity
        plt.scatter(
            pca_result[identity_mask, 0],
            pca_result[identity_mask, 1],
            label=str(identity),
            alpha=0.7
        )

    plt.title("PCA Visualization of Face Embeddings")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(fontsize=7)
    plt.grid()
    plt.savefig(PLOT_DIR / "pca_embeddings.png", dpi=300)
    plt.close()

    perplexity = min(30, len(selected_embeddings) - 1)

    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto"
    )

    tsne_result = tsne.fit_transform(selected_embeddings)

    plt.figure(figsize=(10, 7))

    for identity in selected_ids:
        identity_mask = selected_labels == identity
        plt.scatter(
            tsne_result[identity_mask, 0],
            tsne_result[identity_mask, 1],
            label=str(identity),
            alpha=0.7
        )

    plt.title("t-SNE Visualization of Face Embeddings")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend(fontsize=7)
    plt.grid()
    plt.savefig(PLOT_DIR / "tsne_embeddings.png", dpi=300)
    plt.close()

    print("PCA and t-SNE plots saved.")

if __name__ == "__main__":
    main()