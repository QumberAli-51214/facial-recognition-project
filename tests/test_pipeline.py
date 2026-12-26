
import torch

from src.dataset import create_train_loader
from src.loss import triplet_loss
from src.model import FaceEmbeddingNet


def main():

    print("Creating training loader...")

    loader = create_train_loader()

    images, labels = next(iter(loader))

    print("Image batch:", images.shape)
    print("Labels:", labels.shape)
    print("Identities in batch:", labels.unique().numel())

    print("\nCreating custom CNN...")

    model = FaceEmbeddingNet(embedding_size=128)

    embeddings = model(images)

    print("Embedding shape:", embeddings.shape)
    print("Embedding norms:", embeddings.norm(dim=1))

    print("\nTesting triplet mining and loss...")

    for strategy in ["easy", "hard", "semi-hard"]:

        loss = triplet_loss(
            embeddings,
            labels,
            margin=0.2,
            strategy=strategy
        )

        print(f"{strategy} mining loss: {loss.item():.6f}")

    print("\nTesting backward propagation...")

    model.zero_grad()

    loss = triplet_loss(
        embeddings,
        labels,
        margin=0.2,
        strategy="semi-hard"
    )

    loss.backward()

    print("Backward propagation successful!")
    print("\nAll component tests completed.")


if __name__ == "__main__":
    main()
