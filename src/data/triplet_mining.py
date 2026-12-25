import torch
import torch.nn.functional as F

def pairwise_distance(embeddings):
    return torch.cdist(embeddings, embeddings, p=2)

def easy_triplet_mining(embeddings, labels, margin=0.2):
    distances = pairwise_distance(embeddings)
    triplets = []

    for anchor in range(len(embeddings)):
        positive_indices = torch.where(
            (labels == labels[anchor]) &
            (torch.arange(len(labels), device=labels.device) != anchor)
        )[0]

        negative_indices = torch.where(labels != labels[anchor])[0]

        for positive in positive_indices:
            for negative in negative_indices:
                positive_distance = distances[anchor, positive]
                negative_distance = distances[anchor, negative]

                if negative_distance >= positive_distance + margin:
                    triplets.append((anchor, positive.item(), negative.item()))

    return triplets

def semi_hard_triplet_mining(embeddings, labels, margin=0.2):
    distances = pairwise_distance(embeddings)
    triplets = []

    for anchor in range(len(embeddings)):
        positive_indices = torch.where(
            (labels == labels[anchor]) &
            (torch.arange(len(labels), device=labels.device) != anchor)
        )[0]

        negative_indices = torch.where(labels != labels[anchor])[0]

        for positive in positive_indices:
            positive_distance = distances[anchor, positive]

            valid_negatives = negative_indices[
                (distances[anchor, negative_indices] > positive_distance) &
                (distances[anchor, negative_indices] < positive_distance + margin)
            ]

            for negative in valid_negatives:
                triplets.append((anchor, positive.item(), negative.item()))

    return triplets


def hard_triplet_mining(embeddings, labels):
    distances = pairwise_distance(embeddings)
    triplets = []

    for anchor in range(len(embeddings)):
        positive_indices = torch.where(
            (labels == labels[anchor]) &
            (torch.arange(len(labels), device=labels.device) != anchor)
        )[0]

        negative_indices = torch.where(labels != labels[anchor])[0]

        if len(positive_indices) == 0 or len(negative_indices) == 0:
            continue

        for positive in positive_indices:
            negative = negative_indices[
                torch.argmin(distances[anchor, negative_indices])
            ]

            triplets.append((anchor, positive.item(), negative.item()))

    return triplets


def batch_hard_triplet_mining(embeddings, labels):
    distances = pairwise_distance(embeddings)
    triplets = []

    for anchor in range(len(embeddings)):
        positive_mask = (
            (labels == labels[anchor]) &
            (torch.arange(len(labels), device=labels.device) != anchor)
        )

        negative_mask = labels != labels[anchor]

        if not positive_mask.any() or not negative_mask.any():
            continue

        positive = torch.where(positive_mask)[0][
            torch.argmax(distances[anchor, positive_mask])
        ]

        negative = torch.where(negative_mask)[0][
            torch.argmin(distances[anchor, negative_mask])
        ]

        triplets.append((anchor, positive.item(), negative.item()))

    return triplets


def triplet_loss(anchor, positive, negative, margin=0.2):
    positive_distance = F.pairwise_distance(anchor, positive)
    negative_distance = F.pairwise_distance(anchor, negative)

    loss = F.relu(
        positive_distance - negative_distance + margin
    )

    return loss.mean()
