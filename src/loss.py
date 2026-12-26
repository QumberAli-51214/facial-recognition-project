
import torch
import torch.nn.functional as F

from src.mining import mine_triplets


def triplet_loss(
    embeddings,
    labels,
    margin=0.2,
    strategy="semi-hard"
):

    anchor_idx, positive_idx, negative_idx = mine_triplets(
        embeddings,
        labels,
        strategy=strategy,
        margin=margin
    )

    if len(anchor_idx) == 0:
        return embeddings.sum() * 0.0

    anchor = embeddings[anchor_idx]
    positive = embeddings[positive_idx]
    negative = embeddings[negative_idx]

    loss = F.triplet_margin_loss(
        anchor,
        positive,
        negative,
        margin=margin,
        p=2,
        reduction="mean"
    )

    return loss
