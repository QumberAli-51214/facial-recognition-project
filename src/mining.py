"""Online triplet mining inside a P-K batch (FaceNet, section 3.2).

easy      : negative already satisfies d(a,n) > d(a,p) + margin  -> loss is 0
semi-hard : d(a,p) < d(a,n) < d(a,p) + margin                    -> FaceNet choice
hard      : farthest positive and closest negative               -> can collapse
"""
import torch

from src.config import MARGIN

STRATEGIES = ("easy", "semi-hard", "hard")


def squared_distances(embeddings):
    return torch.cdist(embeddings, embeddings).pow(2)


@torch.no_grad()
def mine_triplets(embeddings, labels, strategy="semi-hard", margin=MARGIN):
    """Return index tensors (anchor, positive, negative)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    distances = squared_distances(embeddings.detach())
    same = labels[:, None] == labels[None, :]
    positive_mask = same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)

    if strategy == "hard":
        positive = distances.masked_fill(~positive_mask, -1.0).argmax(1)
        negative = distances.masked_fill(same, float("inf")).argmin(1)
        anchor = torch.arange(len(labels), device=labels.device)
        keep = positive_mask.any(1) & (~same).any(1)
        return anchor[keep], positive[keep], negative[keep]

    anchor, positive = positive_mask.nonzero(as_tuple=True)      # every anchor-positive pair
    d_ap = distances[anchor, positive][:, None]
    d_an = distances[anchor]
    negative_mask = ~same[anchor]
    if strategy == "semi-hard":
        valid = negative_mask & (d_an > d_ap) & (d_an < d_ap + margin)
        negative = d_an.masked_fill(~valid, float("inf")).argmin(1)
    else:  # easy: a random negative that is already far enough
        valid = negative_mask & (d_an >= d_ap + margin)
        negative = torch.rand_like(d_an).masked_fill(~valid, -1.0).argmax(1)
    keep = valid.any(1)
    return anchor[keep], positive[keep], negative[keep]
