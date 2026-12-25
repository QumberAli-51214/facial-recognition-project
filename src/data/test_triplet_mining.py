
import torch

from triplet_mining import (
    easy_triplet_mining,
    semi_hard_triplet_mining,
    hard_triplet_mining,
    batch_hard_triplet_mining,
    triplet_loss
)

embeddings = torch.tensor([
    [0.0, 0.0],
    [0.1, 0.0],
    [0.2, 0.0],
    [0.3, 0.0],
    [0.4, 0.0],
    [0.5, 0.0]
], dtype=torch.float32)

labels = torch.tensor([0, 0, 0, 1, 1, 1])


labels = torch.tensor([0, 0, 0, 1, 1, 1])

easy = easy_triplet_mining(embeddings, labels, margin=0.2)
semi_hard = semi_hard_triplet_mining(embeddings, labels, margin=0.2)
hard = hard_triplet_mining(embeddings, labels)
batch_hard = batch_hard_triplet_mining(embeddings, labels)

print("Easy triplets:", len(easy))
print("Semi-hard triplets:", len(semi_hard))
print("Hard triplets:", len(hard))
print("Batch-hard triplets:", len(batch_hard))

anchor = torch.tensor([[0.0, 0.0]])
positive = torch.tensor([[0.1, 0.0]])
negative = torch.tensor([[0.8, 0.0]])

loss = triplet_loss(anchor, positive, negative, margin=0.2)

print("Triplet loss:", loss.item())

assert len(easy) > 0
assert len(hard) > 0
assert len(batch_hard) > 0
assert loss.item() >= 0

print("Triplet mining tests passed!")
