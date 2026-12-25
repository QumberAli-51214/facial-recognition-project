import torch
from triplet_loss import TripletLoss
criterion = TripletLoss(margin=0.2)

anchor = torch.tensor([
    [0.0, 0.0],
    [0.0, 0.0]
])

positive = torch.tensor([
    [0.1, 0.0],
    [0.5, 0.0]
])

negative = torch.tensor([
    [0.8, 0.0],
    [0.6, 0.0]
])

loss = criterion(anchor, positive, negative)

print("Triplet loss:", loss.item())

assert loss.item() >= 0
assert loss.item() < 1

print("Triplet loss test passed!")