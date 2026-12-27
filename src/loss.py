import torch.nn.functional as F
from src.config import MARGIN

def triplet_loss(anchor, positive, negative, margin=MARGIN):
    d_ap = ((anchor - positive) ** 2).sum(dim=1)
    d_an = ((anchor - negative) ** 2).sum(dim=1)
    return F.relu(d_ap - d_an + margin).mean()
