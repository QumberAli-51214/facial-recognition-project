"""Triplet loss written by hand (FaceNet, Eq. 2). torch.nn.TripletMarginLoss is not used."""
import torch.nn.functional as F

from src.config import MARGIN


def triplet_loss(anchor, positive, negative, margin=MARGIN):
    """mean( max(0, ||a-p||^2 - ||a-n||^2 + margin) )"""
    d_ap = ((anchor - positive) ** 2).sum(dim=1)
    d_an = ((anchor - negative) ** 2).sum(dim=1)
    return F.relu(d_ap - d_an + margin).mean()
