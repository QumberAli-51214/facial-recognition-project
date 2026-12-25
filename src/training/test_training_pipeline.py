
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.triplet_dataset import LFWTripletDataset
from models.facenet import FaceNet
from models.triplet_loss import TripletLoss
from training.config import (
    MANIFEST_PATH,
    IMAGE_SIZE,
    EMBEDDING_SIZE,
    MARGIN
)

dataset = LFWTripletDataset(
    MANIFEST_PATH,
    split="train",
    image_size=IMAGE_SIZE
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True
)

device = torch.device("cpu")

model = FaceNet(embedding_size=EMBEDDING_SIZE).to(device)
criterion = TripletLoss(margin=MARGIN)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

anchor, positive, negative = next(iter(loader))

anchor = anchor.to(device)
positive = positive.to(device)
negative = negative.to(device)

optimizer.zero_grad()

anchor_embedding = model(anchor)
positive_embedding = model(positive)
negative_embedding = model(negative)

loss = criterion(
    anchor_embedding,
    positive_embedding,
    negative_embedding
)

loss.backward()
optimizer.step()

print("Anchor embedding:", anchor_embedding.shape)
print("Positive embedding:", positive_embedding.shape)
print("Negative embedding:", negative_embedding.shape)
print("Training loss:", loss.item())
print("Backward pass: successful")
print("Optimizer step: successful")
print("Single-batch training test passed!")
