
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from triplet_dataset import LFWTripletDataset

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "results" / "part_a" / "splits" / "image_manifest.csv"

dataset = LFWTripletDataset(
    manifest_path=MANIFEST_PATH,
    split="train",
    image_size=160
)

loader = DataLoader(dataset, batch_size=4, shuffle=True)

anchor, positive, negative = next(iter(loader))

print("Dataset size:", len(dataset))
print("Anchor shape:", anchor.shape)
print("Positive shape:", positive.shape)
print("Negative shape:", negative.shape)
print("Data type:", anchor.dtype)
print("Pixel range:", anchor.min().item(), anchor.max().item())

assert anchor.shape == (4, 3, 160, 160)
assert positive.shape == (4, 3, 160, 160)
assert negative.shape == (4, 3, 160, 160)

print("Triplet Dataset test passed!")
