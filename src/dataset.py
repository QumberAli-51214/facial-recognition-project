"""Identity-disjoint split, triplet Dataset, P-K sampler and augmentation."""
import csv
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from src.config import (ALWAYS_TRAIN_ABOVE, CACHE_FILE, IMAGE_SIZE, K, P, SEED, SPLIT_FILE,
                        TEST_FRACTION, VAL_FRACTION)


def make_split(names):
    """Assign every PERSON to exactly one of train / val / test."""
    people, counts = np.unique(names, return_counts=True)
    movable = people[counts <= ALWAYS_TRAIN_ABOVE]
    movable = np.random.default_rng(SEED).permutation(movable)
    n_test, n_val = int(len(people) * TEST_FRACTION), int(len(people) * VAL_FRACTION)
    split = {p: "train" for p in people}
    split.update({p: "test" for p in movable[:n_test]})
    split.update({p: "val" for p in movable[n_test:n_test + n_val]})
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SPLIT_FILE.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["identity", "images", "split"])
        writer.writerows([p, c, split[p]] for p, c in zip(people, counts))
    return split


def load_split(part):
    """Return (uint8 crops, integer labels, names) of one split."""
    if not CACHE_FILE.exists():
        raise FileNotFoundError("Run first:  python -m src.prepare_data")
    data = np.load(CACHE_FILE)
    images, names = data["images"], data["names"]
    if not SPLIT_FILE.exists():
        make_split(names)
    with SPLIT_FILE.open(encoding="utf-8") as stream:
        split = {row["identity"]: row["split"] for row in csv.DictReader(stream)}
    keep = np.array([split[n] == part for n in names])
    names = names[keep]
    labels = np.unique(names, return_inverse=True)[1]
    return images[keep], labels, names


def images_to_tensor(images):
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2)


class TripletDataset(Dataset):
    """Each item is one (anchor, positive, negative) triplet of uint8 CHW faces."""

    def __init__(self, images, labels, length=None, seed=None):
        self.images, self.labels = images_to_tensor(images), np.asarray(labels)
        self.by_label = {c: np.flatnonzero(self.labels == c) for c in np.unique(self.labels)}
        self.classes = np.array([c for c, idx in self.by_label.items() if len(idx) >= 2])
        self.length = length or len(self.labels)
        self.seed = seed           # fixed seed -> same triplets every time (validation)

    def __len__(self):
        return self.length

    def __getitem__(self, item):
        rng = np.random.default_rng(None if self.seed is None else self.seed + item)
        label = rng.choice(self.classes)
        anchor, positive = rng.choice(self.by_label[label], 2, replace=False)
        other = rng.choice(self.classes[self.classes != label])
        negative = rng.choice(self.by_label[other])
        return self.images[anchor], self.images[positive], self.images[negative]


class PKSampler(Sampler):
    """P people x K images per batch so that online mining has positives."""

    def __init__(self, labels, p=P, k=K, seed=SEED):
        labels = np.asarray(labels)
        self.by_label = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        self.by_label = [idx for idx in self.by_label if len(idx) >= 2]
        weights = np.sqrt([len(idx) for idx in self.by_label])
        self.weights = weights / weights.sum()
        self.p, self.k = min(p, len(self.by_label)), k
        self.batches = max(1, len(labels) // (self.p * self.k))
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            batch = []
            for person in self.rng.choice(len(self.by_label), self.p, replace=False, p=self.weights):
                indices = self.by_label[person]
                batch += self.rng.choice(indices, self.k, replace=len(indices) < self.k).tolist()
            yield batch


class FaceDataset(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images_to_tensor(images), torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def pk_loader(images, labels, p=P, k=K):
    return DataLoader(FaceDataset(images, labels), batch_sampler=PKSampler(labels, p, k))


def augment(batch, size=IMAGE_SIZE):
    """Fast batched augmentation: uint8 NCHW -> float [-1, 1] NCHW."""
    n, _, crop, _ = batch.shape
    device = batch.device
    x = batch.float() / 127.5 - 1.0

    def uniform(low, high, shape=(n,)):
        return torch.empty(shape, device=device).uniform_(low, high)

    # random flip, rotation, zoom and shift (imitates imperfect webcam detections)
    angle = uniform(-10, 10) * math.pi / 180
    zoom = uniform(0.90, 1.10) * size / crop
    flip = torch.where(uniform(0, 1) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = torch.cos(angle) * zoom * flip
    theta[:, 0, 1] = -torch.sin(angle) * zoom
    theta[:, 1, 0] = torch.sin(angle) * zoom * flip
    theta[:, 1, 1] = torch.cos(angle) * zoom
    theta[:, :, 2] = uniform(-0.08, 0.08, (n, 2))
    grid = F.affine_grid(theta, (n, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    # lighting, grayscale, low resolution and a small occlusion
    x = x * uniform(0.75, 1.25, (n, 1, 1, 1)) + uniform(-0.2, 0.2, (n, 1, 1, 1))
    gray = uniform(0, 1, (n, 1, 1, 1)) < 0.1
    x = torch.where(gray, x.mean(1, keepdim=True).expand_as(x), x)
    low = torch.rand(n, device=device) < 0.15
    if low.any():
        small = F.interpolate(x[low], scale_factor=0.5, mode="bilinear", align_corners=False)
        x[low] = F.interpolate(small, size=(size, size), mode="bilinear", align_corners=False)
    ys = torch.arange(size, device=device)
    for i in torch.nonzero(torch.rand(n, device=device) < 0.25).flatten().tolist():
        h, w = torch.randint(size // 8, size // 3, (2,)).tolist()
        top, left = torch.randint(0, size - h, (1,)).item(), torch.randint(0, size - w, (1,)).item()
        x[i, :, ys[top:top + h], left:left + w] = 0.0
    return x.clamp(-1.0, 1.0)
