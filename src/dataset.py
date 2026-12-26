from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.datasets import fetch_lfw_people
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parent.parent
SPLIT_FILE = ROOT / "results" / "identity_split.csv"


class LFWTripletDataset(Dataset):
    def __init__(self, split="train", image_size=160, augment=False):
        if not SPLIT_FILE.exists():
            raise FileNotFoundError(f"Split file not found: {SPLIT_FILE}")

        self.df = pd.read_csv(SPLIT_FILE)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        if self.df.empty:
            raise ValueError(f"No images found for split: {split}")

        print(f"Loading LFW images for {split}...", flush=True)

        self.lfw = fetch_lfw_people(
            min_faces_per_person=1,
            color=True,
            resize=1.0
        )

        self.image_indices = self.df["image_index"].to_numpy()
        self.labels = self.df["target"].to_numpy()
        self.image_size = image_size

        # Augmentation must only be enabled for training.
        self.augment = augment and split == "train"

        self.class_indices = defaultdict(list)
        for position, label in enumerate(self.labels):
            self.class_indices[int(label)].append(position)

        self.classes = list(self.class_indices.keys())

        print(
            f"{split}: {len(self.df)} images, "
            f"{len(self.classes)} identities, "
            f"augmentation={self.augment}"
        )

    def __len__(self):
        return len(self.df)

    def _augment(self, image):
        # Random horizontal flip.
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[2])

        # Mild brightness variation.
        brightness = 1.0 + torch.empty(1).uniform_(-0.10, 0.10).item()
        image = image * brightness

        # Mild contrast variation around the image mean.
        contrast = 1.0 + torch.empty(1).uniform_(-0.10, 0.10).item()
        mean = image.mean(dim=(1, 2), keepdim=True)
        image = (image - mean) * contrast + mean

        return image.clamp(0.0, 1.0)

    def __getitem__(self, index):
        original_index = int(self.image_indices[index])
        image = self.lfw.images[original_index]

        # HWC to CHW.
        image = torch.from_numpy(
            np.asarray(image, dtype=np.float32)
        ).permute(2, 0, 1)

        # Resize to fixed dimensions.
        image = F.interpolate(
            image.unsqueeze(0),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False
        ).squeeze(0)

        if self.augment:
            image = self._augment(image)

        # Normalize [0, 1] to [-1, 1].
        image = (image - 0.5) / 0.5

        label = int(self.labels[index])
        return image, label


class PKBatchSampler(Sampler):
    def __init__(
        self,
        dataset,
        identities_per_batch=8,
        images_per_identity=4
    ):
        self.dataset = dataset
        self.p = identities_per_batch
        self.k = images_per_identity

        if len(dataset.classes) < self.p:
            raise ValueError("Not enough identities for P-K sampling.")

        self.num_batches = max(
            1, len(dataset) // (self.p * self.k)
        )

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            selected_classes = np.random.choice(
                self.dataset.classes,
                size=self.p,
                replace=False
            )

            batch = []

            for class_id in selected_classes:
                indices = self.dataset.class_indices[class_id]

                selected = np.random.choice(
                    indices,
                    size=self.k,
                    replace=len(indices) < self.k
                )

                batch.extend(selected.tolist())

            yield batch


def create_train_loader(batch_size=32):
    dataset = LFWTripletDataset(
        split="train",
        image_size=160,
        augment=True
    )

    sampler = PKBatchSampler(
        dataset,
        identities_per_batch=8,
        images_per_identity=4
    )

    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


def create_validation_loader(batch_size=32):
    dataset = LFWTripletDataset(
        split="val",
        image_size=160,
        augment=False
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


def create_test_loader(batch_size=32):
    dataset = LFWTripletDataset(
        split="test",
        image_size=160,
        augment=False
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )