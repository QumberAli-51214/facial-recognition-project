import random
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class LFWTripletDataset(Dataset):
    def __init__(self, manifest_path, split="train", image_size=160):
        self.root = Path(__file__).resolve().parents[2]
        manifest = pd.read_csv(manifest_path)
        self.data = manifest[manifest["split"] == split].copy()

        self.identity_to_images = {
            identity: group["image_path"].tolist()
            for identity, group in self.data.groupby("identity")
        }

        self.identities = list(self.identity_to_images.keys())
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def load_image(self, relative_path):
        image_path = self.root / relative_path
        image = Image.open(image_path).convert("RGB")
        return self.transform(image)

    def __getitem__(self, index):
        anchor_row = self.data.iloc[index]
        anchor_identity = anchor_row["identity"]

        positive_paths = [
            path for path in self.identity_to_images[anchor_identity]
            if path != anchor_row["image_path"]
        ]

        positive_path = random.choice(positive_paths)

        negative_identity = random.choice([
            identity for identity in self.identities
            if identity != anchor_identity
        ])

        negative_path = random.choice(
            self.identity_to_images[negative_identity]
        )

        anchor = self.load_image(anchor_row["image_path"])
        positive = self.load_image(positive_path)
        negative = self.load_image(negative_path)

        return anchor, positive, negative
