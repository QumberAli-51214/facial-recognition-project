"""Custom face-embedding CNN, written and trained from random weights.

One network with SHARED weights embeds anchor, positive and negative (Siamese).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import EMBEDDING_SIZE, IMAGE_SIZE, MODEL_PATH, WIDTH


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(out_channels),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if stride == 1 and in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        return F.relu(self.body(x) + self.shortcut(x))


class FaceEmbeddingNet(nn.Module):
    def __init__(self, embedding_size=EMBEDDING_SIZE, width=WIDTH, image_size=IMAGE_SIZE):
        super().__init__()
        layers = [nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.PReLU(width)]
        channels = width
        for out_channels, blocks in ((width, 1), (width * 2, 1), (width * 4, 2), (width * 8, 1)):
            for index in range(blocks):
                layers.append(ResidualBlock(channels, out_channels, stride=2 if index == 0 else 1))
                channels = out_channels
        self.features = nn.Sequential(*layers)
        final = image_size // 16
        self.embedding = nn.Sequential(
            nn.Flatten(),                 # keeps WHERE a feature is (eyes, nose, mouth)
            nn.Dropout(0.3),
            nn.Linear(channels * final * final, embedding_size, bias=False),
            nn.BatchNorm1d(embedding_size),
        )

    def forward(self, x):
        return F.normalize(self.embedding(self.features(x)).float(), p=2, dim=1)


def load_model(path=MODEL_PATH, device="cpu"):
    """Load the saved weights with the settings stored beside them."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = FaceEmbeddingNet(checkpoint["embedding_size"], checkpoint["width"], checkpoint["image_size"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in checkpoint["model_state_dict"].items()})
    return model.to(device).eval()


@torch.inference_mode()
def embed(model, tensor, batch_size=256):
    """Embeddings with horizontal-flip test-time augmentation, re-normalised."""
    device = next(model.parameters()).device
    outputs = []
    for start in range(0, len(tensor), batch_size):
        batch = tensor[start:start + batch_size].to(device)
        both = model(batch) + model(torch.flip(batch, dims=[3]))
        outputs.append(F.normalize(both, dim=1).cpu())
    return torch.cat(outputs).numpy()
