
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class FaceEmbeddingNet(nn.Module):

    def __init__(self, embedding_size=128):

        super().__init__()

        self.features = nn.Sequential(

            ConvBlock(3, 32, stride=2),

            ConvBlock(32, 64, stride=2),
            ConvBlock(64, 64),

            ConvBlock(64, 128, stride=2),
            ConvBlock(128, 128),

            ConvBlock(128, 256, stride=2),
            ConvBlock(256, 256),

            ConvBlock(256, 512, stride=2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.embedding = nn.Linear(512, embedding_size)

    def forward(self, x):

        x = self.features(x)

        x = torch.flatten(x, start_dim=1)

        x = self.embedding(x)

        # L2-normalized embeddings
        x = F.normalize(x, p=2, dim=1)

        return x


if __name__ == "__main__":

    model = FaceEmbeddingNet(embedding_size=128)

    dummy = torch.randn(4, 3, 160, 160)

    output = model(dummy)

    print("Input shape:", dummy.shape)
    print("Output shape:", output.shape)
    print("Embedding norms:", output.norm(dim=1))
    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )
