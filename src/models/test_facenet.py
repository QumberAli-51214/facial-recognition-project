import torch
from facenet import FaceNet

model = FaceNet(embedding_size=128)
dummy_input = torch.randn(4, 3, 160, 160)
embeddings = model(dummy_input)

print("Input shape:", dummy_input.shape)
print("Output shape:", embeddings.shape)
print("Embedding norms:", torch.norm(embeddings, p=2, dim=1))
print("Total parameters:", sum(p.numel() for p in model.parameters()))

assert embeddings.shape == (4, 128)
assert torch.allclose(
    torch.norm(embeddings, p=2, dim=1),
    torch.ones(4),
    atol=1e-5
)

print("FaceNet model test passed!")
