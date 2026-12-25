
from config import *

print("Image size:", IMAGE_SIZE)
print("Embedding size:", EMBEDDING_SIZE)
print("Margin:", MARGIN)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Seed:", SEED)
print("Manifest exists:", MANIFEST_PATH.exists())
print("Results directory exists:", RESULTS_DIR.exists())
print("Model directory exists:", MODEL_DIR.exists())

assert MANIFEST_PATH.exists()
assert IMAGE_SIZE == 160
assert EMBEDDING_SIZE == 128
assert MARGIN > 0

print("Configuration test passed!")
