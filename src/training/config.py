
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = ROOT / "data" / "lfw_funneled"
MANIFEST_PATH = ROOT / "results" / "part_a" / "splits" / "image_manifest.csv"

RESULTS_DIR = ROOT / "results" / "part_b"
MODEL_DIR = ROOT / "saved_model"

IMAGE_SIZE = 160
EMBEDDING_SIZE = 128
MARGIN = 0.2

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

VALIDATION_SPLIT = "validation"
TRAIN_SPLIT = "train"

SEED = 42

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
