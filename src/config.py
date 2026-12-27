"""All project settings in one place (change here during the demo)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"                  # prepared face crops (not pushed to GitHub)
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = ROOT / "runs"
CACHE_FILE = DATA_DIR / "lfw_faces.npz"
SPLIT_FILE = RESULTS_DIR / "identity_split.csv"
MODEL_PATH = MODEL_DIR / "face_embedding.pth"
CONFIG_PATH = MODEL_DIR / "config.json"

SEED = 42
CROP_SIZE = 96            # size of the cached face crop
IMAGE_SIZE = 80           # network input size
EMBEDDING_SIZE = 128      # FaceNet Table 5: 128-D is the best size/accuracy trade-off
WIDTH = 32                # base number of channels
MARGIN = 0.2              # FaceNet margin (squared L2 distance on unit vectors)
CROP_SCALE = 1.10         # detector box is enlarged by this factor

# identity-disjoint split (identities with >= 2 images)
VAL_FRACTION = 0.08
TEST_FRACTION = 0.14
ALWAYS_TRAIN_ABOVE = 50   # very large classes are most useful for training

# P-K batch for online mining
P = 32
K = 4
