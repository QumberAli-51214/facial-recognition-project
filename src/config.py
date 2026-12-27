from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"                 
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = ROOT / "runs"
CACHE_FILE = DATA_DIR / "lfw_faces.npz"
SPLIT_FILE = RESULTS_DIR / "identity_split.csv"
MODEL_PATH = MODEL_DIR / "face_embedding.pth"
CONFIG_PATH = MODEL_DIR / "config.json"

SEED = 42
CROP_SIZE = 96           
IMAGE_SIZE = 80          
EMBEDDING_SIZE = 128     
WIDTH = 32               
MARGIN = 0.2            
CROP_SCALE = 1.10        
VAL_FRACTION = 0.08
TEST_FRACTION = 0.14
ALWAYS_TRAIN_ABOVE = 50  

P = 32
K = 4
