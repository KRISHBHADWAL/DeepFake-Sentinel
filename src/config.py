"""Settings shared by training, evaluation and both inference clients."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "tf_efficientnetv2_s"
IMAGE_SIZE = 300
WEIGHTS = ROOT / "models" / "best_deepfake_model.pth"
TRAIN_DIR = ROOT / "processed_data" / "train"
MAX_UPLOAD = 200 * 1024 * 1024
MAX_FRAMES = 64
THRESHOLD = 0.5
