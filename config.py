"""
config.py
Central configuration for the Robotics Navigation Object Detection & Distance Estimation pipeline.

Formulas & Geometry Overview (plain language):
- Method A (Height-Based Pinhole): Estimates distance Z by comparing a known physical object
  height (H_real) against its apparent bounding-box height in pixels (h_px = y2 - y1), scaled by
  the camera's vertical focal length (fy = K[1][1]): Z = (fy * H_real) / h_px.
- Method B (Ground-Plane Projection): Estimates distance Z from where the bottom edge of the
  object (y2) touches the flat road plane below the camera's optical horizon (cy = K[1][2]),
  scaled by camera mounting height (cam_height_m): Z = (fy * cam_height_m) / (y2 - cy).
"""

from pathlib import Path
import torch

# ==============================================================================
# 1. Paths (Local Colab SSD & Persistent Google Drive)
# ==============================================================================
PROJECT_ROOT = Path("/content/robotics_nav")
HUB_DATA_DIR = PROJECT_ROOT / "data" / "hub"

# Persistent Google Drive storage inside your "eric robot" folder
DRIVE_PROJECT_DIR = Path("/content/drive/MyDrive/eric robot")
DRIVE_OUTPUT_DIR = DRIVE_PROJECT_DIR / "outputs"
WEIGHTS_DIR = DRIVE_OUTPUT_DIR / "weights"
RESULTS_DIR = DRIVE_OUTPUT_DIR / "results"
ANNOTATED_DIR = DRIVE_OUTPUT_DIR / "annotated"

for _dir in [PROJECT_ROOT, HUB_DATA_DIR, DRIVE_OUTPUT_DIR, WEIGHTS_DIR, RESULTS_DIR, ANNOTATED_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

HF_REPO_ID = "Aryan006/cone-distance-v1"
HF_REPO_TYPE = "dataset"

MANIFEST_PATH = HUB_DATA_DIR / "manifest.parquet"
DATA_YAML_PATH = HUB_DATA_DIR / "data.yaml"
CLASS_PRIORS_PATH = HUB_DATA_DIR / "class_priors.yaml"
CALIB_DIR = HUB_DATA_DIR / "calib"

# ==============================================================================
# 2. Target Classes & Priors
# ==============================================================================
PRIMARY_CLASSES = ["cone", "barrier", "stop_sign"]
OPTIONAL_CLASSES = ["barrel"]
ALL_EVAL_CLASSES = ["cone", "barrier", "stop_sign", "barrel"]

# Populated dynamically from class_priors.yaml
CLASS_PRIORS: dict = {}

# ==============================================================================
# 3. Geometry & Distance Estimation Constraints
# ==============================================================================
MIN_DISTANCE_M = 0.5
MAX_DISTANCE_M = 150.0
USE_UNDISTORTION = True  # Undistort bottom-center pixel with cv2.undistortPoints before Method B

# ==============================================================================
# 4. Training Hyperparameters (Ultralytics YOLO)
# ==============================================================================
DEVICE = 0 if torch.cuda.is_available() else "cpu"
MODELS_TO_TRAIN = ["yolov8n.pt", "yolov8s.pt"]
IMAGE_SIZES = [640, 960]   # Compare 640 vs 960 on 1550x2048 frames (small cones lose pixels at 640)
EPOCHS = 50
BATCH_SIZE_640 = 16
BATCH_SIZE_960 = 8         # Safe batch size for 16 GB T4 GPU at 960x960
WORKERS = 4
SEED = 42
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.50

# ==============================================================================
# 5. Quantization & Benchmarking Parameters
# ==============================================================================
CALIBRATION_SAMPLES = 200
WARMUP_ITERATIONS = 50
BENCHMARK_ITERATIONS = 200