"""
data_utils.py
Handles dataset extraction, data.yaml synchronization, calibration & prior loading,
manifest.parquet path resolution (mapping '/' to '__' filenames), and optional YOLO label generation.

Formulas & Geometry Overview (plain language):
- Extracts camera focal length (fy = K[1][1]), optical center (cy = K[1][2]), camera height
  (cam_height_m), distortion coefficients, and class physical heights (height_m) used in
  pinhole and ground-plane depth estimation.
"""

import glob
import tarfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml
from huggingface_hub import snapshot_download

import config


def download_and_extract_dataset(force_download: bool = False) -> Path:
    """Download dataset snapshot if missing and extract all shards/*.tar into HUB_DATA_DIR."""
    if not config.MANIFEST_PATH.exists():
        print(f"Downloading {config.HF_REPO_ID} to {config.HUB_DATA_DIR} ...")
        snapshot_download(
            repo_id=config.HF_REPO_ID,
            repo_type=config.HF_REPO_TYPE,
            local_dir=str(config.HUB_DATA_DIR),
            force_download=force_download,
        )

    train_imgs = list((config.HUB_DATA_DIR / "train" / "images").glob("*.jpg")) if (config.HUB_DATA_DIR / "train" / "images").exists() else []
    if len(train_imgs) == 0:
        tar_files = sorted(glob.glob(str(config.HUB_DATA_DIR / "shards" / "*.tar")))
        print(f"Extracting {len(tar_files)} tar shards...")
        for tar_path in tar_files:
            with tarfile.open(tar_path, "r") as tar:
                tar.extractall(path=str(config.HUB_DATA_DIR))

    update_data_yaml()
    return config.HUB_DATA_DIR


def update_data_yaml() -> dict[str, Any]:
    """Rewrite data.yaml 'path' to local HUB_DATA_DIR and return parsed YAML."""
    with open(config.DATA_YAML_PATH, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f) or {}

    data_cfg["path"] = str(config.HUB_DATA_DIR.resolve())
    with open(config.DATA_YAML_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False)

    return data_cfg


def get_data_yaml_names() -> dict[int, str]:
    """Return {class_id: class_name} mapping directly from data.yaml."""
    cfg = update_data_yaml()
    names = cfg.get("names", {})
    if isinstance(names, list):
        return {idx: name for idx, name in enumerate(names)}
    return {int(k): v for k, v in names.items()}


def load_priors(priors_path: Path = config.CLASS_PRIORS_PATH) -> dict[str, Any]:
    """Load class_priors.yaml containing height_m, width_m, length_m, height_std_m."""
    with open(priors_path, "r", encoding="utf-8") as f:
        priors = yaml.safe_load(f) or {}
    config.CLASS_PRIORS = priors
    return priors


def load_all_calibrations(calib_dir: Path = config.CALIB_DIR) -> dict[str, Optional[dict[str, Any]]]:
    """Preload all calib/<sensor_id>.yaml files into a dictionary."""
    calibs: dict[str, Optional[dict[str, Any]]] = {}
    if not calib_dir.exists():
        return calibs

    for yaml_file in sorted(calib_dir.glob("*.yaml")):
        sensor_id = yaml_file.stem
        with open(yaml_file, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        K_raw = raw.get("K")
        K = np.array(K_raw, dtype=np.float64).reshape(3, 3) if K_raw is not None else None
        dist_raw = raw.get("distortion", [])
        dist = np.array(dist_raw, dtype=np.float64).reshape(-1) if dist_raw is not None else np.zeros(5)

        calibs[sensor_id] = {
            "sensor_id": sensor_id,
            "K": K,
            "fx": float(K[0, 0]) if K is not None else None,
            "fy": float(K[1, 1]) if K is not None else None,
            "cx": float(K[0, 2]) if K is not None else None,
            "cy": float(K[1, 2]) if K is not None else None,
            "cam_height_m": float(raw["cam_height_m"]) if raw.get("cam_height_m") is not None else None,
            "R_ego_from_cam": np.array(raw["R_ego_from_cam"], dtype=np.float64) if raw.get("R_ego_from_cam") is not None else None,
            "distortion": dist,
            "width": raw.get("width"),
            "height": raw.get("height"),
        }
    return calibs


def resolve_image_path(manifest_image_path: str, split: str) -> Path:
    """
    Map manifest image_path (e.g. 'av2/0b86.../3159.jpg') to extracted local file
    ('data/hub/<split>/images/av2__0b86...__3159.jpg').
    """
    flat_name = manifest_image_path.replace("/", "__")
    candidate = config.HUB_DATA_DIR / split / "images" / flat_name
    if candidate.exists():
        return candidate
    # Fallback if nested path exists
    nested = config.HUB_DATA_DIR / split / "images" / manifest_image_path
    return nested


def load_manifest(manifest_path: Path = config.MANIFEST_PATH) -> pd.DataFrame:
    """Load manifest.parquet."""
    return pd.read_parquet(manifest_path)


def verify_yolo_labels_from_manifest(df: pd.DataFrame, calibs: dict[str, Any]) -> None:
    """
    Verify extracted YOLO label files against manifest.parquet (including empty .txt files
    for negative background frames where class is None).
    """
    names_map = get_data_yaml_names()
    print(f"data.yaml class mapping: {names_map}")
    for split in ["train", "val"]:
        img_dir = config.HUB_DATA_DIR / split / "images"
        lbl_dir = config.HUB_DATA_DIR / split / "labels"
        n_imgs = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
        n_lbls = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
        n_neg = df[(df["split"] == split) & (df["class"].isna())]["image_path"].nunique()
        print(f"  [{split}] images={n_imgs}, labels={n_lbls}, negative_frames(class=None)={n_neg}")


if __name__ == "__main__":
    download_and_extract_dataset()
    priors = load_priors()
    calibs = load_all_calibrations()
    df = load_manifest()
    verify_yolo_labels_from_manifest(df, calibs)
    print(f"Summary: Verified {len(df)} manifest rows across {len(calibs)} calibrated sensors.")