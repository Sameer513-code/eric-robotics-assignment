"""
evaluate.py
Evaluates geometric distance estimation accuracy (Method A: Height-Based Pinhole vs
Method B: Ground-Plane Projection) on the validation split using ground-truth boxes,
isolating pure geometric accuracy from detector localization noise.

Formulas & Geometry Overview (plain language):
- Compares Z_pred from Method A (Z = fy * H_real / h_px) and Method B
  (Z = fy * cam_height_m / (y2_undist - cy)) against ground-truth optical depth `gt_distance_m`.
- Computes:
    * MAE (Mean Absolute Error) = mean(|Z_pred - Z_gt|) in meters
    * Median AE = median(|Z_pred - Z_gt|) in meters
    * Mean Relative Error (MRE %) = mean(|Z_pred - Z_gt| / Z_gt) * 100
  grouped by method, object class, and distance range bins (0-10m, 10-20m, 20-40m, 40+m).
"""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from ultralytics import YOLO

import config
from data_utils import load_all_calibrations, load_manifest, load_priors
from distance import estimate_distance_ground_plane, estimate_distance_height

DISTANCE_BINS = [0.0, 10.0, 20.0, 40.0, float("inf")]
DISTANCE_LABELS = ["0-10m", "10-20m", "20-40m", "40+m"]


def compute_error_stats(df_sub: pd.DataFrame, pred_col: str) -> dict:
    """Calculate MAE, Median AE, MRE (%), and valid sample coverage for a prediction column."""
    valid = df_sub.dropna(subset=[pred_col, "gt_distance_m"]).copy()
    n_total = len(df_sub)
    n_valid = len(valid)
    if n_valid == 0:
        return {
            "n_total": n_total,
            "n_valid": 0,
            "coverage_pct": 0.0,
            "MAE_m": np.nan,
            "Median_AE_m": np.nan,
            "MRE_pct": np.nan,
        }

    abs_err = np.abs(valid[pred_col] - valid["gt_distance_m"])
    rel_err = (abs_err / valid["gt_distance_m"]) * 100.0

    return {
        "n_total": int(n_total),
        "n_valid": int(n_valid),
        "coverage_pct": round((n_valid / max(n_total, 1)) * 100.0, 2),
        "MAE_m": round(float(abs_err.mean()), 3),
        "Median_AE_m": round(float(abs_err.median()), 3),
        "MRE_pct": round(float(rel_err.mean()), 2),
    }


def evaluate_geometry_on_val() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Method A and Method B across all calibrated val objects and save CSV + Markdown."""
    priors = load_priors()
    calibs = load_all_calibrations()
    df = load_manifest()

    # Filter to validation split, positive objects, and rows with valid gt_distance_m
    val_df = df[
        (df["split"] == "val")
        & (df["class"].notna())
        & (df["gt_distance_m"].notna())
        & (df["gt_distance_m"] > 0)
    ].copy()

    z_height_preds = []
    z_ground_preds = []

    for row in val_df.itertuples(index=False):
        bbox = (row.x1, row.y1, row.x2, row.y2)
        calib = calibs.get(row.sensor_id)  # Returns None for coco_unknown
        z_h = estimate_distance_height(bbox, row._4, calib, priors)  # row._4 is 'class'
        z_g = estimate_distance_ground_plane(bbox, calib, use_undistortion=config.USE_UNDISTORTION)
        z_height_preds.append(z_h)
        z_ground_preds.append(z_g)

    val_df["z_height_m"] = z_height_preds
    val_df["z_ground_m"] = z_ground_preds
    val_df["dist_bin"] = pd.cut(
        val_df["gt_distance_m"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        right=False,
    )

    methods = [
        ("Method A: Height Pinhole", "z_height_m"),
        ("Method B: Ground-Plane", "z_ground_m"),
    ]

    # 1. Per-method & per-class breakdown
    class_rows = []
    for method_name, col in methods:
        # Overall across all classes
        overall_stats = compute_error_stats(val_df, col)
        class_rows.append({"method": method_name, "class": "ALL_CLASSES", **overall_stats})

        # Individual classes (cone, barrier, stop_sign, barrel)
        for cls_name in config.ALL_EVAL_CLASSES:
            sub = val_df[val_df["class"] == cls_name]
            stats = compute_error_stats(sub, col)
            class_rows.append({"method": method_name, "class": cls_name, **stats})

    df_class_metrics = pd.DataFrame(class_rows)

    # 2. Binned by distance range (0-10m, 10-20m, 20-40m, 40+m)
    bin_rows = []
    for method_name, col in methods:
        for bin_label in DISTANCE_LABELS:
            sub = val_df[val_df["dist_bin"] == bin_label]
            stats = compute_error_stats(sub, col)
            bin_rows.append({"method": method_name, "distance_bin": bin_label, **stats})

    df_bin_metrics = pd.DataFrame(bin_rows)

    # Save CSVs & Markdown report to Google Drive
    class_csv = config.RESULTS_DIR / "distance_metrics.csv"
    bin_csv = config.RESULTS_DIR / "distance_metrics_by_range.csv"
    md_path = config.RESULTS_DIR / "distance_metrics.md"

    df_class_metrics.to_csv(class_csv, index=False)
    df_bin_metrics.to_csv(bin_csv, index=False)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Geometric Distance Estimation Evaluation (Validation Split)\n\n")
        f.write("## 1. Error by Method and Object Class\n\n")
        f.write(df_class_metrics.to_markdown(index=False) + "\n\n")
        f.write("## 2. Error Binned by Ground-Truth Distance Range\n\n")
        f.write(df_bin_metrics.to_markdown(index=False) + "\n")

    print("\n" + "=" * 80)
    print("DISTANCE ESTIMATION METRICS (BY CLASS)")
    print("=" * 80)
    print(df_class_metrics.to_markdown(index=False))

    print("\n" + "=" * 80)
    print("DISTANCE ESTIMATION METRICS (BY DISTANCE BIN)")
    print("=" * 80)
    print(df_bin_metrics.to_markdown(index=False))

    print(f"\nSummary: Evaluated {len(val_df)} validation objects. Saved results to {class_csv} and {md_path}.")
    return df_class_metrics, df_bin_metrics


def evaluate_detector_map(weights_path: Path, imgsz: int = 960) -> dict:
    """Run Ultralytics validation on a saved checkpoint to log mAP50 and mAP50-95."""
    model = YOLO(str(weights_path))
    metrics = model.val(data=str(config.DATA_YAML_PATH), imgsz=imgsz, split="val", device=config.DEVICE)
    return {
        "weights": weights_path.name,
        "imgsz": imgsz,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
    }


if __name__ == "__main__":
    evaluate_geometry_on_val()