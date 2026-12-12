"""
infer.py
Runs object detection + geometric distance estimation on an image or video file and
draws bounding boxes formatted strictly as "<Class>, <Z>m" (e.g. "Cone, 1.5m").

Formulas & Geometry Overview (plain language):
- Primary estimate uses Method B (Ground-Plane Projection):
      Z = (fy * cam_height_m) / (y2_undist - cy)
- Automatic fallback uses Method A (Height-Based Pinhole) if an object's base is above
  the horizon (e.g., an elevated stop sign pole):
      Z = (fy * H_real) / (y2 - y1)
"""

import argparse
from pathlib import Path
from typing import Any, Optional

import cv2
from ultralytics import YOLO

import config
from data_utils import load_all_calibrations, load_priors
from distance import estimate_distance_ground_plane, estimate_distance_height

CLASS_COLORS = {
    "cone": (0, 165, 255),       # Orange
    "barrier": (255, 144, 30),   # Blue-cyan
    "stop_sign": (0, 0, 255),    # Red
    "barrel": (0, 215, 255),     # Yellow
}


def format_class_display_name(raw_name: str) -> str:
    """Format 'stop_sign' -> 'Stop Sign', 'cone' -> 'Cone'."""
    return raw_name.replace("_", " ").title()


def infer_sensor_id_from_filename(file_path: Path, calibs: dict[str, Any]) -> str:
    """Match filename prefix (e.g. 'av2__0c3bad78-...') to calib sensor_id ('av2_0c3bad78_ring_front_center')."""
    stem = file_path.stem
    if stem.startswith("av2__"):
        parts = stem.split("__")
        if len(parts) >= 2:
            seq_short = parts[1].split("-")[0]
            candidate = f"av2_{seq_short}_ring_front_center"
            if candidate in calibs:
                return candidate
    if stem.startswith("nuscenes") and "nuscenes_cam_front" in calibs:
        return "nuscenes_cam_front"

    # Default to first available av2 calibration if running on external video/image
    for key in sorted(calibs.keys()):
        if key.startswith("av2_"):
            return key
    return next(iter(calibs.keys()))


def annotate_frame(
    frame,
    model: YOLO,
    calib: Optional[dict[str, Any]],
    priors: dict[str, Any],
    imgsz: int = 960,
    conf: float = config.CONF_THRESHOLD,
    include_barrel: bool = True,
):
    """Run detection on one BGR frame and draw '<Class>, <Z>m' bounding boxes."""
    results = model.predict(frame, imgsz=imgsz, conf=conf, device=config.DEVICE, verbose=False)[0]

    for box in results.boxes:
        cls_id = int(box.cls[0])
        raw_class = model.names[cls_id]
        if not include_barrel and raw_class == "barrel":
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # Prefer ground-plane projection; fall back to height-based pinhole if above horizon
        z_m = estimate_distance_ground_plane((x1, y1, x2, y2), calib, use_undistortion=config.USE_UNDISTORTION)
        if z_m is None:
            z_m = estimate_distance_height((x1, y1, x2, y2), raw_class, calib, priors)

        display_name = format_class_display_name(raw_class)
        label = f"{display_name}, {z_m:.1f}m" if z_m is not None else display_name

        color = CLASS_COLORS.get(raw_class, (0, 255, 0))
        ix1, iy1, ix2, iy2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), color, 2)

        # Draw readable filled label pill above box
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        text_y = max(iy1 - 8, th + 6)
        cv2.rectangle(frame, (ix1, text_y - th - 6), (ix1 + tw + 6, text_y + 4), color, -1)
        cv2.putText(frame, label, (ix1 + 3, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return frame


def run_inference(
    source_path: Path,
    weights_path: Path,
    sensor_id: Optional[str] = None,
    imgsz: int = 960,
    include_barrel: bool = True,
) -> Path:
    """Run inference on a single image or video and save annotated output to Google Drive."""
    priors = load_priors()
    calibs = load_all_calibrations()

    resolved_sensor = sensor_id or infer_sensor_id_from_filename(source_path, calibs)
    calib = calibs.get(resolved_sensor)
    print(f"Using calibration '{resolved_sensor}' for {source_path.name}")

    model = YOLO(str(weights_path))
    video_exts = {".mp4", ".avi", ".mov", ".mkv"}

    if source_path.suffix.lower() in video_exts:
        cap = cv2.VideoCapture(str(source_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = config.ANNOTATED_DIR / f"annotated_{source_path.stem}.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated = annotate_frame(frame, model, calib, priors, imgsz=imgsz, include_barrel=include_barrel)
            writer.write(annotated)
            frame_count += 1

        cap.release()
        writer.release()
        print(f"Summary: Annotated {frame_count} video frames -> {out_path}")
        return out_path
    else:
        frame = cv2.imread(str(source_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {source_path}")
        annotated = annotate_frame(frame, model, calib, priors, imgsz=imgsz, include_barrel=include_barrel)
        out_path = config.ANNOTATED_DIR / f"annotated_{source_path.name}"
        cv2.imwrite(str(out_path), annotated)
        print(f"Summary: Saved annotated image -> {out_path}")
        return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Object Detection + Distance Estimation inference.")
    parser.add_argument("--source", type=str, default="", help="Path to image or video (defaults to sample val image).")
    parser.add_argument("--weights", type=str, default="", help="Path to .pt or .onnx model weights.")
    parser.add_argument("--sensor-id", type=str, default="", help="Optional calibration sensor_id override.")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference resolution.")
    args = parser.parse_args()

    src = Path(args.source) if args.source else sorted((config.HUB_DATA_DIR / "val" / "images").glob("*.jpg"))[0]
    w_path = Path(args.weights) if args.weights else sorted(config.WEIGHTS_DIR.glob("*_best.pt"))[0]
    run_inference(src, w_path, sensor_id=args.sensor_id or None, imgsz=args.imgsz)