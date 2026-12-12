"""
optimize.py
Exports a trained YOLOv8 checkpoint to FP32 ONNX and applies ONNX Runtime static INT8
quantization using a CalibrationDataReader built from ~200 validation images.
Falls back to dynamic quantization only if static quantization fails on an unsupported operator.

Formulas & Geometry Overview (plain language):
- Static INT8 quantization maps 32-bit floating-point weights and activations into 8-bit integers
  using scale (S) and zero-point (Z_p) parameters calibrated across ~200 representative validation
  frames: q = round(x / S) + Z_p.
- Unlike dynamic quantization (which leaves Conv2D activations in FP32), static quantization
  quantizes both weights and convolutional activations, yielding substantial CPU speedups and
  ~4x smaller model size while preserving bounding-box coordinates for depth estimation.
"""

import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO

import config


class YoloCalibrationDataReader(CalibrationDataReader):
    """Feeds preprocessed NCHW float32 validation frames to ONNX Runtime static quantizer."""

    def __init__(self, image_paths: list[Path], input_name: str, imgsz: int):
        self.image_paths = image_paths
        self.input_name = input_name
        self.imgsz = imgsz
        self._iter = iter(self.image_paths)

    def _preprocess(self, img_path: Path) -> np.ndarray:
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        blob = img.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))  # HWC -> CHW
        return np.expand_dims(blob, axis=0)   # CHW -> NCHW (1, 3, H, W)

    def get_next(self) -> Optional[dict[str, np.ndarray]]:
        try:
            img_path = next(self._iter)
            return {self.input_name: self._preprocess(img_path)}
        except StopIteration:
            return None

    def rewind(self) -> None:
        self._iter = iter(self.image_paths)


def export_and_quantize(
    pt_weights_path: Path,
    imgsz: int = 640,
    num_calib: int = config.CALIBRATION_SAMPLES,
) -> dict[str, Path]:
    """Export PT -> FP32 ONNX -> Static INT8 ONNX (with Dynamic INT8 fallback)."""
    pt_weights_path = Path(pt_weights_path)
    stem = pt_weights_path.stem.replace("_best", "")

    print("\n" + "=" * 80)
    print(f"EXPORTING & QUANTIZING: {pt_weights_path.name} (imgsz={imgsz})")
    print("=" * 80)

    # 1. Export FP32 ONNX via Ultralytics
    model = YOLO(str(pt_weights_path))
    exported_onnx_str = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=17,
        simplify=True,
        dynamic=False,
    )
    fp32_onnx_path = config.WEIGHTS_DIR / f"{stem}_fp32.onnx"
    shutil.copy2(exported_onnx_str, fp32_onnx_path)
    print(f"[1/3] Exported FP32 ONNX: {fp32_onnx_path} ({fp32_onnx_path.stat().st_size / 1e6:.2f} MB)")

    # 2. Pre-process ONNX graph for quantization shape inference
    prep_onnx_path = config.PROJECT_ROOT / f"{stem}_prep.onnx"
    quant_pre_process(
        input_model_path=str(fp32_onnx_path),
        output_model_path=str(prep_onnx_path),
        skip_symbolic_shape=False,
    )

    # Inspect input tensor name
    onnx_model = onnx.load(str(prep_onnx_path))
    input_name = onnx_model.graph.input[0].name

    # Gather ~200 validation images for static activation calibration
    val_images = sorted((config.HUB_DATA_DIR / "val" / "images").glob("*.jpg"))[:num_calib]
    print(f"[2/3] Built CalibrationDataReader with {len(val_images)} validation images (input='{input_name}')...")

    int8_onnx_path = config.WEIGHTS_DIR / f"{stem}_int8_static.onnx"
    quant_mode_used = "static_int8"

    try:
        calib_reader = YoloCalibrationDataReader(val_images, input_name=input_name, imgsz=imgsz)
        # Exclude final detection head / sigmoid / concat nodes to prevent box-coordinate collapse
        nodes_to_exclude = [
            node.name for node in onnx_model.graph.node
            if any(k in node.name.lower() for k in ["dfl", "cv2", "cv3", "detect", "sigmoid", "softmax"])
        ]
        quantize_static(
            model_input=str(prep_onnx_path),
            model_output=str(int8_onnx_path),
            calibration_data_reader=calib_reader,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            nodes_to_exclude=nodes_to_exclude,
        )
        print(f"[3/3] Static INT8 ONNX saved: {int8_onnx_path} ({int8_onnx_path.stat().st_size / 1e6:.2f} MB)")
    except Exception as exc:
        print(f"WARNING: Static quantization failed ({exc}). Falling back to dynamic INT8 quantization "
              "(note: dynamic quantization leaves Conv2D activations in FP32 and is weaker for CNNs).")
        int8_onnx_path = config.WEIGHTS_DIR / f"{stem}_int8_dynamic.onnx"
        quantize_dynamic(
            model_input=str(prep_onnx_path),
            model_output=str(int8_onnx_path),
            weight_type=QuantType.QUInt8,
        )
        quant_mode_used = "dynamic_int8_fallback"
        print(f"[3/3] Dynamic INT8 fallback saved: {int8_onnx_path} ({int8_onnx_path.stat().st_size / 1e6:.2f} MB)")

    print(f"\nSummary: Exported FP32 ONNX and {quant_mode_used} ONNX into {config.WEIGHTS_DIR}.")
    return {
        "pt": pt_weights_path,
        "fp32_onnx": fp32_onnx_path,
        "int8_onnx": int8_onnx_path,
        "quant_mode": quant_mode_used,
    }


if __name__ == "__main__":
    # Automatically pick the first trained checkpoint in WEIGHTS_DIR if run standalone
    ckpts = sorted(config.WEIGHTS_DIR.glob("*_best.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No *_best.pt checkpoints found in {config.WEIGHTS_DIR}. Run train.py first.")
    target_ckpt = ckpts[0]
    inferred_imgsz = 960 if "img960" in target_ckpt.stem else 640
    export_and_quantize(target_ckpt, imgsz=inferred_imgsz)