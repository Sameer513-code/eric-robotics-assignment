"""
distance.py
Implements monocular geometric distance estimation along the camera optical axis (Z).

Formulas & Geometry Overview (plain language):
1. Method A — Height-Based Pinhole (`estimate_distance_height`):
   Uses similar triangles between the camera sensor and the 3D world:
       Z = (fy * H_real) / h_px
   where `fy = K[1][1]` is the vertical focal length in pixels, `H_real` is the canonical
   physical height of the detected class from class_priors.yaml, and `h_px = y2 - y1` is
   the bounding box height in pixels.

2. Method B — Ground-Plane Projection (`estimate_distance_ground_plane`, preferred):
   Assumes the bottom-center of the bounding box `(x_center, y2)` rests on a flat ground plane
   at vertical distance `cam_height_m` below the camera optical center:
       Z = (fy * cam_height_m) / (y2_undistorted - cy)
   where `cy = K[1][2]` is the vertical principal point (horizon line). If `use_undistortion=True`,
   `(x_center, y2)` is first radial/tangential undistorted via `cv2.undistortPoints` using `K`
   and `distortion`, then projected back to pixel coordinates `y2_undist = y_norm * fy + cy`.
   Valid only when the object base lies strictly below the horizon (`y2_undist > cy`).

Both methods clamp valid results to `[MIN_DISTANCE_M, MAX_DISTANCE_M]` (0.5 m to 150.0 m)
and return `None` for invalid geometry or uncalibrated sensors.
"""

from typing import Any, Optional, Sequence
import cv2
import numpy as np

import config


def clamp_distance(
    z_m: Optional[float],
    min_m: float = config.MIN_DISTANCE_M,
    max_m: float = config.MAX_DISTANCE_M,
) -> Optional[float]:
    """Clamp distance to a physically valid range [min_m, max_m], or return None if invalid."""
    if z_m is None or not np.isfinite(z_m) or z_m <= 0.0:
        return None
    if z_m < min_m or z_m > max_m:
        return float(np.clip(z_m, min_m, max_m))
    return float(z_m)


def undistort_pixel_point(
    u: float,
    v: float,
    K: np.ndarray,
    distortion: Optional[np.ndarray],
) -> tuple[float, float]:
    """
    Undistort a single 2D pixel coordinate (u, v) using camera matrix K and distortion
    coefficients, returning undistorted pixel coordinates (u_undist, v_undist).
    """
    if distortion is None or len(distortion) == 0 or np.allclose(distortion, 0.0):
        return float(u), float(v)

    d = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if len(d) == 3:
        d = np.array([d[0], d[1], 0.0, 0.0, d[2]], dtype=np.float64)
    elif len(d) < 4:
        d = np.pad(d, (0, 5 - len(d)), mode="constant")

    pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
    # P=K returns coordinates directly in pixel space rather than normalized camera plane
    undist_pts = cv2.undistortPoints(pts, cameraMatrix=K, distCoeffs=d, P=K)
    u_undist, v_undist = undist_pts[0, 0]
    return float(u_undist), float(v_undist)


def estimate_distance_height(
    bbox_xyxy: Sequence[float],
    class_name: str,
    calib: Optional[dict[str, Any]],
    class_priors: Optional[dict[str, Any]] = None,
) -> Optional[float]:
    """
    Method A: Height-based pinhole model:
        Z = (fy * H_real) / (y2 - y1)
    """
    if calib is None or calib.get("fy") is None:
        return None

    priors = class_priors if class_priors is not None else config.CLASS_PRIORS
    cls_info = priors.get(class_name)
    if cls_info is None or "height_m" not in cls_info:
        return None

    x1, y1, x2, y2 = map(float, bbox_xyxy)
    h_px = y2 - y1
    if h_px <= 1.0:
        return None

    fy = float(calib["fy"])
    h_real = float(cls_info["height_m"])
    z_m = (fy * h_real) / h_px
    return clamp_distance(z_m)


def estimate_distance_ground_plane(
    bbox_xyxy: Sequence[float],
    calib: Optional[dict[str, Any]],
    use_undistortion: bool = config.USE_UNDISTORTION,
) -> Optional[float]:
    """
    Method B (preferred): Ground-plane projection model:
        Z = (fy * cam_height_m) / (y2 - cy)
    Only valid when the object bottom edge lies below the horizon (y2 > cy).
    """
    if calib is None:
        return None

    K = calib.get("K")
    fy = calib.get("fy")
    cy = calib.get("cy")
    cam_height_m = calib.get("cam_height_m")

    if K is None or fy is None or cy is None or cam_height_m is None or cam_height_m <= 0.0:
        return None

    x1, y1, x2, y2 = map(float, bbox_xyxy)
    u_bottom = 0.5 * (x1 + x2)
    v_bottom = y2

    if use_undistortion:
        _, v_bottom = undistort_pixel_point(u_bottom, v_bottom, K, calib.get("distortion"))

    dy = v_bottom - float(cy)
    if dy <= 1e-3:
        # Bottom edge is at or above camera horizon; ray does not intersect ground plane
        return None

    z_m = (float(fy) * float(cam_height_m)) / dy
    return clamp_distance(z_m)


def estimate_both_methods(
    bbox_xyxy: Sequence[float],
    class_name: str,
    calib: Optional[dict[str, Any]],
    class_priors: Optional[dict[str, Any]] = None,
    use_undistortion: bool = config.USE_UNDISTORTION,
) -> dict[str, Optional[float]]:
    """Compute both Method A (height) and Method B (ground-plane) distances."""
    return {
        "z_height_m": estimate_distance_height(bbox_xyxy, class_name, calib, class_priors),
        "z_ground_m": estimate_distance_ground_plane(bbox_xyxy, calib, use_undistortion),
    }


if __name__ == "__main__":
    # Quick sanity check using sample av2 calibration values
    sample_calib = {
        "K": np.array([[1778.04, 0.0, 777.35], [0.0, 1778.04, 1016.23], [0.0, 0.0, 1.0]]),
        "fy": 1778.04,
        "cy": 1016.23,
        "cam_height_m": 1.563,
        "distortion": np.array([-0.2413, -0.2122, 0.3272]),
    }
    sample_priors = {"cone": {"height_m": 0.9705}}
    # Box at ~15m distance: y2 ~ 1016.23 + (1778.04 * 1.563 / 15) = 1201.5, h_px ~ (1778.04 * 0.9705 / 15) = 115.0
    test_box = [750.0, 1086.5, 800.0, 1201.5]
    res = estimate_both_methods(test_box, "cone", sample_calib, sample_priors)
    print(f"Summary: Sanity check for 15.0m synthetic cone -> {res}")