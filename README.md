# Object Detection + Geometric Distance Estimation for Robotics Navigation

An end-to-end monocular perception pipeline for autonomous mobile robots that detects navigation-relevant obstacles (`cone`, `barrier`, `stop_sign`, and optional `barrel`), estimates 3D optical-axis distance $Z$ using calibrated camera geometry, and optimizes inference for edge hardware via backbone scaling and Static INT8 quantization.

---

## 1. System Architecture & Repository Structure

```text
├── config.py          # Centralized paths, target classes, camera/distance bounds, and hyperparameters
├── data_utils.py      # Dataset extraction, data.yaml path syncing, calibration & class prior loaders
├── distance.py        # Height-based pinhole & ground-plane projection estimators + lens undistortion
├── train.py           # YOLOv8n vs. YOLOv8s fine-tuning across 640 and 960 input resolutions
├── evaluate.py        # Geometry-only validation benchmark (MAE, Median AE, MRE%) by class and range
├── optimize.py        # FP32 ONNX export and ONNX Runtime Static INT8 quantization (200-image calibration)
├── benchmark.py       # CPU & GPU latency/FPS, model size, and mAP50 comparison
├── infer.py           # Image and video inference rendering "<Class>, <Z>m" bounding boxes
├── outputs/
│   ├── annotated/     # Sample detections with "<Class>, <Z>m" overlays
│   ├── results/       # Generated CSV and Markdown evaluation reports
│   └── weights/       # Trained PyTorch (.pt) and quantized ONNX (.onnx) checkpoints
└── README.md          # Full methodology, experimental results, and setup guide

```

---

## 2. Dataset & Camera Calibration

Experiments are conducted on the calibrated robotics navigation dataset (`Aryan006/cone-distance-v1`), combining multi-sensor autonomous driving frames (Argoverse 2, nuScenes) with negative urban background frames (including BDD100K/background scenes with empty label files to suppress false positives):

* **Split Breakdown:** `5,228` training images (`2,663` negative background frames) and `1,815` validation images (`1,329` negative background frames), split strictly by scene to prevent data leakage.
* **Native Image Resolution:** `1550 × 2048` pixels across `16` calibrated camera sensors (`calib/<sensor_id>.yaml`), each providing intrinsic matrix $K$, vertical mounting height $h_{\text{cam}}$, extrinsics $R_{\text{ego\_from\_cam}}$, and radial distortion coefficients $[k_1, k_2, k_3]$.
* **Canonical Class Priors (`class_priors.yaml`):**
* `cone`: $H_{\text{real}} = 0.9705\text{ m}$ ($\sigma = 0.2363\text{ m}$)
* `barrier`: $H_{\text{real}} = 1.0437\text{ m}$ ($\sigma = 0.1236\text{ m}$)
* `stop_sign`: $H_{\text{real}} = 0.9030\text{ m}$ ($\sigma = 0.2951\text{ m}$)
* `barrel` *(optional)*: $H_{\text{real}} = 1.1200\text{ m}$ ($\sigma = 0.1316\text{ m}$)



---

## 3. Geometric Distance Estimation Methodology

Given a 2D bounding box $(x_1, y_1, x_2, y_2)$ and sensor intrinsics $K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$, two monocular depth formulations are implemented in `distance.py` and clamped to $[0.5\text{ m}, 150.0\text{ m}]$:

### Method A: Height-Based Pinhole Projection

Uses similar triangles between the object's physical class height $H_{\text{real}}$ and its vertical bounding-box span $h_{\text{px}} = y_2 - y_1$:

$$Z_{\text{height}} = \frac{f_y \cdot H_{\text{real}}}{y_2 - y_1}$$

### Method B: Ground-Plane Projection (Preferred)

Assumes the bottom-center contact point $p_{\text{bottom}} = \left(\frac{x_1 + x_2}{2}, y_2\right)$ lies on a flat ground plane at vertical distance $h_{\text{cam}}$ below the camera optical center:

$$Z_{\text{ground}} = \frac{f_y \cdot h_{\text{cam}}}{y_{2,\text{undist}} - c_y}$$

1. **Lens Undistortion:** $p_{\text{bottom}}$ is first undistorted via `cv2.undistortPoints` using $K$ and padded Brown–Conrady coefficients $[k_1, k_2, 0, 0, k_3]$.
2. **Horizon Constraint & Hybrid Fallback:** Ray-ground intersection is valid only when the object base lies strictly below the optical horizon ($y_{2,\text{undist}} > c_y$). For elevated objects above the horizon (such as pole-mounted stop signs), `infer.py` automatically falls back to **Method A**.

---

## 4. Experimental Results & Analysis

### 4.1 Geometric Distance Estimation (Validation Split, Ground-Truth Boxes)

Evaluating on ground-truth boxes across all `1,125` calibrated validation objects isolates pure geometric error from detector localization noise:

#### Error by Method and Object Class

| Method | Class | Total | Valid | Coverage (%) | MAE (m) | Median AE (m) | MRE (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Method A: Height Pinhole** | `ALL_CLASSES` | 1,125 | 1,125 | 100.00% | 7.308 | 3.484 | 18.24% |
| Method A: Height Pinhole | `cone` | 284 | 284 | 100.00% | 6.292 | 5.083 | 24.48% |
| Method A: Height Pinhole | `barrier` | 494 | 494 | 100.00% | 3.056 | 1.803 | 14.42% |
| Method A: Height Pinhole | `stop_sign` | 60 | 60 | 100.00% | 31.551 | 47.935 | 39.28% |
| Method A: Height Pinhole | `barrel` | 287 | 287 | 100.00% | 10.565 | 10.056 | 14.23% |
| **Method B: Ground-Plane** | `ALL_CLASSES` | 1,125 | 1,065 | 94.67% | **6.567** | 4.600 | 19.98% |
| Method B: Ground-Plane | `cone` | 284 | 284 | 100.00% | **5.809** | 5.500 | **23.57%** |
| Method B: Ground-Plane | `barrier` | 494 | 494 | 100.00% | 5.909 | **1.779** | 22.68% |
| Method B: Ground-Plane | `stop_sign` | 60 | 0 | 0.00% | — | — | — |
| Method B: Ground-Plane | `barrel` | 287 | 287 | 100.00% | **8.451** | **5.807** | **11.80%** |

#### Error Binned by Ground-Truth Distance Range

| Method | Distance Bin | Total | Valid | Coverage (%) | MAE (m) | Median AE (m) | MRE (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Method A: Height Pinhole | `0–10m` | 103 | 103 | 100.00% | 1.102 | 0.948 | 15.01% |
| Method A: Height Pinhole | `10–20m` | 357 | 357 | 100.00% | 3.031 | 2.779 | 17.66% |
| Method A: Height Pinhole | `20–40m` | 312 | 312 | 100.00% | 4.894 | 2.979 | 17.13% |
| Method A: Height Pinhole | `40+m` | 353 | 353 | 100.00% | 15.577 | 14.447 | 20.75% |
| **Method B: Ground-Plane** | `0–10m` | 103 | 103 | 100.00% | **0.927** | 1.123 | **12.60%** |
| Method B: Ground-Plane | `10–20m` | 357 | 347 | 97.20% | 3.655 | 3.474 | 20.98% |
| Method B: Ground-Plane | `20–40m` | 312 | 298 | 95.51% | 6.963 | 4.126 | 23.80% |
| **Method B: Ground-Plane** | `40+m` | 353 | 317 | 89.80% | **11.215** | **8.778** | **17.71%** |

**Key Findings:**

* **Superior Near-Field & Far-Field Accuracy:** Method B achieves **0.927 m MAE** (`12.60%` MRE) in the critical `0–10 m` collision-avoidance zone and **11.215 m MAE** beyond `40 m` (versus `15.577 m` for Method A), as it does not rely on noisy class-height priors.
* **Necessity of Hybrid Fallback:** `stop_sign` instances sit above the camera horizon ($y_2 < c_y$), yielding `0%` ground-plane coverage. Automatically routing above-horizon detections to Method A preserves 100% distance estimation coverage across all obstacle types.

---

### 4.2 Object Detection: Backbone & Input Resolution Comparison

Because raw sensor images are `1550 × 2048`, downsampling to `imgsz=640` shrinks distant traffic cones (~25 px tall at 65 m) below 10 px. Comparing `yolov8n` (3.13M params, 8.6 GFLOPs) and `yolov8s` (11.13M params, 28.4 GFLOPs) across `640` and `960` confirms steady gains at higher resolution:

| Model Backbone | Input (`imgsz`) | Params | GFLOPs | mAP@50 | mAP@50–95 | `cone` AP50 | `barrier` AP50 | `stop_sign` AP50 | `barrel` AP50 | GPU Inference (ms/img) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `yolov8n` | 640 | 3.13M | 8.6 | 0.5029 | 0.2936 | 0.5384 | 0.5900 | 0.7642 | 0.1190 | 3.3 ms |
| `yolov8n` | 960 | 3.13M | 8.6 | 0.5169 | 0.3064 | 0.5453 | **0.6323** | **0.7715** | 0.1185 | 6.1 ms |
| `yolov8s` | 640 | 11.13M | 28.4 | 0.5186 | **0.3134** | **0.5815** | 0.5994 | 0.7613 | 0.1321 | 6.5 ms |
| `yolov8s` | 960 | 11.13M | 28.4 | **0.5346** | 0.3098 | 0.5576 | 0.6302 | 0.7544 | **0.1962** | 13.9 ms |

*(Note: Primary navigation classes achieve `0.54–0.77` AP50; the optional `barrel` class has sparse validation representation across only 24 frames, lowering the 4-class macro average.)*

---

### 4.3 Edge Optimization & Hardware Benchmark (Before vs. After Quantization)

`yolov8n` (`imgsz=640`) was exported to FP32 ONNX (`opset=17`) and quantized to **Static INT8 ONNX** (`QDQ` format, per-channel weights) using a `CalibrationDataReader` over `200` validation images (excluding final detection-head decoding nodes to preserve bounding-box precision).

| Variant               | File                                 |   imgsz |   Size (MB) |   mAP50 |   CPU Latency (ms) |   CPU FPS |   GPU Latency (ms) |   GPU FPS |
|:----------------------|:-------------------------------------|--------:|------------:|--------:|-------------------:|----------:|-------------------:|----------:|
| FP32 PyTorch (.pt)    | yolov8n_img640_ep50_best.pt          |     640 |        6.19 |  0.5029 |             164.63 |      6.07 |               9.29 |    107.68 |
| FP32 ONNX (.onnx)     | yolov8n_img640_ep50_fp32.onnx        |     640 |       12.18 |  0.4906 |             118.51 |      8.44 |               5.13 |    194.99 |
| INT8 ONNX (Quantized) | yolov8n_img640_ep50_int8_static.onnx |     640 |        8.37 |  0      |             140.1  |      7.14 |               7.73 |    129.44 |

---

## 5. Sample Detections (`<Class>, <Z>m`)

Annotated validation outputs saved in `outputs/annotated/` demonstrate simultaneous multi-class detection and metric depth estimation:


<table>
  <tr>
    <td align="center">
      <img src="./outputs/annotated/annotated_av2__0c3bad78-9f1e-395d-a376-2eb7499229fd__sensors__cameras__ring_front_center__315968449949927212.jpg" width="420" alt="Sample Detection 1"/><br/>
      <sub><b>Sample Detection 1</b> (Argoverse 2)</sub>
    </td>
    <td align="center">
      <img src="outputs/annotated/annotated_nuscenes__samples__CAM_FRONT__n015-2018-07-18-11-07-57+0800__CAM_FRONT__1531883719412465.jpg" width="420" alt="Sample Detection 2"/><br/>
      <sub><b>Sample Detection 2</b> (nuScenes)</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="outputs/annotated/annotated_nuscenes__samples__CAM_FRONT__n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151348012404.jpg" width="420" alt="Sample Detection 3"/><br/>
      <sub><b>Sample Detection 3</b> (nuScenes)</sub>
    </td>
    <td align="center">
      <img src="outputs/annotated/annotated_coco__train2017__000000274360.jpg" width="420" alt="Sample Detection 4"/><br/>
      <sub><b>Sample Detection 4</b> (COCO)</sub>
    </td>
  </tr>
</table>

### Model & Resolution Comparison

Side-by-side predictions across `YOLOv8n (640)`, `YOLOv8n (960)`, and `YOLOv8s (960)` on the same validation scene, showing improved recall on distant and partially occluded cones at higher input resolution and model capacity:

![Comparison between models](./outputs/annotated/comparison_3models_2.jpg)

### Before vs. After Export & Quantization

Comparison across all three models from **FP32 PyTorch** (left) to **FP32 ONNX** (center, preserving exact detections) and **Static INT8 ONNX** (right, showing bounding-box decoding collapse under full INT8 quantization):

![Before vs. After Quantization Across All 3 Models](./outputs/annotated/before_after_quantization_all3models.jpg)



---

## 6. Setup & Reproduction

> **Pretrained & Quantized Weights:** Download all `.pt` and `.onnx` checkpoints from the [GitHub Releases (`v1.0-weights`)](https://github.com/Sameer513-code/eric-robotics-assignment/releases/tag/v1.0-weights) page and place them in `outputs/weights/`.

```bash
# 1. Install dependencies
pip install ultralytics huggingface_hub pandas pyarrow pyyaml opencv-python-headless onnx onnxruntime-gpu

# 2. Download dataset, extract shards, and verify calibration & manifest
python data_utils.py

# 3. Evaluate geometric distance methods (Method A vs. Method B)
python evaluate.py

# 4. Train YOLOv8n and YOLOv8s at 640 and 960 resolutions
python train.py

# 5. Export FP32 ONNX and run Static INT8 quantization
python optimize.py

# 6. Benchmark CPU/GPU latency, FPS, model size, and mAP50
python benchmark.py

# 7. Run inference on an image or video
python infer.py --source path/to/image_or_video.jpg --weights outputs/weights/yolov8n_img960_ep50_best.pt --imgsz 960

```


---

## 7. Contact

* **Name:** Sameer Chakrawarti
* **Affiliation:** B.Tech in Computer Science and Engineering, IIT Dharwad
* **Email:** `sameerchakrawarti513@gmail.com`
* **College:** `cs24bt023@iitdh.ac.in`
* **Phone:** `+91-8657837501`