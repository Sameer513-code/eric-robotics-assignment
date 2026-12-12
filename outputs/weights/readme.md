# Model Checkpoints (`outputs/weights/`)

Large `.pt` and `.onnx` model binaries are hosted on GitHub Releases to keep the repository lightweight.

Download all pretrained and quantized checkpoints from the **[v1.0-weights Release](https://github.com/Sameer513-code/eric-robotics-assignment/releases/tag/v1.0-weights)** and place them directly inside this `outputs/weights/` directory before running `infer.py` or `benchmark.py`:

* `yolov8n_img640_ep50_best.pt` — YOLOv8n FP32 PyTorch (`640×640`)
* `yolov8n_img960_ep50_best.pt` — YOLOv8n FP32 PyTorch (`960×960`)
* `yolov8s_img960_ep50_best.pt` — YOLOv8s FP32 PyTorch (`960×960`)
* `yolov8n_img640_ep50_int8_static.onnx` — Static INT8 ONNX (`640×640`)
* `yolov8n_img960_ep50_int8_static.onnx` — Static INT8 ONNX (`960×960`)
* `yolov8s_img960_ep50_int8_static.onnx` — Static INT8 ONNX (`960×960`)