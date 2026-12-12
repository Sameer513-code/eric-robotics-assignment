# Edge Optimization & FPS Benchmark (Before vs. After Quantization)

- **Warmup iterations:** 50
- **Timed iterations:** 200
- **GPU Hardware:** Tesla T4

| Variant               | File                                 |   imgsz |   Size (MB) |   mAP50 |   CPU Latency (ms) |   CPU FPS |   GPU Latency (ms) |   GPU FPS |
|:----------------------|:-------------------------------------|--------:|------------:|--------:|-------------------:|----------:|-------------------:|----------:|
| FP32 PyTorch (.pt)    | yolov8n_img640_ep50_best.pt          |     640 |        6.19 |  0.5029 |             164.63 |      6.07 |               9.29 |    107.68 |
| FP32 ONNX (.onnx)     | yolov8n_img640_ep50_fp32.onnx        |     640 |       12.18 |  0.4906 |             118.51 |      8.44 |               5.13 |    194.99 |
| INT8 ONNX (Quantized) | yolov8n_img640_ep50_int8_static.onnx |     640 |        8.37 |  0      |             140.1  |      7.14 |               7.73 |    129.44 |
