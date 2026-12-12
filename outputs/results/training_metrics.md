# YOLO Training & Resolution Comparison (640 vs 960)

| run_name            | backbone   |   imgsz |   epochs | weights_path                                                                  |   mAP50 |   mAP50_95 | per_class_AP50                                                             |
|:--------------------|:-----------|--------:|---------:|:------------------------------------------------------------------------------|--------:|-----------:|:---------------------------------------------------------------------------|
| yolov8n_img640_ep50 | yolov8n    |     640 |       50 | /content/drive/MyDrive/eric robot/outputs/weights/yolov8n_img640_ep50_best.pt |  0.5029 |     0.2936 | {'cone': 0.5384, 'barrier': 0.59, 'barrel': 0.119, 'stop_sign': 0.7642}    |
| yolov8n_img960_ep50 | yolov8n    |     960 |       50 | /content/drive/MyDrive/eric robot/outputs/weights/yolov8n_img960_ep50_best.pt |  0.5169 |     0.3064 | {'cone': 0.5453, 'barrier': 0.6323, 'barrel': 0.1185, 'stop_sign': 0.7715} |
| yolov8s_img640_ep50 | yolov8s    |     640 |       50 | /content/drive/MyDrive/eric robot/outputs/weights/yolov8s_img640_ep50_best.pt |  0.5186 |     0.3134 | {'cone': 0.5815, 'barrier': 0.5994, 'barrel': 0.1321, 'stop_sign': 0.7613} |
| yolov8s_img960_ep50 | yolov8s    |     960 |       50 | /content/drive/MyDrive/eric robot/outputs/weights/yolov8s_img960_ep50_best.pt |  0.5346 |     0.3098 | {'cone': 0.5576, 'barrier': 0.6302, 'barrel': 0.1962, 'stop_sign': 0.7544} |
