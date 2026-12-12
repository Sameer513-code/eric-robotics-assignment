# Geometric Distance Estimation Evaluation (Validation Split)

## 1. Error by Method and Object Class

| method                   | class       |   n_total |   n_valid |   coverage_pct |   MAE_m |   Median_AE_m |   MRE_pct |
|:-------------------------|:------------|----------:|----------:|---------------:|--------:|--------------:|----------:|
| Method A: Height Pinhole | ALL_CLASSES |      1125 |      1125 |         100    |   7.308 |         3.484 |     18.24 |
| Method A: Height Pinhole | cone        |       284 |       284 |         100    |   6.292 |         5.083 |     24.48 |
| Method A: Height Pinhole | barrier     |       494 |       494 |         100    |   3.056 |         1.803 |     14.42 |
| Method A: Height Pinhole | stop_sign   |        60 |        60 |         100    |  31.551 |        47.935 |     39.28 |
| Method A: Height Pinhole | barrel      |       287 |       287 |         100    |  10.565 |        10.056 |     14.23 |
| Method B: Ground-Plane   | ALL_CLASSES |      1125 |      1065 |          94.67 |   6.567 |         4.6   |     19.98 |
| Method B: Ground-Plane   | cone        |       284 |       284 |         100    |   5.809 |         5.5   |     23.57 |
| Method B: Ground-Plane   | barrier     |       494 |       494 |         100    |   5.909 |         1.779 |     22.68 |
| Method B: Ground-Plane   | stop_sign   |        60 |         0 |           0    | nan     |       nan     |    nan    |
| Method B: Ground-Plane   | barrel      |       287 |       287 |         100    |   8.451 |         5.807 |     11.8  |

## 2. Error Binned by Ground-Truth Distance Range

| method                   | distance_bin   |   n_total |   n_valid |   coverage_pct |   MAE_m |   Median_AE_m |   MRE_pct |
|:-------------------------|:---------------|----------:|----------:|---------------:|--------:|--------------:|----------:|
| Method A: Height Pinhole | 0-10m          |       103 |       103 |         100    |   1.102 |         0.948 |     15.01 |
| Method A: Height Pinhole | 10-20m         |       357 |       357 |         100    |   3.031 |         2.779 |     17.66 |
| Method A: Height Pinhole | 20-40m         |       312 |       312 |         100    |   4.894 |         2.979 |     17.13 |
| Method A: Height Pinhole | 40+m           |       353 |       353 |         100    |  15.577 |        14.447 |     20.75 |
| Method B: Ground-Plane   | 0-10m          |       103 |       103 |         100    |   0.927 |         1.123 |     12.6  |
| Method B: Ground-Plane   | 10-20m         |       357 |       347 |          97.2  |   3.655 |         3.474 |     20.98 |
| Method B: Ground-Plane   | 20-40m         |       312 |       298 |          95.51 |   6.963 |         4.126 |     23.8  |
| Method B: Ground-Plane   | 40+m           |       353 |       317 |          89.8  |  11.215 |         8.778 |     17.71 |
