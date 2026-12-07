# Rollout diagnostics without the detector, Twall 97

Frames 105-1999. Bubble counts use every 5th frame. RVV and KL compare with the simulation over the same frames (paper Table 8 definitions; KL on the 128 x 128 proxy).

| Statistic | simulation | _S (first rollout) | _head | _R3de5s0 | _R4e5s0 | _R2e5s0 |
|---|---|---|---|---|---|---|
| bubbles in domain | 20.7 | 7.44 | 9 | 12.6 | 9.57 | 16.9 |
| bubbles on wall | 12.5 | 5.4 | 6.41 | 6.12 | 5.29 | 9.12 |
| small wall blobs (< 200 px) | 7.43 | 2.71 | 3.24 | 5.53 | 3.61 | 7.61 |
| wall vapor coverage | 0.427 | 0.302 | 0.319 | 0.222 | 0.269 | 0.195 |
| wall-row liquid fraction | 0.544 | 0.663 | 0.65 | 0.765 | 0.709 | 0.776 |
| wall-row liquid superheat (Twall - T) | 35.1 | 27 | 29 | 33.7 | 31.4 | 36.8 |
| heat-flux mean | 4.73e+04 | 4.42e+04 | 4.64e+04 | 6.36e+04 | 5.51e+04 | 7.06e+04 |
| heat-flux std | 5.8e+03 | 6.73e+03 | 5.55e+03 | 7.05e+03 | 8.2e+03 | 9.21e+03 |
| vapor fraction | 0.0263 | 0.0225 | 0.0195 | 0.042 | 0.0263 | 0.0474 |
| RVV signed, first 200 frames | - | -0.14 | -0.13 | 0.299 | -0.043 | 0.734 |
| RVV absolute, first 200 frames | - | 0.175 | 0.141 | 0.303 | 0.101 | 0.735 |
| heat-flux KL (proxy), first 200 frames | - | 0.0122 | 0.0157 | 0.163 | 0.0468 | 1.03 |
| RVV signed, whole rollout | - | -0.141 | -0.25 | 0.62 | 0.0156 | 0.829 |
| RVV absolute, whole rollout | - | 0.188 | 0.252 | 0.621 | 0.186 | 0.829 |
| heat-flux KL (proxy), whole rollout | - | 0.195 | 0.0186 | 2.31 | 0.523 | 2.54 |

## Per 300-frame block: bubbles in domain / bubbles on wall / wall coverage

| Frames | simulation | _S (first rollout) | _head | _R3de5s0 | _R4e5s0 | _R2e5s0 |
|---|---|---|---|---|---|---|
| 105-404 | 18.4 / 11.3 / 0.40 | 11.4 / 7.1 / 0.33 | 12.4 / 7.8 / 0.36 | 14.4 / 7.6 / 0.28 | 11.8 / 7.5 / 0.35 | 14.1 / 7.7 / 0.21 |
| 405-704 | 18.5 / 10.8 / 0.44 | 7.2 / 5.1 / 0.31 | 10.2 / 7.8 / 0.33 | 11.6 / 5.2 / 0.20 | 11.9 / 6.2 / 0.34 | 17.6 / 9.0 / 0.17 |
| 705-1004 | 20.4 / 12.2 / 0.43 | 5.7 / 5.0 / 0.35 | 9.7 / 5.3 / 0.30 | 11.2 / 5.2 / 0.20 | 9.2 / 4.6 / 0.24 | 16.1 / 8.4 / 0.14 |
| 1005-1304 | 21.3 / 12.8 / 0.45 | 5.6 / 5.2 / 0.33 | 7.5 / 6.0 / 0.29 | 12.4 / 5.6 / 0.19 | 9.6 / 4.2 / 0.25 | 16.3 / 9.0 / 0.19 |
| 1305-1604 | 21.4 / 14.2 / 0.44 | 7.2 / 5.4 / 0.30 | 6.5 / 5.5 / 0.31 | 13.5 / 7.0 / 0.24 | 7.4 / 5.6 / 0.24 | 18.9 / 10.6 / 0.24 |
| 1605-1904 | 23.4 / 12.9 / 0.41 | 7.8 / 4.9 / 0.22 | 8.4 / 6.3 / 0.31 | 12.0 / 5.7 / 0.21 | 8.2 / 4.2 / 0.21 | 18.2 / 9.2 / 0.20 |
| 1905-1999 | 22.4 / 14.1 / 0.39 | 7.2 / 4.6 / 0.23 | 6.8 / 5.5 / 0.37 | 14.2 / 7.7 / 0.24 | 7.4 / 3.7 / 0.22 | 18.3 / 11.9 / 0.28 |
