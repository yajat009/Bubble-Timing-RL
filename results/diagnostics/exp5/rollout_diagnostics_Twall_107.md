# Rollout diagnostics without the detector, Twall 107

Frames 105-1999. Bubble counts use every 5th frame. RVV and KL compare with the simulation over the same frames (paper Table 8 definitions; KL on the 128 x 128 proxy).

| Statistic | simulation | _S | _head | _R4e5s0 | _R2e5s0 |
|---|---|---|---|---|---|
| bubbles in domain | 21.3 | 14.9 | 13 | 11.8 | 18.9 |
| bubbles on wall | 12.4 | 8.92 | 8.84 | 6.16 | 10.1 |
| small wall blobs (< 200 px) | 7.38 | 6.96 | 6.69 | 5.2 | 9.35 |
| wall vapor coverage | 0.43 | 0.384 | 0.342 | 0.303 | 0.243 |
| wall-row liquid fraction | 0.534 | 0.569 | 0.62 | 0.668 | 0.705 |
| wall-row liquid superheat (Twall - T) | 45.9 | 42.9 | 42.2 | 42.9 | 43.8 |
| heat-flux mean | 6.06e+04 | 6.02e+04 | 6.45e+04 | 7.06e+04 | 7.65e+04 |
| heat-flux std | 7.64e+03 | 7.36e+03 | 7.62e+03 | 9.17e+03 | 1.29e+04 |
| vapor fraction | 0.035 | 0.0366 | 0.0259 | 0.0399 | 0.0534 |
| RVV signed, first 200 frames | - | -0.207 | -0.19 | -0.17 | 0.447 |
| RVV absolute, first 200 frames | - | 0.213 | 0.207 | 0.186 | 0.464 |
| heat-flux KL (proxy), first 200 frames | - | 0.06 | 0.11 | 0.126 | 0.591 |
| RVV signed, whole rollout | - | 0.045 | -0.248 | 0.149 | 0.537 |
| RVV absolute, whole rollout | - | 0.171 | 0.265 | 0.208 | 0.539 |
| heat-flux KL (proxy), whole rollout | - | 0.0138 | 0.128 | 0.618 | 0.904 |

## Per 300-frame block: bubbles in domain / bubbles on wall / wall coverage

| Frames | simulation | _S | _head | _R4e5s0 | _R2e5s0 |
|---|---|---|---|---|---|
| 105-404 | 18.9 / 11.3 / 0.43 | 13.9 / 8.3 / 0.38 | 12.9 / 8.3 / 0.38 | 12.9 / 7.9 / 0.39 | 16.2 / 10.7 / 0.24 |
| 405-704 | 19.6 / 11.1 / 0.44 | 13.7 / 8.7 / 0.39 | 14.4 / 8.8 / 0.37 | 12.2 / 6.6 / 0.33 | 20.6 / 11.8 / 0.25 |
| 705-1004 | 21.6 / 11.7 / 0.44 | 16.2 / 8.8 / 0.40 | 16.7 / 11.8 / 0.36 | 12.9 / 5.6 / 0.28 | 22.4 / 12.3 / 0.30 |
| 1005-1304 | 21.4 / 12.6 / 0.42 | 14.1 / 8.7 / 0.40 | 14.9 / 9.1 / 0.35 | 11.9 / 5.3 / 0.29 | 21.0 / 11.0 / 0.30 |
| 1305-1604 | 22.5 / 14.2 / 0.42 | 17.2 / 9.0 / 0.36 | 10.3 / 8.0 / 0.33 | 10.7 / 5.6 / 0.25 | 20.5 / 9.2 / 0.23 |
| 1605-1904 | 23.3 / 13.5 / 0.43 | 14.4 / 9.7 / 0.37 | 8.7 / 7.1 / 0.28 | 11.0 / 6.2 / 0.28 | 14.1 / 6.5 / 0.17 |
| 1905-1999 | 21.7 / 13.3 / 0.44 | 15.0 / 9.7 / 0.39 | 12.9 / 8.8 / 0.24 | 9.8 / 5.5 / 0.29 | 14.5 / 6.9 / 0.17 |
