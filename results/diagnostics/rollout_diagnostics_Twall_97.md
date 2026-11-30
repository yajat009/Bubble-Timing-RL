# Rollout diagnostics without the detector, Twall 97

Frames 105-1999. Bubble counts use every 5th frame. RVV and KL compare with the simulation over the same frames (paper Table 8 definitions; KL on the 128 x 128 proxy).

| Statistic | simulation | _S (first rollout) | _L | _head | _R2s0 | _R3s0 |
|---|---|---|---|---|---|---|
| bubbles in domain | 20.7 | 7.44 | 8.72 | 9 | 11.4 | 11.4 |
| bubbles on wall | 12.5 | 5.4 | 6.37 | 6.41 | 6.43 | 5.3 |
| small wall blobs (< 200 px) | 7.43 | 2.71 | 4.21 | 3.24 | 4.7 | 4.19 |
| wall vapor coverage | 0.427 | 0.302 | 0.251 | 0.319 | 0.282 | 0.234 |
| wall-row liquid fraction | 0.544 | 0.663 | 0.737 | 0.65 | 0.693 | 0.742 |
| wall-row liquid superheat (Twall - T) | 35.1 | 27 | 30.7 | 29 | 31 | 34.6 |
| heat-flux mean | 4.73e+04 | 4.42e+04 | 5.6e+04 | 4.64e+04 | 5.31e+04 | 6.41e+04 |
| heat-flux std | 5.8e+03 | 6.73e+03 | 1.05e+04 | 5.55e+03 | 6.24e+03 | 1.62e+04 |
| vapor fraction | 0.0263 | 0.0225 | 0.0137 | 0.0195 | 0.021 | 0.0302 |
| RVV signed, first 200 frames | - | -0.14 | -0.202 | -0.13 | -0.107 | -0.0538 |
| RVV absolute, first 200 frames | - | 0.175 | 0.205 | 0.141 | 0.12 | 0.0815 |
| heat-flux KL (proxy), first 200 frames | - | 0.0122 | 0.0265 | 0.0157 | 0.0288 | 0.0564 |
| RVV signed, whole rollout | - | -0.141 | -0.465 | -0.25 | -0.186 | 0.141 |
| RVV absolute, whole rollout | - | 0.188 | 0.465 | 0.252 | 0.274 | 0.293 |
| heat-flux KL (proxy), whole rollout | - | 0.195 | 0.528 | 0.0186 | 0.46 | 0.745 |

## Per 300-frame block: bubbles in domain / bubbles on wall / wall coverage

| Frames | simulation | _S (first rollout) | _L | _head | _R2s0 | _R3s0 |
|---|---|---|---|---|---|---|
| 105-404 | 18.4 / 11.3 / 0.40 | 11.4 / 7.1 / 0.33 | 12.3 / 8.3 / 0.31 | 12.4 / 7.8 / 0.36 | 11.1 / 7.0 / 0.34 | 11.4 / 7.8 / 0.35 |
| 405-704 | 18.5 / 10.8 / 0.44 | 7.2 / 5.1 / 0.31 | 10.0 / 7.5 / 0.39 | 10.2 / 7.8 / 0.33 | 9.8 / 5.7 / 0.27 | 10.6 / 6.8 / 0.31 |
| 705-1004 | 20.4 / 12.2 / 0.43 | 5.7 / 5.0 / 0.35 | 7.5 / 6.2 / 0.30 | 9.7 / 5.3 / 0.30 | 10.6 / 5.1 / 0.27 | 10.7 / 5.2 / 0.27 |
| 1005-1304 | 21.3 / 12.8 / 0.45 | 5.6 / 5.2 / 0.33 | 8.0 / 6.3 / 0.26 | 7.5 / 6.0 / 0.29 | 13.4 / 6.8 / 0.26 | 14.8 / 6.0 / 0.21 |
| 1305-1604 | 21.4 / 14.2 / 0.44 | 7.2 / 5.4 / 0.30 | 6.7 / 5.0 / 0.16 | 6.5 / 5.5 / 0.31 | 14.6 / 7.5 / 0.27 | 11.6 / 3.5 / 0.15 |
| 1605-1904 | 23.4 / 12.9 / 0.41 | 7.8 / 4.9 / 0.22 | 8.1 / 5.4 / 0.13 | 8.4 / 6.3 / 0.31 | 9.2 / 6.7 / 0.28 | 10.2 / 3.5 / 0.15 |
| 1905-1999 | 22.4 / 14.1 / 0.39 | 7.2 / 4.6 / 0.23 | 7.9 / 4.7 / 0.11 | 6.8 / 5.5 / 0.37 | 9.5 / 6.1 / 0.30 | 8.2 / 2.1 / 0.08 |
