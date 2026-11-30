# Head noise size on training and held-out files

Head `/pub/ynagaraj/bubble_posttrain/head_pretrained.pt`. 40 windows per file from true input frames; 4 head samples each. Ratio = head sample RMS / true one-step residual RMS (128 x 128).

| Twall | Held out | dfun: true RMS / ratio | temperature: true RMS / ratio | velx: true RMS / ratio | vely: true RMS / ratio |
|---|---|---|---|---|---|
| 90 | no | 0.0845 / 0.32 | 0.31 / 0.80 | 0.0269 / 0.61 | 0.027 / 0.62 |
| 98 | no | 0.141 / 0.19 | 0.427 / 0.78 | 0.0474 / 0.51 | 0.0474 / 0.52 |
| 106 | no | 0.112 / 0.27 | 0.505 / 0.72 | 0.0562 / 0.52 | 0.0561 / 0.52 |
| 97 | yes | 0.0912 / 0.30 | 0.439 / 0.69 | 0.0539 / 0.40 | 0.053 / 0.41 |
| 107 | yes | 0.163 / 0.17 | 0.592 / 0.64 | 0.0787 / 0.39 | 0.0776 / 0.39 |
