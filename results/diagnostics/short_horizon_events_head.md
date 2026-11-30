# Experiment 3: departures and field accuracy in short rollouts (head: /pub/ynagaraj/bubble_posttrain/head_pretrained.pt)

40 start states per Twall, 3 rollout(s) per start. Departures match within 2 frames and 10 px. Field errors are means over the frames up to the horizon.

| Twall | Horizon (frames) | hits | misses | false alarms | precision | recall | count ratio | rel L2 dfun | rel L2 temperature | vapor IoU |
|---|---|---|---|---|---|---|---|---|---|---|
| 97 | 10 | 71 | 43 | 35 | 0.67 | 0.623 | 0.93 | 0.0569 | 0.0123 | 0.771 |
| 97 | 20 | 117 | 105 | 94 | 0.555 | 0.527 | 0.95 | 0.11 | 0.0176 | 0.669 |
| 97 | 50 | 139 | 392 | 279 | 0.333 | 0.262 | 0.787 | 0.213 | 0.0283 | 0.439 |
| 107 | 10 | 94 | 47 | 57 | 0.623 | 0.667 | 1.07 | 0.0465 | 0.0165 | 0.779 |
| 107 | 20 | 127 | 146 | 126 | 0.502 | 0.465 | 0.927 | 0.089 | 0.0239 | 0.671 |
| 107 | 50 | 179 | 571 | 408 | 0.305 | 0.239 | 0.783 | 0.194 | 0.0369 | 0.43 |
