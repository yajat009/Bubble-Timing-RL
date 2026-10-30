Reference: mean wait 30, CV 0.22. Noise of one 50-event rollout: wait W1 about 0.8 frames.

| Model | Wait W1, start | Wait W1, R2 | Wait W1, R3 | Wait W1, likelihood fit | Wait CV, R2 | Wait CV, R3 | Hist W1, R2 | Hist W1, R3 |
|---|---|---|---|---|---|---|---|---|
| hidden, window 5 | 16.56 | 13.55 | 11.74 | 13.11 | 0.83 | 0.79 | 0.0012 | 0.0121 |
| hidden, window 10 | 16.74 | 10.26 | 8.40 | 9.18 | 0.70 | 0.58 | 0.0007 | 0.0128 |
| hidden, window 20 | 16.45 | 3.09 | 2.49 | 2.68 | 0.37 | 0.33 | 0.0012 | 0.0005 |
| hidden, window 40 | 16.58 | 1.75 | 0.32 | 0.23 | 0.23 | 0.23 | 0.0006 | 0.0006 |
| visible clock, window 5 | 16.27 | 2.42 | 0.32 | 0.19 | 0.23 | 0.22 | 0.0007 | 0.0004 |
| memory (latent counter) | 16.51 | 2.82 | 0.41 | 0.18 | 0.24 | 0.23 | 0.0006 | 0.0006 |
