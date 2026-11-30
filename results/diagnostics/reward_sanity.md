# Experiment 2: reward penalties for changed departure times

Mean penalty (reward of true - reward of changed), in noise-scale units, over 20 stretches of 500 frames at Twall 98, 106. 0 = the reward does not see the change. Each reward term is capped at 10.

| Reward | shift | drop | duplicate | stretch | Pass (drop, duplicate, stretch > 2) |
|---|---|---|---|---|---|
| R2 | 0.00 | 0.00 | 0.00 | 0.00 | no (expected no: R2 has no timing term) |
| R3 | -0.01 | 1.95 | 2.64 | 2.56 | no |
| R3d | -0.01 | 1.95 | 2.64 | 2.56 | no |
| R4 | -0.01 | 1.95 | 2.64 | 2.56 | no |
