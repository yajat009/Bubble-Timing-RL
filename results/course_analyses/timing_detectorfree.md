# 4. Timing of rising bubbles, without a departure detector

## Method

- Event: a bubble center passes 1 length unit (`crossing_frames`, height 8 rows). Waiting time: frames between one crossing and the next anywhere on the heater (0 if two in one frame).
- W1 to the simulation: `wasserstein_distance` of `posttrain_common.py`, in frames. Fano factor: variance / mean of the count in separate 100-frame windows (18 per rollout); 1 = Poisson, below 1 = more regular, above 1 = bursts.
- Time rescaling: waiting time x the simulation's crossing rate, then the Kolmogorov-Smirnov (KS) distance to Exp(1). 0 = a Poisson process with the simulation's rate. **The simulation is not exactly Poisson, so the target is the simulation's own KS value, not 0.**
- KS, own rate: the same with each rollout's own rate. It removes the rate error and leaves only the shape. (Added; it was not in the request.)
- Values: per rollout, mean over rollouts, then mean +- std over training seeds (S: over 16 rollouts). Seeds: all complete ones. No p-values: waiting times are whole frames and not independent.
- Noise floor: first half of the simulation against its second half.
- S alone: 16 rollouts per temperature (8 on V100, 8 on A30). The 8 audit_S rollouts are bit-identical copies of the V100 ones (16 files), so they are counted once. S is one checkpoint: it has no training seeds.
- Other methods: 4 rollouts of 1,895 frames per training seed and temperature. One simulation per temperature.

## Twall 97 (simulation: 6.59 crossings per 100 frames; measured)

| Method | Seeds | Crossings | Waiting time mean / median | W1 to simulation | Count per 100 frames | Fano factor | KS, simulation rate | KS, own rate |
|---|---|---|---|---|---|---|---|---|
| **Simulation** | 1 run | 125 | 15.2 / 14 | (halves: 2.2) | 6.56 | 0.61 (halves 0.24, 0.38) | 0.18 | 0.18 |
| S alone | 16 rollouts | 589 | 54.6 / 39 | 37.53 +- 13.87 | 1.96 +- 0.53 | 1.05 +- 0.32 | 0.54 +- 0.06 | 0.16 +- 0.03 |
| Pretrained head | 0, 1, 2 | 539 | 42.8 / 34 | 26.28 +- 2.92 | 2.39 +- 0.23 | 0.83 +- 0.15 | 0.48 +- 0.00 | 0.14 +- 0.03 |
| R2 | 0, 1, 2 | 936 | 29.1 / 24 | 14.01 +- 11.54 | 4.11 +- 2.03 | 0.67 +- 0.16 | 0.33 +- 0.16 | 0.14 +- 0.02 |
| R3d | 0, 1, 2 | 817 | 29.4 / 24 | 13.78 +- 6.47 | 3.63 +- 0.90 | 0.82 +- 0.23 | 0.38 +- 0.08 | 0.17 +- 0.00 |
| R4 | 0, 1, 2 | 647 | 37.4 / 31 | 21.36 +- 7.87 | 2.86 +- 0.66 | 0.75 +- 0.30 | 0.45 +- 0.06 | 0.16 +- 0.01 |
| Departure-weighted head | 0, 1, 2 | 656 | 35.3 / 29 | 19.60 +- 1.80 | 2.91 +- 0.20 | 0.92 +- 0.02 | 0.43 +- 0.01 | 0.15 +- 0.01 |
| Tuned noise | 0, 1, 2, 3, 4, 5 | 1655 | 28.0 / 24 | 12.62 +- 3.34 | 3.64 +- 0.43 | 0.57 +- 0.10 | 0.39 +- 0.05 | 0.18 +- 0.02 |
| Tuned + R3d (Exp 6) | 0, 1, 2, 3, 4, 5 | 1802 | 26.1 / 23 | 10.74 +- 4.65 | 3.99 +- 0.70 | 0.51 +- 0.14 | 0.34 +- 0.07 | 0.16 +- 0.02 |
| Tuned + R4 (Exp 6) | 0, 1, 2 | 788 | 29.9 / 25 | 14.38 +- 3.99 | 3.50 +- 0.57 | 0.65 +- 0.06 | 0.37 +- 0.03 | 0.14 +- 0.02 |

## Twall 107 (simulation: 7.12 crossings per 100 frames; measured)

| Method | Seeds | Crossings | Waiting time mean / median | W1 to simulation | Count per 100 frames | Fano factor | KS, simulation rate | KS, own rate |
|---|---|---|---|---|---|---|---|---|
| **Simulation** | 1 run | 135 | 13.9 / 12 | (halves: 2.0) | 7.17 | 0.32 (halves 0.20, 0.51) | 0.13 | 0.13 |
| S alone | 16 rollouts | 1267 | 24.6 / 22 | 10.48 +- 5.14 | 4.24 +- 0.75 | 0.52 +- 0.22 | 0.35 +- 0.07 | 0.17 +- 0.03 |
| Pretrained head | 0, 1, 2 | 1020 | 22.6 / 20 | 8.54 +- 1.24 | 4.54 +- 0.23 | 0.59 +- 0.06 | 0.32 +- 0.04 | 0.16 +- 0.02 |
| R2 | 0, 1, 2 | 1155 | 21.6 / 19 | 7.82 +- 5.93 | 5.10 +- 1.63 | 0.55 +- 0.14 | 0.29 +- 0.15 | 0.16 +- 0.05 |
| R3d | 0, 1, 2 | 1052 | 22.1 / 19 | 7.95 +- 2.97 | 4.64 +- 0.60 | 0.70 +- 0.29 | 0.30 +- 0.01 | 0.17 +- 0.02 |
| R4 | 0, 1, 2 | 1055 | 21.9 / 20 | 7.93 +- 3.15 | 4.68 +- 0.77 | 0.52 +- 0.12 | 0.32 +- 0.05 | 0.17 +- 0.00 |
| Departure-weighted head | 0, 1, 2 | 1142 | 19.8 / 18 | 5.90 +- 0.54 | 5.06 +- 0.17 | 0.45 +- 0.10 | 0.30 +- 0.02 | 0.18 +- 0.01 |
| Tuned noise | 0, 1, 2, 3, 4, 5 | 2475 | 18.6 / 17 | 4.74 +- 2.19 | 5.44 +- 0.71 | 0.41 +- 0.03 | 0.25 +- 0.05 | 0.16 +- 0.01 |
| Tuned + R3d (Exp 6) | 0, 1, 2, 3, 4, 5 | 2547 | 17.9 / 16 | 4.08 +- 1.68 | 5.58 +- 0.51 | 0.37 +- 0.07 | 0.25 +- 0.03 | 0.17 +- 0.01 |
| Tuned + R4 (Exp 6) | 0, 1, 2 | 1138 | 20.2 / 18 | 6.25 +- 2.97 | 5.01 +- 0.69 | 0.54 +- 0.13 | 0.27 +- 0.04 | 0.14 +- 0.01 |

## What it shows

- **Measured:** every method waits too long between rising bubbles. Mean wait at 97: simulation 15 frames, S 55, pretrained head 43, tuned noise 28. At 107: 14, 25, 23, 19.
- **Measured:** with the simulation's rate, KS is 0.33 to 0.54 at 97 (simulation 0.18) and 0.25 to 0.35 at 107 (simulation 0.13). With each rollout's own rate it falls to 0.14 to 0.18 for every method.
- **Interpretation:** most of the timing error is a wrong rate. After the rate is removed, the waiting times differ from an exponential by about as much as the simulation's do. This does not prove that the shapes are equal: KS has low power with 40 to 130 events per rollout.
- **Measured:** the simulation is more regular than a Poisson process (Fano 0.61 at 97, 0.32 at 107). S at 97 is close to Poisson (1.05 +- 0.32); tuned noise is nearer to the simulation (0.57, 0.41).
- **Limit:** the simulation's Fano factor comes from 18 windows of one run. Its halves give 0.24 and 0.38 at 97, and 0.20 and 0.51 at 107, so small differences between methods mean nothing.
