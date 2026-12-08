# 5. Bubble size at 1 length unit, and time attached to the wall

## Method

- Area: cells of the 128 x 128 mask (1 cell = 16 full-resolution pixels) in the frame in which the bubble is counted by `crossing_frames` (height 1 length unit). Bubbles under 4 cells are never counted.
- Attached time: for each departure of the **frozen detector (gate not passed, so provisional)**, the number of frames in a row, ending at the last attached frame, in which the bubble touches the bottom row. It is followed back by largest overlap. The chain ends at no parent, a parent off the wall, or a parent that itself departed (a new bubble on its stub).
- The detector event is the repo's. The backward chain is new, because the repo had no attached-time measure. When bubbles merge, the chain follows the parent with the largest overlap. Bubbles that collapse on the wall are not included. Chains that reach the first frame are dropped.
- Pooled over all rollouts and complete seeds. W1 in cells or frames. 'Seed medians': range of the per-seed median (S: V100 and A30 groups). Noise floor: first half of the simulation against its second half.
- S alone: 16 rollouts per temperature (8 on V100, 8 on A30). The 8 audit_S rollouts are bit-identical copies of the V100 ones (16 files), so they are counted once. S is one checkpoint: it has no training seeds.
- Other methods: 4 rollouts of 1,895 frames per training seed and temperature. One simulation per temperature.

## Twall 97: Area at crossing (cells) (measured)

| Source | Seeds | Bubbles | Median (IQR) | Mean | W1 to simulation | Seed medians | Dropped (start unknown) |
|---|---|---|---|---|---|---|---|
| **Simulation** | 1 run | 125 | 44 (28-71) | 50.6 | (halves: 4.4) |  | 0 |
| S alone | 16 rollouts | 589 | 85 (59-114) | 87.2 | 36.6 | 83-90 | 0 |
| Pretrained head | 0, 1, 2 | 539 | 78 (51-103) | 81.2 | 30.5 | 71-84 | 0 |
| Tuned noise | 0, 1, 2, 3, 4, 5 | 1655 | 63 (42-90) | 68.2 | 17.6 | 57-69 | 0 |
| R3d | 0, 1, 2 | 817 | 58 (37-84) | 63.7 | 12.8 | 52-63 | 0 |

## Twall 97: Attached time before lift-off (frames) (measured)

| Source | Seeds | Bubbles | Median (IQR) | Mean | W1 to simulation | Seed medians | Dropped (start unknown) |
|---|---|---|---|---|---|---|---|
| **Simulation** | 1 run | 150 | 42 (26-78) | 65.6 | (halves: 13.7) |  | 6 |
| S alone | 16 rollouts | 592 | 104 (49-204) | 150.4 | 85.3 | 94-108 | 76 |
| Pretrained head | 0, 1, 2 | 629 | 77 (33-153) | 113.2 | 49.6 | 69-82 | 53 |
| Tuned noise | 0, 1, 2, 3, 4, 5 | 3279 | 27 (13-57) | 45.7 | 18.0 | 24-31 | 108 |
| R3d | 0, 1, 2 | 1274 | 34 (15-68) | 54.0 | 12.1 | 23-48 | 51 |

## Twall 107: Area at crossing (cells) (measured)

| Source | Seeds | Bubbles | Median (IQR) | Mean | W1 to simulation | Seed medians | Dropped (start unknown) |
|---|---|---|---|---|---|---|---|
| **Simulation** | 1 run | 135 | 62 (30-90) | 65.7 | (halves: 6.6) |  | 0 |
| S alone | 16 rollouts | 1267 | 84 (59-113) | 88.6 | 23.2 | 82-86 | 0 |
| Pretrained head | 0, 1, 2 | 1020 | 74 (51-104) | 80.0 | 14.3 | 71-83 | 0 |
| Tuned noise | 0, 1, 2, 3, 4, 5 | 2475 | 64 (41-93) | 70.5 | 5.6 | 53-73 | 0 |
| R3d | 0, 1, 2 | 1052 | 68 (45-97) | 75.9 | 10.5 | 57-76 | 0 |

## Twall 107: Attached time before lift-off (frames) (measured)

| Source | Seeds | Bubbles | Median (IQR) | Mean | W1 to simulation | Seed medians | Dropped (start unknown) |
|---|---|---|---|---|---|---|---|
| **Simulation** | 1 run | 231 | 33 (11-56) | 39.5 | (halves: 7.9) |  | 4 |
| S alone | 16 rollouts | 1596 | 59 (26-93) | 73.1 | 33.2 | 59-59 | 82 |
| Pretrained head | 0, 1, 2 | 1422 | 49 (21-85) | 66.0 | 26.1 | 47-51 | 63 |
| Tuned noise | 0, 1, 2, 3, 4, 5 | 5897 | 20 (9-39) | 29.5 | 10.9 | 17-24 | 125 |
| R3d | 0, 1, 2 | 1736 | 29 (11-61) | 44.0 | 7.9 | 20-43 | 56 |

## What it shows

- **Measured:** S makes fewer but larger rising bubbles: median area 85 cells against 44 in the simulation at 97, and 84 against 62 at 107. Tuned noise (63, 64) and R3d (58, 68) are closer.
- **Measured:** S bubbles stay on the wall longer before they lift: median 104 frames against 42 at 97, and 59 against 33 at 107.
- **Measured:** tuned-noise bubbles lift sooner than in the simulation: median 27 against 42, and 20 against 33. The W1 (18.0, 10.9) is only a little above the simulation's half-to-half value (13.7, 7.9).
- **Interpretation:** fewer, larger and longer-attached bubbles can keep the vapor fraction of S near the simulation while the bubble count is far too low. This fits the ranking result, but it was not tested directly.
- **Interpretation:** the short attached times of tuned noise fit the idea that many of its extra frozen departures are short lift-offs at the wall.
- **Limit:** for S, 11% (97) and 5% (107) of the attached times were dropped because the bubble was already there at the first frame, so its long times are probably underestimated.
