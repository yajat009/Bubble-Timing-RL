# Experiment 1: two label sets

## Main score (original rule)

| Labels | Clips | Labeled | Detected | Precision | Recall | Pass (0.85) |
|---|---|---|---|---|---|---|
| first | simulation | 64 | 47 | 0.72 | 0.53 | no |
| first | rollout | 13 | 20 | 0.50 | 0.77 | no |
| second | simulation | 67 | 47 | 0.91 | 0.64 | no |
| second | rollout | 17 | 20 | 0.70 | 0.82 | no |

## Secondary score (exploratory: bubbles of 200 pixels or more, repeats merged, visible events)

| Labels | Clips | Labeled | Detected | Precision | Recall | Pass (0.85) |
|---|---|---|---|---|---|---|
| first | simulation | 36 | 45 | 0.64 | 0.81 | no |
| first | rollout | 9 | 17 | 0.41 | 0.78 | no |
| second | simulation | 46 | 45 | 0.93 | 0.91 | yes |
| second | rollout | 15 | 17 | 0.82 | 0.93 | no |

Labels with no wall bubble found in the frame before (dropped in the secondary score): first 6, second 0.

## Agreement between the two label sets (same matching)

- simulation: 48 shared; 0.75 of the first set's 64, 0.72 of the second set's 67.
- rollout: 9 shared; 0.69 of the first set's 13, 0.53 of the second set's 17.
