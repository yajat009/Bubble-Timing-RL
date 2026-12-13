# Tracker against human labels

| Clips | Tracker | Cannot tell | Precision [95%] | Recall [95%] | Mean timing error (frames) | Pass |
|---|---|---|---|---|---|---|
| model | strict | 0, left out | 1.00 [1.00, 1.00] | 0.81 [0.63, 1.00] | 1.1 | NO PASS |
| model | strict | 0, counted wrong | 1.00 [1.00, 1.00] | 0.81 [0.63, 1.00] | 1.1 |  |
| model | loose | 0, left out | 1.00 [1.00, 1.00] | 0.81 [0.63, 1.00] | 1.1 |  |
| model | loose | 0, counted wrong | 1.00 [1.00, 1.00] | 0.81 [0.63, 1.00] | 1.1 |  |
| simulation | strict | 0, left out | 0.89 [0.72, 1.00] | 0.87 [0.67, 1.00] | 1.1 |  |
| simulation | strict | 0, counted wrong | 0.89 [0.72, 1.00] | 0.87 [0.67, 1.00] | 1.1 |  |
| simulation | loose | 0, left out | 0.89 [0.72, 1.00] | 0.87 [0.67, 1.00] | 1.1 |  |
| simulation | loose | 0, counted wrong | 0.89 [0.72, 1.00] | 0.87 [0.66, 1.00] | 1.1 |  |

Same fate named by human and strict tracker (unweighted): model 0.88, simulation 0.89.
