# Is there a signal for the reward?

## X10. Do good rollouts stay good? (68 groups of 4 or 8 rollouts, 1,895 frames)

| Count | Correlation of the two halves, within groups | 95% interval | Between-rollout std / mean, whole rollout |
|---|---|---|---|
| frozen | 0.31 | 0.16 to 0.45 | 0.13 |
| rising | 0.26 | 0.13 to 0.40 | 0.12 |

## X11. Chance of detecting a deficit in one rollout (5% false alarms)

| Twall | Count | Frames | 10% deficit | 20% | 40% |
|---|---|---|---|---|---|
| 97 | frozen | 100 | 0.09 | 0.18 | 0.45 |
| 97 | frozen | 200 | 0.10 | 0.25 | 0.65 |
| 97 | frozen | 500 | 0.36 | 0.75 | 0.99 |
| 97 | frozen | 1000 | 0.62 | 0.97 | 1.00 |
| 97 | rising | 100 | 0.05 | 0.14 | 0.41 |
| 97 | rising | 200 | 0.14 | 0.35 | 0.78 |
| 97 | rising | 500 | 0.41 | 0.79 | 0.99 |
| 97 | rising | 1000 | 0.62 | 0.98 | 1.00 |
| 107 | frozen | 100 | 0.06 | 0.11 | 0.35 |
| 107 | frozen | 200 | 0.08 | 0.19 | 0.62 |
| 107 | frozen | 500 | 0.28 | 0.47 | 0.94 |
| 107 | frozen | 1000 | 0.39 | 0.90 | 1.00 |
| 107 | rising | 100 | 0.03 | 0.09 | 0.31 |
| 107 | rising | 200 | 0.13 | 0.32 | 0.80 |
| 107 | rising | 500 | 0.35 | 0.76 | 0.99 |
| 107 | rising | 1000 | 0.80 | 0.99 | 1.00 |
