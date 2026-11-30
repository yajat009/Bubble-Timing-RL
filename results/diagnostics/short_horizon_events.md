# Experiment 3: departures and field accuracy in short rollouts (head: none)

40 start states per Twall, 1 rollout(s) per start. Departures match within 2 frames and 10 px. Field errors are means over the frames up to the horizon.

| Twall | Horizon (frames) | hits | misses | false alarms | precision | recall | count ratio | rel L2 dfun | rel L2 temperature | vapor IoU |
|---|---|---|---|---|---|---|---|---|---|---|
| 97 | 10 | 26 | 12 | 7 | 0.788 | 0.684 | 0.868 | 0.0404 | 0.0116 | 0.809 |
| 97 | 20 | 39 | 35 | 31 | 0.557 | 0.527 | 0.946 | 0.0721 | 0.0167 | 0.707 |
| 97 | 50 | 50 | 127 | 88 | 0.362 | 0.282 | 0.78 | 0.15 | 0.0274 | 0.467 |
| 107 | 10 | 32 | 15 | 17 | 0.653 | 0.681 | 1.04 | 0.0387 | 0.0154 | 0.812 |
| 107 | 20 | 43 | 48 | 41 | 0.512 | 0.473 | 0.923 | 0.0643 | 0.0228 | 0.703 |
| 107 | 50 | 58 | 192 | 135 | 0.301 | 0.232 | 0.772 | 0.146 | 0.0362 | 0.456 |
