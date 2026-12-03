# Experiment 3: departures and field accuracy in short rollouts (head: none)

40 start states per Twall, 1 rollout(s) per start. Departures match within 2 frames and 10 px. Field errors are means over the frames up to the horizon.

| Twall | Horizon (frames) | hits | misses | false alarms | precision | recall | count ratio | rel L2 dfun | rel L2 temperature | vapor IoU |
|---|---|---|---|---|---|---|---|---|---|---|
| 97 | 10 | 28 | 10 | 8 | 0.778 | 0.737 | 0.947 | 0.038 | 0.0115 | 0.813 |
| 97 | 20 | 41 | 33 | 26 | 0.612 | 0.554 | 0.905 | 0.0752 | 0.0168 | 0.705 |
| 97 | 50 | 47 | 130 | 90 | 0.343 | 0.266 | 0.774 | 0.185 | 0.0271 | 0.468 |
| 107 | 10 | 33 | 14 | 14 | 0.702 | 0.702 | 1 | 0.0383 | 0.0155 | 0.815 |
| 107 | 20 | 42 | 49 | 36 | 0.538 | 0.462 | 0.857 | 0.0662 | 0.0231 | 0.701 |
| 107 | 50 | 55 | 195 | 118 | 0.318 | 0.22 | 0.692 | 0.159 | 0.0359 | 0.447 |
