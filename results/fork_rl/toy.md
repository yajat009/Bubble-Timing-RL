# Fork RL toy: forks needed per arm and seed

delta 0.0119. Optimistic by design (see the script).

| Known policy, no sampling noise | Primary error | F(30) |
|---|---|---|
| static | 0.0587 | 0.193 |
| gain 1.5 at every decision | 0.0403 | 0.255 |
| gain 2.0 at every decision | 0.0534 | 0.330 |
| gain 2.0 at the first decision only (best contextual) | 0.0512 | 0.212 |

Trained arms: means over 6 seeds and 24 repeats, 2400 test bubbles per arm and seed. Pass rate: share of the 24 repeats in which the plan's primary rule passes.

| Forks | RL error | Sham error | Contextual error | RL F(30) | RL better than contextual by | Primary rule passes |
|---|---|---|---|---|---|---|
| 120 | 0.0531 | 0.0532 | 0.0585 | 0.207 | +0.0053 | 0% |
| 200 | 0.0524 | 0.0526 | 0.0584 | 0.208 | +0.0060 | 0% |
| 1600 | 0.0450 | 0.0521 | 0.0551 | 0.255 | +0.0101 | 21% |
| 4800 | 0.0376 | 0.0520 | 0.0540 | 0.266 | +0.0165 | 92% |
| 9600 | 0.0321 | 0.0523 | 0.0537 | 0.274 | +0.0217 | 100% |
