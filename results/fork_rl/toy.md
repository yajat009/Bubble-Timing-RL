# Fork RL toy: forks needed per arm and seed

delta 0.0135. Optimistic by design (see the script).

| Known policy, no sampling noise | Primary error | F(30) |
|---|---|---|
| static | 0.0587 | 0.193 |
| gain 1.5 at every decision | 0.0403 | 0.255 |
| gain 2.0 at every decision | 0.0534 | 0.330 |
| gain 2.0 at the first decision only (best contextual) | 0.0512 | 0.212 |

Trained arms: means over 6 seeds and 24 repeats, 1200 test bubbles per arm and seed. Pass rate: share of the 24 repeats in which the plan's primary rule passes.

| Forks | RL error | Sham error | Contextual error | RL F(30) | RL better than contextual by | Primary rule passes |
|---|---|---|---|---|---|---|
| 120 | 0.0528 | 0.0541 | 0.0591 | 0.210 | +0.0063 | 0% |
| 200 | 0.0516 | 0.0541 | 0.0588 | 0.213 | +0.0072 | 0% |
| 400 | 0.0488 | 0.0541 | 0.0579 | 0.232 | +0.0090 | 0% |
| 800 | 0.0516 | 0.0539 | 0.0561 | 0.272 | +0.0045 | 0% |
| 1600 | 0.0523 | 0.0549 | 0.0552 | 0.280 | +0.0029 | 0% |
| 3200 | 0.0540 | 0.0568 | 0.0554 | 0.251 | +0.0014 | 0% |
