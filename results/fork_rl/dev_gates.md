# Fork RL: CPU gates and frozen thresholds (development data only)

Development: Twall 94, 102, 110. Wall bubbles every 10 frames, horizon 30 frames, confirmation 3 frames. Size terciles at 21 and 36 cells.

| Source | Wall bubbles | Rise | Absorbed | Collapsed | Still on the wall | Takes in or loses a smaller piece | Identity uncertain | F(30) | Primary error |
|---|---|---|---|---|---|---|---|---|---|
| simulation | 2472 | 0.33 | 0.23 | 0.00 | 0.44 | 0.24 | 0.20 | 0.328 | - |
| noise factor f^0 | 6077 | 0.18 | 0.16 | 0.00 | 0.66 | 0.16 | 0.16 | 0.143 | 0.0892 (0.0815 to 0.0961) |
| noise factor f^0.25 | 6539 | 0.19 | 0.19 | 0.00 | 0.61 | 0.17 | 0.18 | 0.159 | 0.0807 (0.0736 to 0.0886) |
| noise factor f^0.5 | 6632 | 0.20 | 0.24 | 0.01 | 0.54 | 0.16 | 0.24 | 0.162 | 0.0778 (0.0711 to 0.0844) |
| noise factor f^0.75 (tuned) | 5898 | 0.23 | 0.32 | 0.04 | 0.41 | 0.21 | 0.30 | 0.193 | 0.0593 (0.0541 to 0.0649) |
| noise factor f^1 | 5979 | 0.22 | 0.37 | 0.13 | 0.28 | 0.19 | 0.40 | 0.194 | 0.0573 (0.0520 to 0.0619) |

| Stratum (Twall, size) | Weight | Simulation F(10), F(20), F(30) | Tuned F(10), F(20), F(30) |
|---|---|---|---|
| 94, small | 0.10 | 0.00, 0.05, 0.12 | 0.00, 0.01, 0.03 |
| 94, medium | 0.11 | 0.02, 0.13, 0.27 | 0.01, 0.03, 0.08 |
| 94, large | 0.09 | 0.18, 0.42, 0.53 | 0.10, 0.21, 0.29 |
| 102, small | 0.11 | 0.01, 0.05, 0.09 | 0.00, 0.02, 0.04 |
| 102, medium | 0.11 | 0.03, 0.11, 0.25 | 0.01, 0.04, 0.09 |
| 102, large | 0.12 | 0.19, 0.43, 0.58 | 0.17, 0.35, 0.47 |
| 110, small | 0.11 | 0.01, 0.08, 0.17 | 0.00, 0.02, 0.04 |
| 110, medium | 0.11 | 0.03, 0.13, 0.24 | 0.00, 0.04, 0.09 |
| 110, large | 0.14 | 0.25, 0.48, 0.62 | 0.20, 0.38, 0.51 |

Split-half error of the simulation: median 0.0329, 95% quantile 0.0480. Tuned error without uncertain identities: 0.0454.

## Gates

- 1 tracker can decide (ambiguous <= 0.20): **FAIL**
- 2 event inside the horizon (F(30) >= 0.10 in most strata): **pass**
- 3 there is an error to fix (tuned error > split-half floor): **pass**
- 4 global gain changes the fate (95% ranges of F(30) at f^0 and f^1 do not overlap): **pass**

## Frozen

- Error of the static tuned arm: 0.0593; 20% of it: 0.0119; MDE with 6 paired seeds and 2400 bubbles per arm and seed: 0.0105.
- **delta = 0.0119** (20% of the static error).
- Guard margins (against the fixed tuned baseline): heat-flux W1 1492 (tuned value 6093); vapor fraction 0.0009582 (tuned value 0.006878); rising per 100 frames 0.3678 (tuned value 2.711).
- The MDE covers sampling only. Differences between training seeds are not in it, because no policy has been trained.
