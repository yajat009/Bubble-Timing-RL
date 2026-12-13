# One-page summary for the write-up (Dec 13, 2026)

**Main message.** Bubbleformer-S with its noise head produces too few rising bubbles for two separate reasons: the head's correction of the bubble shape damages single departures, and the backbone drifts away from realistic states when it runs on its own output. Changing the head fixes most of the first problem. Nothing tried here fixes the second.

**How it is measured.** F(30) is the share of wall bubbles that rise within 30 frames. "True states" start from simulation frames; "own rollouts" start after 100–200 frames of the model's own forecast. Pool boiling of FC-72 at wall temperatures (Twall) 97 and 107, 229 start / time pairs. Brackets are 95% bootstrap intervals. Details: [04_step2_results.md](04_step2_results.md).

| # | Finding | Twall 97 | Twall 107 | Main caveat |
|---|---|---|---|---|
| 1 | **The deficit is already there one forecast from a true state.** F(30), model vs simulation | 0.20 vs 0.29; difference -0.09 [-0.12, -0.06] | 0.23 vs 0.34; -0.12 [-0.15, -0.09] | 3 head seeds |
| 2 | It is also there in own rollouts | 0.18 vs 0.29; -0.11 [-0.15, -0.08] | 0.23 vs 0.34; -0.12 [-0.15, -0.08] | 3 head seeds |
| 3 | **Pinch-off is near normal.** Pinches off within 10 frames, started 1–5 frames before | 0.82 vs 0.85; -0.03 [-0.08, +0.01] | 0.71 vs 0.73; -0.03 [-0.08, +0.03] | No clear difference is not proof of equality |
| 4 | **Just-detached bubbles rejoin a wall bubble too often.** Merges within 10 frames | 0.40 vs 0.17; +0.23 [0.16, 0.30] | 0.46 vs 0.22; +0.23 [0.17, 0.30] | On a 128 x 128 mask a very thin gap can look joined |
| 5 | Most of that happens in the first predicted frame | 0.22 vs 0.04; +0.19 [0.14, 0.24] | 0.30 vs 0.09; +0.21 [0.15, 0.27] | Exploratory: added after seeing finding 4 |
| 6 | **The head causes about two thirds of the extra merging.** Merges without the head, minus with it | -0.15 [-0.23, -0.07] | -0.19 [-0.26, -0.11] | 1 head seed |
| 7 | **The cause is its shape correction.** F(30) from true states with that part off, minus full head | +0.06 [0.04, 0.08] | +0.07 [0.04, 0.09] | 5 fresh head seeds, all positive |
| 8 | **It does not help own rollouts.** The same difference there | -0.01 [-0.04, +0.03] | +0.01 [-0.02, +0.05] | At 107, 24% too much vapor: failed the preset safety rule |
| 9 | Switching it off only near the wall (below 2 length units) does not help either. Own rollouts, minus full head | -0.02 [-0.05, +0.00] | +0.01 [-0.03, +0.05] | Height chosen on other Twall. Failed the same safety rule at both, by small margins |

**The backbone alone** has an F(t) error (the locked metric, lower is better) of 0.020 from true states and 0.073 from own rollouts. The simulation's own continuation scores 0.016. So almost all of its remaining error appears in rollouts. These are point values without intervals.

**Training pilot: stop (preliminary, 2 training seeds each).** The backbone was fine-tuned for 4,000 steps on its own short forecasts (up to 15 frames ahead) and compared with plain extra training of the same length, on Twall 94, 102 and 110. In own rollouts F(30) did not improve: 0.227 against 0.217 for plain training, 0.227 for the untouched model and 0.339 for the simulation; difference to plain training +0.01 [-0.01, +0.03], and the two seeds disagree in sign. Bubbles became too large (median 45 cells against 32 in the simulation and 37 untouched), there were fewer of them (772 against 948), and the F(t) error rose from 0.064 to 0.081. The rule written before the run says stop.

**Full training run (5 new seeds each): exploratory because of that stop.** PENDING: trained, being scored at Twall 97, 107, 85 and 117.

## Say this in the write-up

- **The bubble tracker was checked against 96 blind human labels and did not pass its preset rule (precision and recall at least 0.85).** On the model's own rollouts, precision is 1.00 (30 of 30 tracker rises are real; exact 95% lower limit 0.88) and recall 0.81 [0.63, 1.00]. On the simulation: 0.89 [0.72, 1.00] and 0.87 [0.67, 1.00]. Rise times agree within 1.1 frames on average. So the tracker rarely invents a rise in model output, but it may miss some.
- **The labels are too few to confirm the deficit in own rollouts (finding 2) by themselves.** On the six training Twall, the tracker gives 0.22 for the model and 0.29 for the simulation (-0.07). The human labels give 0.27 [0.23, 0.37] and 0.30 [0.23, 0.42], a difference of -0.02 [-0.16, +0.09] (exploratory). The estimate hangs on 2 rises among 30 model clips that the tracker did not call a rise. Forecasts from true states, and Twall 97 and 107, were not labeled.
- This is the most important limitation. Comparisons between versions of the model share the tracker, which helps, but it could still miss more rises in one version than in another.
- **Twall 97 and 107 are no longer untouched test data.** Findings 3–9 explored variants on them. Findings 7–9 had their rules written before the run, but the ideas came from the same two temperatures.
- The intervals are not corrected for the number of comparisons.
- The locked Fork RL test stands as reported: no pass, RL minus the one-decision arm +0.0052 in error (95% interval -0.0007 to +0.0112, higher is worse).

## Not done

- The full training run was started before the pilot was read, to make the deadline. The pilot then said stop, so nothing from the full run counts as a confirmation.
- No RL on departure timing: it needed a fixed correction that passed its checks, and none did.
- No neck-cut correction: finding 3 made it a low priority.
- The tracker was not repaired after it missed its rule. That would mean recomputing every number.

## Safe wording

- *Can be said:* "In these tests, the head's shape correction accounts for most of the one-step rise deficit, and removing it does not repair long rollouts."
- *Should not be said:* that the tracker is validated, that the deficit is fixed, that pinch-off is proven correct, or that training on the model's own forecasts works.
