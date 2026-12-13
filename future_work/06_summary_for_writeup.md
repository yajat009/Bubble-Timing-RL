# One-page summary for the write-up (Dec 13, 2026)

**Main message.** At the hotter walls (Twall 97, 107 and 117), Bubbleformer-S with its noise head makes too few bubbles rise, for two separate reasons: the head's correction of the bubble shape damages single departures, and the backbone drifts away from realistic states when it runs on its own output. Changing the head fixes most of the first problem. Nothing tried here fixes the second, and training the backbone on its own forecasts made it worse. At the coolest wall (85) the error has the opposite sign: too many bubbles rise.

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

## Training the backbone on its own forecasts: a negative result

Two versions of Bubbleformer-S, without the head, were fine-tuned for 4,000 steps on Twall 90, 98 and 106: **plain** (more one-step training) and **self-forecast** (trained from states the model reached by itself, 5 or 10 frames ahead). All rules were written before the runs.

- **Pilot (2 seeds each, Twall 94, 102, 110): stop.** F(30) in own rollouts 0.227 against 0.217 for plain, difference +0.01 [-0.01, +0.03]; median bubble 45 cells against 32 in the simulation.
- **Full run (5 new seeds each): no pass, all four rules fail.** It was started before the pilot was read, to make the deadline, so it counts as exploratory. It repeats the pilot's result:

| Own rollouts | Simulation | Untouched backbone | Plain | Self-forecast | Self-forecast minus plain [95%, over 5 seeds] |
|---|---|---|---|---|---|
| F(30), Twall 97 | 0.290 | 0.143 | 0.135 | 0.139 | +0.004 [-0.015, +0.023] |
| F(30), Twall 107 | 0.343 | 0.265 | 0.275 | 0.278 | +0.003 [-0.039, +0.046] |
| F(30), Twall 117 (unseen) | 0.338 | 0.255 | 0.258 | 0.234 | -0.024 [-0.045, -0.002] |
| F(30), Twall 85 (unseen) | 0.095 | 0.109 | 0.122 | 0.168 | +0.046 [+0.022, +0.070], further from the simulation |
| F(t) error, 97 and 107 (lower is better) | 0.016 | 0.073 | 0.061 | 0.082 | **+0.021 [+0.018, +0.025], worse in all 5 seeds** |
| Median bubble, cells, 97 / 107 | 32 / 34 | 34 / 39 | 32 / 37 | **43 / 43** | |

Short forecasts from true states were not harmed. Plain extra training lowered the F(t) error at 97 and 107 a little (-0.012 [-0.019, -0.006]) but not at 85 and 117 (+0.002 [-0.008, +0.011]). Fewer, larger bubbles is what training on uncertain targets is expected to give (blur); that explanation was not tested.

## Check at unseen temperatures (40 new starts each, 3 head seeds, exploratory)

| F(30) | Simulation | Backbone alone | Full head | Full head minus simulation | Full head minus backbone |
|---|---|---|---|---|---|
| 117, true states | 0.34 | 0.27 | 0.23 | -0.11 [-0.14, -0.09] | **-0.05 [-0.06, -0.03]** |
| 117, own rollouts | 0.34 | 0.25 | 0.28 | -0.06 [-0.09, -0.03] | +0.02 [-0.02, +0.07] |
| 85, true states | 0.09 | 0.11 | 0.12 | +0.03 [+0.01, +0.05] | +0.01 [-0.01, +0.02] |
| 85, own rollouts | 0.09 | 0.11 | 0.16 | **+0.07 [+0.03, +0.10]** | +0.05 [+0.02, +0.09] |

At 117, on data not used before, findings 1 and 2 hold, and the head again lowers the rise rate one forecast from a true state. Merging (findings 4–6) was not checked there. At 85 the picture is different: the model overshoots. Which field of the head is responsible was not tested at these two.

## Say this in the write-up

- **The bubble tracker was checked against 96 blind human labels and did not pass its preset rule (precision and recall at least 0.85).** On the model's own rollouts, precision is 1.00 (30 of 30 tracker rises are real; exact 95% lower limit 0.88) and recall 0.81 [0.63, 1.00]. On the simulation: 0.89 [0.72, 1.00] and 0.87 [0.67, 1.00]. Rise times agree within 1.1 frames on average. So the tracker rarely invents a rise in model output, but it may miss some.
- **The labels are too few to confirm the deficit in own rollouts (finding 2) by themselves.** On the six training Twall, the tracker gives 0.22 for the model and 0.29 for the simulation (-0.07). The human labels give 0.27 [0.23, 0.37] and 0.30 [0.23, 0.42], a difference of -0.02 [-0.16, +0.09] (exploratory). The estimate hangs on 2 rises among 30 model clips that the tracker did not call a rise. Forecasts from true states, and Twall 97 and 107, were not labeled.
- This is the most important limitation. Comparisons between versions of the model share the tracker, which helps, but it could still miss more rises in one version than in another.
- **Twall 97 and 107 are no longer untouched test data.** Findings 3–9 explored variants on them. Twall 85 and 117 were clean until the final test. Findings 7–9 had their rules written before the run, but the ideas came from the same two temperatures.
- The intervals are not corrected for the number of comparisons.
- The locked Fork RL test stands as reported: no pass, RL minus the one-decision arm +0.0052 in error (95% interval -0.0007 to +0.0112, higher is worse).

## Not done

- Only one recipe of rollout training was tried: one learning rate, at most 10 frames ahead, 4,000 steps. The result does not show that every form of rollout training fails.
- The shape-correction finding (7) was not repeated at Twall 85 and 117.
- No RL on departure timing: it needed a fixed correction that passed its checks, and none did.
- No neck-cut correction: finding 3 made it a low priority.
- The tracker was not repaired after it missed its rule. That would mean recomputing every number.

## Safe wording

- *Can be said:* "At Twall 97 and 107, the head's shape correction accounts for most of the one-step rise deficit, and removing it does not repair long rollouts." "Fine-tuning on the model's own short forecasts did not raise the rise rate and made bubbles too large, in two independent sets of seeds."
- *Should not be said:* that the tracker is validated, that the deficit is fixed, that pinch-off is proven correct, that the model always makes too few bubbles rise (it makes too many at Twall 85), or that rollout training cannot work.
