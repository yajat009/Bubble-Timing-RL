# Exp 5 and Exp 6: what post-training does to bubble timing (Dec 7, 2026)

**Experiment 1 gate: NOT PASSED. Every departure-rate and waiting-time number, and the win rule, is provisional.** Original rule, pass mark 0.85 (precision / recall). First label set (Yajat, a quick pass): simulation 0.72 / 0.53, rollout 0.50 / 0.77. Second label set (a person clicked through the clips, as reported by Yajat; not confirmed that they worked without seeing the first labels or results; the file was saved 10 minutes after the labeling kit was made): simulation 0.91 / 0.64, rollout 0.70 / 0.82. Both fail. A third set made by an AI (another Claude session) that had already seen the detector's answers and both label sets gives simulation 0.91 / 0.65, rollout 0.50 / 0.77; it is not blind and not a human check, and it does not count toward the gate. Limited to bubbles of 200 pixels or more with repeats merged (exploratory, chosen after the first score), the second set gives simulation 0.93 / 0.91 and rollout 0.82 / 0.93, so rollout precision still fails. The heat-flux, quiet-period and vapor-fraction columns, and the count of rising bubbles in crossings.md, do not use the detector.

Statement types: **measured**, **interpretation**. Values are ratios to the simulation (1 = right), mean +- std over 3 training
seeds with 4 rollouts each, unless stated. "Rising" = bubbles whose center passes 1 length unit above the wall (`crossings.md`, no
departure detector, added after the departure definitions disagreed). "Frozen" = the project's detector on the 128 x 128 grid.

| Method | 97: frozen | 97: strict | 97: rising | 107: frozen | 107: strict | 107: rising |
|---|---|---|---|---|---|---|
| S alone (8 + 8 rollouts, 2 GPU types) | 0.26, 0.27 | 0.28, 0.28 | 0.29, 0.30 | 0.48, 0.41 | 0.59, 0.52 | 0.63, 0.54 |
| Pretrained head | 0.36 +- 0.05 | 0.34 +- 0.03 | 0.36 +- 0.04 | 0.53 +- 0.05 | 0.58 +- 0.03 | 0.63 +- 0.04 |
| R2 | 0.88 +- 0.72 | 0.66 +- 0.40 | 0.62 +- 0.31 | 0.73 +- 0.44 | 0.69 +- 0.25 | 0.71 +- 0.23 |
| R3d | 0.71 +- 0.19 | 0.53 +- 0.13 | 0.54 +- 0.13 | 0.64 +- 0.07 | 0.62 +- 0.08 | 0.65 +- 0.09 |
| R4 | 0.45 +- 0.12 | 0.42 +- 0.10 | 0.43 +- 0.10 | 0.55 +- 0.11 | 0.60 +- 0.10 | 0.65 +- 0.11 |
| Departure-weighted supervised head | 0.45 +- 0.02 | 0.42 +- 0.03 | 0.44 +- 0.03 | 0.60 +- 0.02 | 0.67 +- 0.03 | 0.71 +- 0.03 |
| Tuned noise size, no reward | 0.91 +- 0.13 | 0.53 +- 0.11 | 0.54 +- 0.10 | 1.00 +- 0.11 | 0.66 +- 0.08 | 0.70 +- 0.06 |
| Exp 6: tuned noise size + R3d | 1.17 +- 0.33 | 0.57 +- 0.10 | 0.62 +- 0.04 | 1.10 +- 0.23 | 0.69 +- 0.06 | 0.79 +- 0.04 |
| Exp 6: tuned noise size + R4 | 0.93 +- 0.24 | 0.52 +- 0.07 | 0.53 +- 0.08 | 0.94 +- 0.17 | 0.66 +- 0.10 | 0.70 +- 0.10 |

1. **Measured: no reward meets the win rule of Exp 5** (`exp5/summary.md`; conditions met: R2 3, R3d 8, R4 4 of 22).
2. **Measured: the ranking depends on the definition of a departure.** The tuned noise size matches the frozen detector's rate
   almost exactly, but gives only 0.54 and 0.70 of the simulation's rising bubbles, the same as R3d within the spread.
   **Interpretation:** many of its extra departures are short lift-offs at the wall. A matched detector count is not enough.
3. **Measured: every method's mean is below the simulation's number of rising bubbles** at 97, 107 and 117.
4. **Exp 6: the gain did not replicate.** On seeds 0-2, R3d on top of the tuned noise size gave more rising bubbles than the tuned
   noise size alone (0.62 against 0.54, and 0.79 against 0.70). The rule for the repeat was fixed first: the change, averaged over 97 and 107,
   must be positive for all 3 new seeds. **Measured:** seeds 0-2: +0.118, +0.132, +0.015; new seeds 3-5: -0.188, +0.003, +0.136
   (mean -0.016). The rule is not met, so there is no evidence that R3d helps here. Over all 6 seeds the mean change is +0.036, with a 95%
   bootstrap interval of -0.068 to +0.111 (`results/course_analyses/`). The table above shows seeds 0-2 only. R4 adds nothing.
5. **Outside the training range (measured, 2 rollouts per seed).** At 85 the simulation rarely boils (0.84 departures per 100
   frames), and the methods overshoot rising bubbles: S 1.4 (1 rollout), pretrained head 2.0, R3d and R4 2.7, tuned 3.0. At 117,
   no method beats the pretrained head (0.78) clearly. **Interpretation:** R3d, R4 and the tuned noise raise activity in general;
   they do not learn how the rate depends on wall temperature.
6. **S is chaotic (measured).** Changing the start by 1e-4 of each field's std spreads S over 2.2 +- 0.5 departures per 100 frames at
   97 and 5.1 +- 1.1 (V100) or 6.0 +- 0.7 (A30) at 107. Earlier comparisons with one S rollout (1.5 and 7.4) are unreliable,
   in particular the claim that S beats the pretrained head at 107. The S row of `exp5/summary.md` still uses that one rollout.

Limits: R3d and R4 were trained on the frozen detector, so this does not show that timing rewards fail in general. If the detector
changes, they must be trained again. 3 seeds, one backbone (S), one fluid.

## Exp 7: a random-reward control (Dec 7-8, 6 seeds)

All arms start from the tuned noise size. Values: change against the tuned noise size without a reward, as a ratio to the simulation's count, averaged over
Twall 97 and 107; mean and 95% bootstrap interval over 6 seeds (`exp7/verdict.md`). The rules were fixed first (`analysis/NEXT_RUNS.md`).

| Arm | Strict detector | Rising past height 2 | Heat-flux W1 / baseline |
|---|---|---|---|
| Shuffled rewards (control) | +0.087 (+0.007 to +0.174) | +0.076 (-0.004 to +0.158) | 1.19 |
| Rising reward, one weight per rollout | -0.014 (-0.091 to +0.049) | -0.027 (-0.103 to +0.036) | 3.99 |
| Rising reward, local credit | +0.029 (-0.070 to +0.124) | +0.045 (-0.040 to +0.122) | 1.19 |
| R3d (Exp 6, seeds 0-5) | +0.026 (-0.075 to +0.121) | +0.019 (-0.105 to +0.110) | 1.35 |

1. **Measured: no reward passes, and none has a larger mean change than shuffled rewards.**
2. **Measured: on seeds 0-2, shuffled rewards raised the height-1 count by +0.080, about as much as R3d did in Exp 6 (+0.088).** The first Exp 6 gain is therefore no
   evidence for the reward. The positive mean of the shuffled arm is not evidence that random rewards help: it comes mostly from 2 of 6 seeds.
3. **Measured: the update did not raise its own reward.** On the training files, the rising ratio of the `rise` arm changed by -0.04 +- 0.08 from the first to the last
   cycle over the same starts. **Interpretation:** Exp 5-7 test this update at this budget, not timing rewards in general. Exp 8 was planned to test the two explanations separately; it was not run and was replaced by the Fork RL test (`analysis/NEXT_RUNS.md`, `results/fork_rl/`). The update itself also had bugs found on Dec 10 (`future_work/03_audit_claims_checked.md`; fixed in `scripts/posttrain_v2.py`, with `--legacy` for these runs).
4. **Measured: in Exp 5, the cap on each reward term removed the signal in part of the R3d training** (all 8 rollouts at the cap in 3, 11 and 2 of 48 groups). Exp 7's `rise` arms had no cap.

**Stricter test (Dec 8).** A bootstrap over 6 seeds gives intervals that are too narrow, so the arms were tested again with paired t-tests over seeds. Strict count, change against the tuned noise size:
shuffled +0.087 (-0.033 to +0.208), rise -0.014 (-0.116 to +0.088), local credit +0.029 (-0.112 to +0.170), R3d +0.026 (-0.111 to +0.162). Against the shuffled control: rise -0.101 (-0.288 to +0.085),
local credit -0.059 (-0.224 to +0.107), R3d -0.062 (-0.181 to +0.058). No arm, including shuffled, differs reliably from no reward. With 6 seeds, only a difference of about 0.16 to 0.25 would be found
with 80% power, so smaller effects of a reward are not ruled out.
