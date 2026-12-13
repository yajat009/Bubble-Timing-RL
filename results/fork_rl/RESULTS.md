# Fork RL: full results of the locked test

**Run of Dec 8-9, 2026 on one Lambda A100 40 GB. Score computed once, Wednesday, Dec 9, 2:59 PM Pacific, by `scripts/fork_score.py` with the rules frozen on Dec 8. All numbers below come from the saved files in `results/fork_rl/lambda/`.**

## 1. Verdict

**No pass.** The sequential policy did not beat the one-decision (delayed contextual) arm: contextual − RL = −0.0052 (−0.0112 to +0.0007), against a pass bar of +0.0119.

The intervention actually tested is the plan's fallback, **band-limited noise near the wall**, not the residual gain. The gain failed the preflight action check. The noise passed it, but only because more noise reliably *reduces* rises. In the one seed-0 preflight (241 training bubbles), no level raised them (Section 6).

*Secondary, not part of the locked rule and not adjusted for multiple comparisons:* RL's error was also higher than the static model's (static − RL = −0.0049, −0.0095 to −0.0004).

## 2. The locked rules and their outcomes

| Rule (frozen before the run) | Outcome |
| --- | --- |
| 1. RL's error is lower than contextual's by at least δ = 0.0119 | **No:** −0.0052 (RL is worse) |
| 2. Paired 95% interval of (contextual − RL) above 0 | **No:** −0.0112 to +0.0007 |
| 3. Sham does not beat contextual by rules 1 and 2 | Yes: contextual − sham = −0.0107 (−0.0164 to −0.0049); the sham is worse |
| 4. RL's guard errors exceed the static arm's by at most the margins | Yes (Section 5) |

All four must hold to pass; rules 1 and 2 fail.

## 3. Paired contrasts (6 seeds, paired t intervals)

Error = for each stratum (Twall x bubble size), the mean over t = 1 ... 30 frames of |F(t) − F_simulation(t)|, weighted by the simulation's counts. Lower is better. A positive difference means the second arm is better.

| Contrast | Mean difference | 95% interval | Reading |
| --- | --- | --- | --- |
| contextual − RL (**primary**) | −0.0052 | −0.0112 to +0.0007 | RL not better; if anything worse |
| static − RL (secondary, unadjusted) | −0.0049 | −0.0095 to −0.0004 | RL worse than the static model |
| sham − RL | +0.0054 | −0.0027 to +0.0135 | RL not reliably better than the sham |
| contextual − sham | −0.0107 | −0.0164 to −0.0049 | the sham is worse than contextual |
| contextual − RL, without bubbles of uncertain identity (exploratory, not in the rule; **not like-for-like**) | +0.0031 | +0.0001 to +0.0061 | drops 28-52% of each arm's bubbles, a different share per arm, while the simulation reference keeps all of its bubbles |

## 4. Per arm and per seed

**Primary error per seed:**

| Arm | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sequential RL | 0.0708 | 0.0793 | 0.0566 | 0.0462 | 0.0740 | 0.0660 | 0.0655 |
| Sham | 0.0791 | 0.0945 | 0.0683 | 0.0492 | 0.0730 | 0.0612 | 0.0709 |
| Delayed contextual | 0.0672 | 0.0773 | 0.0541 | 0.0473 | 0.0610 | 0.0545 | 0.0602 |
| Static (no change) | 0.0695 | 0.0784 | 0.0534 | 0.0423 | 0.0627 | 0.0568 | 0.0605 |

RL beat contextual in 1 of 6 seeds (seed 3), and static in 0 of 6.

**Fates of the target bubbles** (2,400 per arm and seed, 14,400 per arm):

| Arm | Rise within 30 frames | Absorbed | Collapsed | Still on the wall | Identity uncertain |
| --- | --- | --- | --- | --- | --- |
| Sequential RL | 0.219 | 0.351 | 0.076 | 0.354 | 0.45 |
| Sham | 0.208 | 0.413 | 0.081 | 0.298 | 0.52 |
| Delayed contextual | 0.226 | 0.307 | 0.075 | 0.392 | 0.38 |
| Static | 0.226 | 0.253 | 0.055 | 0.467 | 0.28 |

**What the policies chose** (share of all decisions; 0 = no added noise = static):

| Arm | Noise 0.5 | 1.0 | 0 (none) | 1.5 | 2.0 |
| --- | --- | --- | --- | --- | --- |
| Sequential RL | 0.30 | 0.14 | 0.35 | 0.08 | 0.14 |
| Sham | 0.16 | 0.28 | 0.19 | 0.17 | 0.20 |
| Delayed contextual (first decision) | 0.05 | 0.11 | 0.15 | 0.25 | 0.44 |
| Static | 0 | 0 | 1.00 | 0 | 0 |

The contextual arm acts only at its first decision (the other 5 are "none"); its row is that first decision. RL moved toward "none" and low noise, as preflight predicted, but still added noise in 65% of decisions.

## 5. Cumulative incidence by stratum, and the guards

F(t) = share of target bubbles that rose by frame t (locked test, all 6 seeds pooled; simulation = reference).

| Twall, size | Simulation F(10), F(20), F(30) | Static | Sequential RL | Contextual |
| --- | --- | --- | --- | --- |
| 97, small | 0.000, 0.057, 0.118 | 0.002, 0.011, 0.031 | 0.002, 0.009, 0.028 | 0.002, 0.012, 0.032 |
| 97, medium | 0.011, 0.100, 0.211 | 0.008, 0.032, 0.075 | 0.004, 0.025, 0.062 | 0.006, 0.033, 0.074 |
| 97, large | 0.156, 0.327, 0.446 | 0.112, 0.246, 0.339 | 0.097, 0.233, 0.342 | 0.105, 0.270, 0.362 |
| 107, small | 0.004, 0.063, 0.155 | 0.002, 0.019, 0.041 | 0.001, 0.017, 0.030 | 0.002, 0.017, 0.040 |
| 107, medium | 0.025, 0.118, 0.219 | 0.010, 0.048, 0.103 | 0.006, 0.040, 0.100 | 0.007, 0.044, 0.099 |
| 107, large | 0.248, 0.479, 0.629 | 0.174, 0.346, 0.466 | 0.162, 0.340, 0.452 | 0.167, 0.342, 0.450 |

**Measured:** every arm rises too slowly in every stratum, most of all for small and medium bubbles (about a quarter to a half of the simulation's F(30)). No arm closes this gap.

**Guards** (mean over seeds; margins frozen against the static arm):

| Guard | Static | Sequential RL | RL − static | Margin | Within |
| --- | --- | --- | --- | --- | --- |
| Near-wall heat-flux W1 to the simulation | 2,324 | 2,408 | +84 | 1,492 | yes |
| Vapor fraction error | 0.00455 | 0.00511 | +0.00056 | 0.00096 | yes |
| Whole-field rising-rate error (per 100 frames) | 2.031 | 1.409 | −0.622 | 0.37 | yes (better) |

Sham: 2,437, 0.00543, 0.974. Contextual: 2,651, 0.00506, 1.638.

**Per seed (RL):** heat-flux W1 2,886, 2,350, 1,773, 1,810, 2,822, 2,804; vapor error 0.0092, 0.0047, 0.0060, 0.0011, 0.0063, 0.0034; rising-rate error 2.03, 2.10, 1.59, 1.15, 0.75, 0.82.

**Interpretation:** added noise raises the whole-field rising count (more bubbles pass 1 length unit somewhere in the field), while the tracked wall bubbles rise no sooner. It mostly breaks them up and merges them, which shows in the absorbed share and in the identity-uncertain share (0.28 static, 0.45 RL).

## 6. Preflight (seed 0, 241 training bubbles, every level against "none", same noise)

**Planned action, a residual gain: action check failed.**

| Gain | Fates changed | F(30) | Change (95%) |
| --- | --- | --- | --- |
| 0.5 | 23% | 0.191 | +0.025 (−0.005 to +0.055) |
| 0.75 | 17% | 0.170 | +0.004 (−0.020 to +0.029) |
| 1 (static) | 0% | 0.166 | 0 |
| 1.5 | 33% | 0.178 | +0.012 (−0.017 to +0.042) |
| 2 | 47% | 0.174 | +0.008 (−0.028 to +0.045) |

**The plan's one pivot, band-limited near-wall noise: passed, but only downward.**

| Noise | Fates changed | F(30) | Change (95%) |
| --- | --- | --- | --- |
| 0 (static) | 0% | 0.203 | 0 |
| 0.5 | 24% | 0.199 | −0.004 (−0.036 to +0.027) |
| 1.0 | 37% | 0.212 | +0.008 (−0.033 to +0.050) |
| 1.5 | 48% | 0.162 | −0.041 (−0.081 to −0.002) |
| 2.0 | 56% | 0.112 | −0.091 (−0.136 to −0.047) |

The frozen action gate uses a 98.75% interval (4 levels compared with "none"). With it, only noise 2.0 passes; noise 1.5 (95% interval above) does not.

Speed: 61 frames/s for one pair, 66 batched; 32 needed. The locked result matches the preflight: there was no action that made bubbles rise sooner, so the best a policy could do was add no noise.

## 7. Training

18 runs (3 arms x 6 seeds), each about 4,800 forks (267 to 285 updates of about 18 forks; 7.2 s per update). Training ran from about 9:47 PM Tue to 8:11 AM Wed.

| Run | Rise, first / last 30 updates | Final entropy |
| --- | --- | --- |
| RL, seeds 0-5 | 0.21/0.21, 0.19/0.20, 0.23/0.24, 0.22/0.22, 0.19/0.22, 0.23/0.24 | 1.48, 0.42, 0.84, 0.95, 1.23, 1.58 |
| Sham, seeds 0-5 | 0.21/0.20, 0.19/0.18, 0.23/0.24, 0.22/0.24, 0.20/0.22, 0.23/0.24 | 1.26, 1.07, 0.53, 1.18, 0.78, 1.45 |
| Contextual, seeds 0-5 | 0.22/0.20, 0.20/0.21, 0.22/0.23, 0.22/0.24, 0.19/0.23, 0.25/0.24 | 1.38, 0.80, 0.34, 1.50, 1.01, 1.24 |

(The uniform policy's entropy is 1.61.) **Measured:** the rise rate on the training forks did not increase in a way that differs between RL and sham.

## 8. What the paper can say

- **Measured, in one seed-0 preflight of 241 training bubbles:** with this frozen Bubbleformer-S and head, neither a near-wall residual gain nor band-limited near-wall noise made wall bubbles rise sooner. The gain changed fates without a detectable change in the rise rate; the noise only lowered it (significant at the frozen gate for noise 2.0 only).
- **Measured:** a policy over these actions, trained with paired common-noise forks and delayed first-passage credit, does not beat a one-decision control. Secondary and unadjusted: it is also slightly worse than no intervention (static − RL = −0.0049, interval −0.0095 to −0.0004). The matched sham is worse still.
- **Interpretation:** the missing rises are not reachable by changing the noise near the wall; the deficit sits in the backbone's interface dynamics. This agrees with the audit (too few, larger, merged bubbles) and with Exp 5-7.
- **Limits:** one backbone, one fluid, two test temperatures. The tracker gate failed before the run (30% uncertain identities in the tuned development rollouts, against a 20% limit), and in the test the tracker is unsure about 28-52% of target bubbles depending on the arm. The 2,400 test bubbles per arm and seed are 866 to 917 distinct bubbles (in 239-240 parent states) seen with different noise, and all arms and seeds share the same 80 start windows (40 per temperature). Scores are against the simulation with a heuristic tracker, not against human labels or real boiling. The fork count (4,800) rests on an optimistic toy; δ covers sampling noise only.

## 9. Spend and files

| Item | Value |
| --- | --- |
| Machine | 1x A100 40 GB PCIe, us-south-2, $1.99/hour |
| Running | About 8:55 PM Tue Dec 8 to 4:37 PM Wed Dec 9 (terminated), about 19.5 hours |
| Of which idle | About 3 hours after training and 1.5 hours after the test, while the Mac was offline |
| Total | **About $39 to $40** (Lambda's Sunday invoice gives the exact amount), against the $150 cap |

Files in `results/fork_rl/lambda/`: `fork_results.tar` (all 24 evaluation files, 18 trained policies with their logs, preflight files; sha256 59e6117f...), `score_noise.log` (the locked score), `train_noise.log`, `eval_noise.log`, `preflight.log`, `preflight_noise.log`, `preflight_gain_report_s0.json`, `preflight_noise_report_s0.json`, `env.log`. The run's design and code: *The Lambda compute files* (PDF) (the frozen plan is summarized in the report, Appendix A).

## 10. What an exact re-score needs

The locked score can be recomputed from these files, which are not all in the GitHub repo:

| File | Where now | Why |
| --- | --- | --- |
| `results/fork_rl/lambda/fork_results.tar` (sha256 59e6117f...) | Mac only (too large for git) | The 24 evaluation files with every fate |
| `reference_eval.npz` | HPC3 `/pub/ynagaraj/fork_rl/`, and inside `fork_pack.tar` | The simulation curves, heat flux and rates at 97 and 107 |
| `fork_pack.tar` and `fork_pack.tar.sha256` (sha256 fb862376...) | Mac `~/Desktop/fork_rl_lambda/`, HPC3 | Everything the run started from |
| `starts_eval.npz` | Inside `fork_pack.tar`, HPC3 | The 80 true start windows of the test |
| BubbleML 2.0 revision and file hashes | Not recorded | The simulation files on HPC3 were downloaded without a pinned revision |
| A per-file hash manifest | Not written | To check every file above at once |

`results/fork_rl/frozen.json` and `scripts/fork_score.py` are in the repo. Running `python scripts/fork_score.py --root <folder with eval/ and reference_eval.npz>` gives the locked score.

*Revised Dec 9 after an outside audit: wording only; the locked score and every number from it are unchanged.*
