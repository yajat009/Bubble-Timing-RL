# Step 2 results: where the rises are lost (Dec 11–12, 2026)

Step 2 of the plan (start-state test) and the oracle tests T-A/T-B have run. Then two follow-ups: a re-contact split and a head ablation. Code is on branch `main`. Raw masks are kept off git for rescoring after the tracker check (step 1, still open). All numbers use the strict tracker unless noted; the locked rule differs by at most 0.01. No threshold was calibrated on Twall 97 or 107, but sections 3–6 explored variants on them and chose each next step from what they showed. For this line of work (head fields, near-wall gate) 97 and 107 are no longer fully untouched test data: a later pass there is supportive, and a clean claim needs an unseen Twall. Statement types as in 01: **[Measured]** or **[Inference]**.

## 1. Start-state test: the deficit is there one forecast from a true state

`scripts/start_state_v2.py`, results in `results/start_state/`. 229 start/time pairs (80 locked evaluation starts × 100/150/200 frames; pairs past the end of the simulation skipped for every source), 35-frame static forks, same fork noise for true and model states, head seeds 0–2. Cost about $2 (Lambda A100, 1 h).

F(30), all wall bubbles **[Measured]**:

| Start | Twall | Simulation | Head + noise (locked static arm) | Head, zero noise | Backbone only |
|---|---|---|---|---|---|
| True simulation state | 97 | 0.29 | 0.20 | 0.23 | 0.25 |
| True simulation state | 107 | 0.34 | 0.23 | 0.31 | 0.30 |
| Model's own state | 97 | 0.29 | 0.18 | 0.14 | 0.14 |
| Model's own state | 107 | 0.34 | 0.23 | 0.24 | 0.27 |

- From true states, small and medium bubbles rise at about a quarter to a half of the simulation's rate with the locked static arm, large ones at about 80%. So the one-step map is at fault, not only error build-up **[Inference]**.
- Removing the head closes 57% (97) and 65% (107) of the gap from true states, with no size class above the simulation. In the model's own rollouts, the backbone alone drifts (97, large: 0.24 vs 0.33 with the head and 0.49 in the simulation). Two problems: the head's one-step damage and the backbone's long-rollout drift **[Inference]**.
- Median bubble size (simulation 32–34 cells) and heat flux (within about 6%) stay close for every version **[Measured]**. Size-class comparisons are not corrected for multiplicity.

## 2. Oracle tests: pinch-off is normal; lift and re-contact are not

`scripts/oracle_v2.py`, `scripts/oracle_paired.py`, results in `results/oracle/`. Departures catalogued from the simulation (118–146 per cell), head seeds 0–2, paired 95% intervals. Cost about $6.80 (about $5.80 of it idle while the launching Mac slept).

| Test | Twall 97 (sim / model) | Twall 107 (sim / model) |
|---|---|---|
| T-A: pinch within 10 frames, start 1–5 frames before | 0.85 / 0.82 (n.s.) | 0.73 / 0.71 (n.s.) |
| T-A: rise within 30 frames | 0.84 / 0.61 | 0.73 / 0.51 |
| T-B: climb 1 l_c, start 1–3 frames after detachment | 0.85 / 0.71 | 0.86 / 0.73 |
| T-B: rise speed, model ÷ sim | 0.85 | 0.88 |
| T-B: touches the wall again within 10 frames | 0.19 / 0.53 | 0.26 / 0.53 |

- By the reading table in 01, T-B passes (climb ≥ 70% of simulation, speed ≥ 0.7×) and T-A pinch is near normal, which would point to drift and pushforward. That table does not look at wall re-contact, the largest gap **[Inference]**.
- `climb30` was added because the locked rise rule can count a just-detached bubble whose center already sits at row 8 as risen at once (`tests/test_oracle.py` shows this with a frozen model).
- The T-B target was not found in 20% of starts at 107 and 7% at 97; those are left out.

## 3. Re-contact split: the extra contact is mostly merging, in the first predicted frame

`scripts/oracle_recontact.py`, results in `results/oracle/recontact/` (CPU, no cost) **[Measured]**:

| Within 10 frames of detaching | 97 sim / model | 107 sim / model |
|---|---|---|
| Merges with a wall bubble | 0.17 / 0.40 | 0.22 / 0.46 |
| Merges in the first predicted frame (exploratory, added after seeing results) | 0.04 / 0.22 | 0.09 / 0.30 |
| Real fall-back | 0.01 / 0.09 | 0.02 / 0.05 |

Model bubbles that merge rise within 30 frames about 71% of the time, against 87–91% for those that never touch the wall again (association only). At 128 × 128 a very thin gap can look joined, and the split cannot tell a leftover piece of the same bubble from a new one.

## 4. Head ablation: the head causes about two-thirds of the extra merging

Same oracle starts, head seed 0, HPC3 free GPU (no cost), results in `results/oracle/noise_off/` **[Measured]**:

| | 97: sim / head + noise / zero noise / backbone | 107: same |
|---|---|---|
| Merge within 10 frames | 0.17 / 0.41 / 0.28 / 0.26 | 0.22 / 0.49 / 0.34 / 0.31 |
| Merge in first frame | 0.04 / 0.24 / 0.13 / 0.11 | 0.09 / 0.35 / 0.26 / 0.16 |
| T-B climb 1 l_c | 0.85 / 0.71 / 0.76 / 0.79 | 0.86 / 0.70 / 0.76 / 0.81 |
| T-A rise within 30 | 0.84 / 0.61 / 0.73 / 0.73 | 0.73 / 0.53 / 0.61 / 0.64 |

Zeroing the noise is not enough: at 107 the head's own correction still adds first-frame merges. The backbone alone pinches slightly less often than the simulation at 107 (0.67 vs 0.73).

## 5. Split-head test: the damage comes from the head's shape (dfun) correction

Pre-registered as Block 2c in `future_work/plans/EXPERIMENT_PLAN.md` (rules committed before the run: 1460507; scorer before the results were read: 444eeb8, 1fdedb5). Same starts, head seed 0, noise on, HPC3 free GPU (no cost). **dfun** = the head's residual on the signed distance only; **tv** = on temperature and velocity only. `scripts/split_head_score.py`, results in `results/split_head/` **[Measured]**:

| Twall 97 / 107 | Simulation | Head (all fields) | dfun only | tv only | Backbone only |
|---|---|---|---|---|---|
| T-B: merge within 10 frames | 0.17 / 0.22 | 0.41 / 0.49 | 0.40 / 0.49 | 0.25 / 0.31 | 0.26 / 0.31 |
| T-B: climb 1 l_c | 0.85 / 0.86 | 0.71 / 0.70 | 0.71 / 0.72 | 0.79 / 0.80 | 0.79 / 0.81 |
| F(30), all, from true states | 0.29 / 0.34 | 0.20 / 0.22 | 0.18 / 0.23 | 0.26 / 0.32 | 0.25 / 0.30 |
| F(30), all, from own rollouts | 0.29 / 0.34 | 0.20 / 0.23 | 0.16 / 0.22 | 0.19 / 0.26 | 0.14 / 0.27 |

- **Rule 1 holds: the dfun residual causes the head's damage.** tv closes 95–123% of the gap between the full head and the backbone, dfun -32% to 11%. For merges this is partly true by construction: the mask is dfun > 0, so tv equals the backbone and dfun equals the full head in forecast frames 1–5 (checked: no cell differs), and most merges happen there. The F(30) result from true states is not by construction.
- From true states, tv is 0.03 (97) and 0.02 (107) below the simulation; both 95% intervals include 0.
- **Rule 2 (tv as a fix without training): not shown.** From own rollouts, tv minus full head is -0.01 [-0.06, +0.04] at 97 and +0.04 [-0.01, +0.09] at 107; the rule needed a lower end above -0.05 at both. No overshoot; median blob size, vapor share and heat flux (at most 8% high) pass.
- From own rollouts, tv stays 0.10 (97) and 0.08 (107) below the simulation, with intervals that exclude 0: turning off the shape correction does not cure the long-rollout deficit **[Inference]**.
- One head seed. Twall 97 and 107 were also used to find this variant, so a claim needs fresh seeds and other temperatures.

## 6. Fresh seeds 1–5: dropping the shape correction is not safe as a plain switch

Pre-registered as Block 2d (879d7ac, before the run). Arms full head and tv (temperature and velocity only), head seeds 1–5, the same 229 pairs, HPC3 free GPU (no cost). `scripts/tv_seeds_score.py`, results in `results/tv_seeds/` **[Measured]**:

| F(30), all wall bubbles | Simulation | Full head | tv only | tv minus full head [95%] |
|---|---|---|---|---|
| True states, 97 | 0.29 | 0.21 | 0.27 | +0.06 [0.04, 0.08] |
| True states, 107 | 0.34 | 0.23 | 0.30 | +0.07 [0.04, 0.09] |
| Own rollouts, 97 | 0.29 | 0.20 | 0.19 | -0.01 [-0.04, +0.03] |
| Own rollouts, 107 | 0.34 | 0.26 | 0.28 | +0.01 [-0.02, +0.05] |

- **Rule G (the one-step gain repeats): yes**, in all 5 seeds at both Twall.
- **Rule S (safe in rollouts): no.** The rise rate is not worse (lower ends -0.04 and -0.02, limit -0.05), but at 107 the state drifts: vapor share 0.042 against 0.034 in the simulation and 0.031 with the full head; median blob 42 cells against 34 and 37. Both miss the 10% limit. 97 passes. The prediction (S holds) was wrong.
- **Rule R (helps rollouts): no.**
- The shape correction is therefore needed somewhere in long rollouts and harmful at departure: fix it, do not drop it **[Inference]**.
- A t interval over the five per-seed differences gives the same reading for F(30).

## 7. Near-wall gate: better short forecasts, not safe in rollouts

Arm **gate**: the full head, but its shape (dfun) residual is 0 near the wall and full above a height. The height was picked on the six training Twall only (Block 2e; four candidates; rule committed before the run, 9328975), frozen at coarse row 16 = 2 l_c (fefc0e8), then run once at 97 and 107 with head seeds 1–5 (Block 2f). HPC3 free GPU, no cost. Results in `results/gate_dev/` and `results/gate_seeds/` **[Measured]**:

| F(30), all wall bubbles | Simulation | Full head | Gate at 2 l_c | Gate minus full head [95%] |
|---|---|---|---|---|
| Training Twall, true states | 0.29 | 0.18 | 0.25 | +0.07 [0.04, 0.09] |
| Training Twall, own rollouts | 0.29 | 0.22 | 0.21 | -0.02 [-0.05, +0.02] |
| 97, true states | 0.29 | 0.21 | 0.27 | +0.06 [0.04, 0.08] |
| 107, true states | 0.34 | 0.23 | 0.30 | +0.07 [0.04, 0.09] |
| 97, own rollouts | 0.29 | 0.20 | 0.18 | -0.02 [-0.051, +0.002] |
| 107, own rollouts | 0.34 | 0.26 | 0.27 | +0.01 [-0.03, +0.05] |

- **Rule G (one-step gain): yes**, in all 5 seeds at both Twall.
- **Rule S (safe in rollouts): no**, at both Twall, by small margins. 97: the lower end is -0.051 (limit -0.05), and the vapor share is 0.021 against 0.026 in the simulation and 0.022 with the full head. 107: the median blob is 39 cells against 34 and 37 (limit 10%). The prediction (S holds) was wrong, as in Block 2d.
- At 97 all five seeds are below the full head in own rollouts (t interval over seeds -0.041 to -0.006), so this is more than a technical miss **[Inference]**.
- **Rule R (helps rollouts): no.** Own rollouts stay 0.12 (97) and 0.08 (107) below the simulation.
- The gate does remove most of the extra vapor of the tv arm at 107 (0.035 against 0.042; simulation 0.034).
- As the plan says, adjusting the head by hand stops here. Better one-step departures do not carry over to rollouts with any of the variants tried (zero noise, no head, tv, gate) **[Inference]**.

## 8. Pushforward pilot: stop

Block 3P of `plans/EXPERIMENT_PLAN.md`, rules written before the run; details in [05_pushforward_plan.md](05_pushforward_plan.md). Bubbleformer-S without the head, fine-tuned on Twall 90, 98 and 106 for 4,000 steps, two training seeds per arm, scored on Twall 94, 102 and 110 (216 start / time pairs). **A0** = plain one-step training continued, **A1** = trained on its own forecasts 5 or 10 frames ahead. HPC3 free GPUs. `scripts/pushforward_score.py`, results in `results/pushforward/pilot/` **[Measured]**:

| Own rollouts, all three Twall | Simulation | Untouched | A0 | A1 |
|---|---|---|---|---|
| F(30), all wall bubbles | 0.339 | 0.227 | 0.217 | 0.227 |
| F(t) error (simulation itself 0.021) | | 0.064 | 0.060 | 0.081 |
| Median blob, cells | 32 | 37 | 35 | 45 |
| Wall bubbles | 948 | 963 | 938 | 772 |
| Vapor share | 0.0309 | 0.0328 | 0.0299 | 0.0305 |
| Heat-flux proxy | 54,700 | 54,900 | 56,000 | 58,500 |

- A1 minus A0 in F(30): +0.009 [-0.012, +0.030]; per seed -0.010 and +0.029. Condition 1 (at least +0.04, both positive) and condition 2 (a third of the gap) fail.
- **Condition 3 fails: A1's bubbles are too large**, pooled and at Twall 110, where heat flux (73,800 against 64,100) and vapor fail as well. **Decision: stop.**
- Short forecasts stay intact (F(30) from true states 0.276 against 0.280; one-step loss 4% higher), so condition 4 holds.
- Fewer, larger, merged bubbles is what loss on uncertain targets is expected to give (blur). The pilot does not test that explanation **[Inference]**.
- Plain extra training changes little, so the backbone was not simply under-trained.
- Intervals resample starts for fixed training seeds. Two seeds, one recipe: this does not show that every form of rollout training fails.

## 9. Full training run and final test: no pass

Ten models (A0 and A1, five new training seeds, the pilot's recipe), each scored once at Twall 97, 107 (229 pairs) and at the unseen 85, 117 (240 pairs). Exploratory, because the pilot said stop. `scripts/pushforward_final_score.py` (rules in code before any trained model was scored there), results in `results/pushforward/full/` **[Measured]**.

- **All four pass rules fail.** F(t) error from own rollouts at 97 / 107: A1 0.082, A0 0.061, untouched backbone 0.073, full head 0.053, simulation 0.016 (bar 0.036). A1 minus A0: +0.021 [+0.018, +0.025] over seeds, worse in all five.
- F(30), A1 minus A0: 97 +0.004 [-0.015, +0.023]; 107 +0.003 [-0.039, +0.046]; 117 -0.024 [-0.045, -0.002]; 85 +0.046 [+0.022, +0.070], where the simulation is already below every model.
- A1's bubbles are too large at 97 and 107 (43 cells against 32 and 34), as in the pilot.
- Unseen check of sections 1 and 4 (`scripts/unseen_head_check.py`, exploratory): at 117 the full head is 0.11 below the simulation from true states and 0.05 below the backbone alone, as at 97 and 107. **At 85 the sign flips: the model makes too many bubbles rise** (0.16 against 0.09 in own rollouts).

## What this changes in the plan

- **Step 3 (neck-cut correction) is deprioritized:** pinch-off is not the bottleneck **[Inference]**.
- **Pushforward fine-tuning is not first either:** the largest gap appears in the first predicted frame **[Inference]**.
- **Split-head test done (section 5):** the shape correction causes the head's damage; dropping it everywhere is not safe in rollouts at Twall 107 (section 6, fresh seeds 1–5).
- **Blocks 2e and 2f are done (section 7):** the near-wall gate is not safe in rollouts either. No training-free change of the head fixed the rollouts. What remains needs training (rollout / pushforward fine-tuning of the backbone, with a head refitted to it), which costs GPU money and needs Yajat's go-ahead. Pushforward, set aside after section 3, is back as a candidate because the rollout deficit survives every fix of the one-step map.
- **Step 1 is done (Dec 13): the tracker misses its rule** on recall (0.81 [0.63, 1.00] on model clips, rule 0.85; precision 1.00). It may undercount the model's rises. See the limitations in [06_summary_for_writeup.md](06_summary_for_writeup.md).
