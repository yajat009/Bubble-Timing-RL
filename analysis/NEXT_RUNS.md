# Next runs on HPC3 (Nov 30 - Dec 11)

Run everything from the repo root on HPC3, after `git pull`. Each step lists its job, its cost, what it writes,
and what to look at. Steps 1-4 use only files that already exist on `/pub`. Steps 1, 2 and 3 can be submitted
together. Exp 5 should wait for steps 1-4 (see "Gate" below).

All scripts were tested end to end on small synthetic data, with a fake backbone for the GPU scripts.
They have not yet run on the real files.

| # | What | Command | Cost | Output |
|---|---|---|---|---|
| 1 | Recompute the tables with the fixed departure count | `sbatch scripts/recompute_tables_v2.sbatch` | about 1-2 h, no new rollouts | overwrites `results/v2/*.md`, `results/posttrain/rollout_timing_*.md`; new `results/v2/departure_table.md` |
| 2 | R3 wall diagnostics, Table 8 comparison (RVV, KL), Exp 2 reward sanity, Exp 1 clips | `sbatch scripts/diagnostics_cpu.sbatch` | about 1-2 h, CPU work | `results/diagnostics/rollout_diagnostics_Twall_{97,107}.md`, `reward_sanity.md`, `results/exp1_labels/` |
| 3 | Held-out head-noise check, Exp 3 short-horizon event audit | `sbatch scripts/diagnostics_gpu.sbatch` | about 1-2 GPU-h | `results/diagnostics/heldout_residuals.md`, `short_horizon_events.md`, `short_horizon_events_head.md` |
| 4 | Exp 1 labeling (you, by hand) | copy `results/exp1_labels/` to your Mac, fill `labels.csv`, then `python scripts/score_labels_v2.py` | about 1-2 h of labeling | `results/exp1_labels/score.md` |
| 5a | Exp 5: 3 independent pretrained heads | `sbatch --array=0-2 scripts/exp5_pretrain.sbatch` | 3 x about 0.5 GPU-h | `/pub/.../head_pretrained_s{0,1,2}.pt` |
| 5b | Exp 5: R3d and R4, 3 seeds each | `for R in R3d R4; do for S in 0 1 2; do sbatch -J e5-$R-s$S scripts/exp5_run.sbatch $R $S; done; done` | 6 x about 4 GPU-h | `results/posttrain/exp5/eval_<R>_s<S>/` |
| 5c | Exp 5 (optional): R2, 3 seeds, for the Pareto plot | the same loop with `R2` | 3 x about 4 GPU-h | same |
| 5d | Exp 5: baselines (S alone, 3 pretrained heads, Gaussian noise at sigma 1 and 0.5) | `sbatch scripts/exp5_baselines.sbatch` | about 1 GPU-h | `results/posttrain/exp5/eval_baselines/` |
| 5e | Exp 5 summary and Pareto plot | `python scripts/summarize_exp5_v2.py` | seconds | `results/posttrain/exp5/summary.md`, `pareto.png` |

Jobs 5b-5d need the heads from 5a: submit them with `--dependency=afterok:<5a job id>`, or after 5a finishes.

## What each result decides

1. **Recompute.** Rates rise by 0-7%. If any conclusion in `results/v2/RESULTS.md` changes, update the text.
2. **R3 diagnostics.** In `rollout_diagnostics_Twall_97.md`, compare `_R3s0` with `_head`:
   - many more `small wall blobs` with no more `bubbles on wall` -> the detector is being gamed;
   - higher `wall-row liquid fraction` or `liquid superheat` -> R3 heats the wall (through the quiet-period term).
   The RVV and KL rows give the exact Table 8 comparison for S and L (signed and absolute, 200 frames and whole rollout).
3. **Exp 2.** Pass: R3d and R3 penalize drop, duplicate and stretch by more than 2 noise scales; `shift` near 0 is the
   expected blind spot (write it in the paper). If R3d fails on duplicate, the waiting-time term needs more weight.
4. **Held-out noise.** Ratio clearly below 1 at Twall 97 and 107 (and about 1 at 90, 98, 106) -> the head is
   under-dispersed on held-out files; say so in Limitations, and expect the noise baseline to do relatively well.
5. **Exp 3.** The key figure: recall and precision of departures against field error at 10, 20 and 50 frames.
6. **Exp 1.** Pass: precision and recall >= 0.85 within 3 frames, separately for simulation and rollout clips.

## Gate for Exp 5 (from the Nov 26 plan)

Run 5b-5e only if Exp 1 passes on rollout clips and Exp 2 passes for R3d. If Exp 1 fails on rollouts, fix the
detector first, because every Exp 5 number depends on it. Steps 5a and 5d can run before the gate (they are cheap
and do not use the reward).

**Change on Dec 6: the reward runs start before the Exp 1 labels exist.** The code never needed the labels; the gate
protects the interpretation, not the run. What this changes:
- The win rule, the rewards and the settings stay as fixed below. Nothing is tuned on these runs.
- `summarize_exp5_v2.py` prints the gate status (pending, passed or FAILED) at the top of the summary.
- If Exp 1 later fails on rollout clips, the R3d and R4 heads were trained on a faulty signal: fix the detector and
  train them again. R2 does not use the detector in its reward, so its heads stay valid; only its departure columns
  must be scored again.
- `detector_checks_v2.py` gives label-free evidence meanwhile. It does not replace Exp 1.
- The runs use free-gpu (`bash scripts/exp5_submit_free.sh`), because the shared class allocation is almost used up.

## Exp 5 win rule (fixed before running)

A reward wins if it beats every baseline (S, pretrained head, noise sigma 1 and 0.5) by more than 2 std on both
departure-rate error and waiting-time W1, at both Twall 97 and 107, with a heat-flux histogram W1 at most 1.5 times
the pretrained head's. `summarize_exp5_v2.py` applies it. The std is over the 3 training seeds (each from its own
pretrained head), not over evaluation rollouts.

## Code changes behind these runs

- `flow_matching_head.py`: `NoiseHead` (Gaussian-noise baseline) and `load_head` (`none`, `noise[:sigma]`, or a path).
- `eval_posttrain_v2.py`, `eval_seeds_v2.py`: accept `noise[:sigma]` heads (`--scales` gives the residual size).
- `pretrain_head_v2.py`: `--seed` and `--out-file`. `posttrain_v2.py`: `--pretrained`.
- `posttrain_common.reference_statistics` also returns the simulation's heat flux and coarse vapor mask.
- Not included (after Dec 11): trained non-RL baselines (multi-step fine-tuning, event-weighted flow matching),
  Exp 4 (probabilistic probe), a second regime or an extrapolative Twall.

## Added Dec 1 after the peer review (patch 0003)

| # | What | Command | Cost | Output |
|---|---|---|---|---|
| R1 | Table 8 audit: RVV against start frame 0-1000, 200 frames, S and L, Twall 97/107 | `sbatch scripts/review_checks.sbatch rvv` | about 1 GPU-h | `results/diagnostics/rvv_start_sweep.md` |
| R2 | Unseen-temperature audit, Twall 85 and 117 (the only other unused files; extrapolation) | `python scripts/download_bubbleml_v2.py 85 117`, then `sbatch scripts/review_checks.sbatch unseen` | download + about 2 GPU-h | `results/v2/rollout_timing_Twall_{85,117}_S.md` |
| R3 | Exp 5 rescaled-noise baseline (pretrained heads with samples scaled to the true residual size) | `sbatch --dependency=afterok:<5a id> scripts/exp5_rescaled.sbatch` | about 1 GPU-h | `results/posttrain/exp5/eval_rescaled/` |
| R4 | Exp 5 reward runs now use 1,000-frame rollouts by default (`BUNDLES=200`, time limit 16 h) | unchanged `exp5_run.sbatch` call | about 8 GPU-h per run | as before |

Smoke-test first: `posttrain_v2.py ... --iters 1 --bundles 200` and `eval_seeds_v2.py --heads x=rescale:1,1,1,1:<head> --seeds 0 --twalls 97`.
R1, R2 and R3 need no labels. R4 still waits for the Exp 1 gate. `summarize_exp5_v2.py` does not read `eval_rescaled` yet:
compare it by hand with the other baselines, or add it to the baseline list there.

## Added Dec 7 (Yajat: run as many useful experiments as possible)

| # | Question | Command | Cost |
|---|---|---|---|
| X1 | Does one tuned noise size, chosen on training files, do as well as a reward? | `sbatch scripts/exp5_tuned_rescale.sbatch` | about 2 GPU-h |
| X2 | Does a supervised loss that stresses departures do as well as a reward? 3 seeds | `sbatch scripts/exp5_event.sbatch <seed>` | 3 x about 0.6 GPU-h |
| X3 | What are the departures that the second detector does not confirm? | `python scripts/detector_disagreement_v2.py` | CPU |

X1 and X2 were designed before any Exp 5 reward result existed. They are not in the fixed win rule; `summarize_exp5_v2.py`
reports the fixed rule and a stricter rule that includes them. `eval_seeds_v2.py` now saves each rollout's vapor mask, so if
Exp 1 fails, the evaluations can be scored again with a corrected detector without a GPU (the R3d and R4 heads would still
need new training). Queue: free-gpu first; a run that is stopped there continues on the class allocation.

### Second batch, Dec 7, 1:30 AM (deadline: Dec 8, 6 AM)

| # | Question | Command | Cost |
|---|---|---|---|
| X4 = Exp 6 | Does a reward (R3d, R4; 3 seeds) add anything once the head's noise size is corrected with the tuned factors? Compare with `rescaledtuned`. | `sbatch scripts/exp6_run.sbatch <reward> <seed>` | 6 x about 4 GPU-h, free-gpu |
| X5 | Do the rankings hold with a stricter definition of a departure? | `sbatch scripts/exp5_resave.sbatch <base or rescaled>`, then `python scripts/rescore_rollouts_v2.py` | about 2 GPU-h, then CPU |

Exp 6 is exploratory. It was designed after X1 chose alpha = 0.75 on the training files and after the first Exp 5 run (R4 seed 0)
showed no gain over the pretrained head, but before any held-out result of `rescaledtuned`.
| X7 | Does the pretrained head ever produce the right departure rate, so that a reward has something to select? | `python scripts/reward_support_v2.py` | CPU |

Leave-one-out credit for W1 (kCGM) is not used in Exp 5 or Exp 6: there, W1 compares each rollout's own waiting times with the
simulation, so each rollout already has its own reward. It would matter if W1 were computed on the pooled group.

### Confirmation of Exp 6 (fixed on Dec 7, 12 PM, before the runs)

Claim to test: R3d on top of the tuned noise size gives more rising bubbles than the tuned noise size alone. It was found on seeds 0-2.
New seeds 3, 4, 5 (new pretrained heads, `scripts/exp6_confirm.sbatch`). Measure: height-1 count in `crossings.md`, as a ratio to the
simulation; for each seed, (tuned + R3d) - (tuned), averaged over Twall 97 and 107. Confirmed if the difference is positive for all 3
new seeds and the mean ratio moves toward 1. Report it whatever it shows. The seeds 0-2 result is not counted as confirmation.

**Result (Dec 7, 4:50 PM): not confirmed.** Seeds 3, 4, 5: -0.188, +0.003, +0.136.

## Analysis paper and RL diagnosis (Dec 7, 12:30 PM; fixed before the runs)

The paper is an audit first; the reward training is a case study that the audit judges.

| # | Question | Command | Cost |
|---|---|---|---|
| A1 | Do S and L lack bubbles at 85, 97, 107, 117 when each is an ensemble of 8, and do snapshot statistics show it? | `scripts/audit_ensemble.sbatch <S or L> <Twall>` | 8 jobs, about 0.3-1 GPU-h each |
| X10 | Are high-reward rollouts better, or lucky? | `python scripts/rl_signal_v2.py` | CPU |
| X11 | How many frames does it take to see a 10, 20 or 40% deficit? | same | CPU |
| E7 | Exp 7: `shuffled` control, `rise` (detector-free reward), `riselocal` (credit to the next 100 frames); on the tuned noise size, seeds 0-2 | `scripts/exp7_run.sbatch <arm> <seed>` | 9 x about 3.5 GPU-h |

Rules for Exp 7. Baseline: `rescaledtuned`, same seeds. The `rise` arms are trained on the height-1 count, so they are judged on
counts they were not trained on: the strict detector and the height-2 count. An arm helps if, averaged over Twall 97 and 107, both ratios
move toward 1 for all 3 seeds against the baseline AND the mean change is larger than that of `shuffled`, with a heat-flux histogram W1 at
most 1.5 times the baseline's. If `shuffled` changes the counts as much as R3d did in Exp 6, the Exp 6 gain did not come from the reward.

Found in the old logs (measured): the cap of 10 noise scales per reward term removes the signal when the head is far from the target. In
Exp 5, R3d had groups in which all 8 rollouts were at the cap, so the update had no reward signal: 3, 11 and 2 of 48 (seeds 0, 1, 2).

**Exp 7, extended to 6 seeds (fixed on Dec 7, 6:10 PM, before any held-out Exp 7 result was read).** The Exp 6 repeat showed that the change
from training differs by 0.3 between seeds, so 3 seeds cannot decide. All 3 arms also run with seeds 3, 4, 5 (free-gpu; the baselines are
`eval_confirm_tuned_s{3,4,5}`). The 3-seed rule above is still reported. Main rule with 6 seeds (`exp7_verdict_v2.py`): for each seed, the change against
the tuned noise size without a reward, averaged over Twall 97 and 107, in the strict rate ratio and in the height-2 ratio. An arm helps if the
95% bootstrap interval over seeds (exact enumeration) is above 0 for both, the mean change is larger than that of `shuffled` for both, and the mean
heat-flux histogram W1 is at most 1.5 times the baseline's. If some seeds are not finished by Dec 8, 4 AM, the table says how many are in.

## Exp 8: does any reward beat random rewards? (fixed on Dec 8, 11 AM, before the runs)

Why (measured, Exp 7 training logs, 6 seeds): on the training files, the `rise` arm did not raise its own reward. The rising ratio changed by -0.04 +- 0.08 from
the first to the last cycle over the same 12 starts (`shuffled`: +0.04 +- 0.02). So Exp 5-7 may test a weak optimizer, not the rewards.

| # | Question | Command | Cost |
|---|---|---|---|
| 8A | Positive control: can the same update raise something easy (size of the head's samples; vapor fraction)? Control: shuffled. Seeds 0-2 | `scripts/exp8a_run.sbatch <arm> <seed>` | 9 x about 1.5 GPU-h |
| 8B | Does the rising reward work when it searches 4 numbers (noise size per field and its slope with Twall) instead of 3.9M weights? Control: the same search with shuffled scores. Seeds 0-5 | `scripts/exp8b_run.sbatch <arm> <seed>` | 12 x about 4.5 GPU-h |

Rules.
- 8A: the update works for a quantity if its mean rises from cycle 1 to cycle 4 (same 12 starts) in all 3 seeds, by more than in every `shuffled` seed. If it fails for both
  quantities, Exp 5-7 say nothing about the rewards themselves, only about this update at this budget.
- 8B (main test): per seed, search minus shuffled search, averaged over Twall 97 and 107, in the strict rate ratio and the height-2 ratio (neither is trained on). The reward helps if both 95%
  bootstrap intervals over the 6 seeds are above 0, the mean change against the tuned noise size is above 0 for both, and the heat-flux W1 is at most 1.5 times the
  baseline's. Twall 85 and 117 are secondary: does the learned slope reduce the overshoot at 85 (tuned: about 3 times the simulation)?
- One test decides: 8B. No arm is added or dropped after results are read. A larger weight-space run (groups of 24, more iterations) is only planned if 8A passes.

**Status (Dec 8, 11 AM): on hold until Yajat approves the plan.** The jobs were stopped within 3 minutes; no training step was done.

### Exp 8, revised plan (Dec 8, after an independent audit; nothing has run; waits for Yajat's approval)

This replaces the Exp 8 rules above.
- **8A adds a `noisy` arm:** the amplitude reward with noise, so that only 40% of its variance is real (like the rising reward, by the half-split check). If `amplitude` passes and `noisy` fails,
  the noise of the reward explains Exp 5-7. Pass for an arm: its trained quantity rises from cycle 1 to cycle 4 by more than in the same-seed `shuffled` run in 3 of 3 seeds, and the mean
  difference is more than twice the std of `shuffled` over seeds. 12 runs, about 18 GPU-h.
- **8B, bug fixed:** candidates did not share noise, although the header said so. Now all candidates at one Twall get the same start and the same noise at every step (tested).
- **8B, gate:** a candidate with a mean departure ratio (frozen detector) outside 0.8-1.25 ranks below all candidates inside.
- **8B adds a `grid` arm:** 12 fixed settings, scored once with the same reward and gate. The shuffled search only shows that the reward carries information; the grid shows whether a search is needed.
- **8B rule, one main measure:** strict rate ratio, mean over Twall 97 and 107, 6 seeds, paired t-tests. The reward helps if the 95% intervals of (search - shuffled search) and of
  (search - tuned noise size) are both above 0, the departure ratio is in 0.8-1.25, and the heat-flux W1 is at most 1.5 times the tuned noise size's. The strict and height-2 counts move together with
  the trained height-1 count, so they are not independent evidence; the departure ratio and the heat flux are the independent checks. 18 runs, about 63 GPU-h.
- **8B is calibration of 4 numbers with a reward, not RL.** The paper must call it that.
- **Full RL with groups of 24 is dropped** for this paper.
- Not taken from the audit: it says Exp 7 used 500-frame rollouts; it used 1,000 (`exp7_run.sbatch`, `--bundles 200`).

**Exp 8 was not run. It is replaced by the fork plan in `FORK_RL.md` (Dec 8).**
