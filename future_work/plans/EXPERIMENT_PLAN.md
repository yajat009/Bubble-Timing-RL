# Experiment Plan

**Problem**: Bubbleformer-S produces too few rising bubbles; small and medium wall bubbles rise at 0.26–0.47 of the simulation's rate within 30 frames (locked Fork RL test, static arm).
**Method Thesis**: Find where the rises are lost (tracker, start state, pinch-off or lift), then test a fixed neck-wall correction against the unchanged model with the same starting states and noise.
**Date**: Dec 11, 2026 (written from `future_work/01_*`, revised plan of Dec 10)

All pass and kill thresholds below are proposals fixed before the runs. They are not changed after results are seen (project rule 6).

## Claim Map

| Claim | Why it matters | Minimum convincing evidence | Linked blocks |
|---|---|---|---|
| C0: the rise deficit is real, not a tracker artifact | Every later number uses the tracker | Precision and recall ≥ 0.85 within 3 frames on blind model clips, `strict=True` | B1 |
| C1: the deficit is (or is not) present one step from true states | Decides one-step fix vs pushforward training | F(30) ratio from simulation starts vs from model parents, same targets and noise, paired interval | B2 |
| C2: the model can (or cannot) complete pinch-off and lift a detached bubble | Separates "cannot pinch" from "cannot lift", which need different fixes | T-A pinch probability and T-B rise rate against the simulation | B2 |
| C3: a fixed neck-wall correction restores rises without distorting size or heat flux | The main positive result, if it holds | F(t) error ≤ 0.036 with paired interval excluding 0; size and heat-flux guards pass | B3, B4 |
| C4 (optional): choosing *when* to correct beats the fixed rule | Only reason RL comes back | RL arm beats fixed-rule arm on the locked metric | B5 |

## Paper Storyline

- Main result must show: C0, then C1 and C2 as the mechanism, then C3 if it passes.
- Appendix can support: per-stratum tables, re-attachment rates, Twall 85 and 117 checks.
- Experiments intentionally cut: Bubbleformer-L (rising ratio 0.25 vs S 0.29, so capacity does not fix it), diffusion from scratch, PDE foundation models, solver-in-the-loop. Fine-tune and CRPS retrofit run only if B3 fails.

## Experiment Blocks

### Block 1: Tracker against blind human labels (step 1)
- Claim tested: C0.
- Why this block exists: the departure detector failed its labeling gate (precision 0.70); the lifecycle tracker is unsure of 28–52% of target identities.
- Dataset / split: clips from simulation, static model and noise arms; source hidden from the labeler. Use `bubble_labeling_kit.zip` (project files).
- Compared systems: `lifecycle.table(..., strict=True)` vs human labels; `strict=False` reported next to it.
- Metrics: precision and recall of "rise" within 3 frames; agreement on which extra crossings under noise are real departures vs fragments.
- Setup details: first archive the raw locked results (`fork_results.tar`, `reference_eval.npz`, `starts_eval.npz`) with SHA-256 checksums. **Labels come from a human (Yajat or a second labeler), never from an AI assistant.**
- Success criterion: precision and recall ≥ 0.85 on model clips.
- Failure interpretation: fix the tracker before any GPU run.
- Priority: MUST-RUN. CPU only, $0, 1–2 h of labeling.
- **Result (Dec 13, 96 labels by Yajat): NO PASS.** Strict tracker, model clips: precision 1.00, recall 0.81 [0.63, 1.00] (rule: both at least 0.85). Simulation: 0.89 and 0.87. The tracker is not changed: no time to recompute everything, and the labels must not be used to tune it and then to judge it. Tables: results/tracker_labels/score.md and rates.md (the second is exploratory).
- Ready to label (Dec 12): `results/tracker_labels/`, 96 clips from the six training Twall (full-head rollouts and simulation, shuffled, source hidden), one outlined bubble per clip. Label with `python3 scripts/label_fates_v2.py`, then score with `scripts/score_fate_labels_v2.py`. Pass, fixed before labeling: strict tracker on the model clips, precision and recall at least 0.85, a rise counting as right within 3 frames. Do not open `answer_key.json` or the second half of `scripts/make_fate_clips_v2.py` before labeling. The noise-arm clips of the first draft of this block are left out: the gate and tv work made that question less urgent.

### Block 2: Start-state test and oracle tests (step 2)
- Claim tested: C1, C2.
- Dataset / split: Twall 97 and 107 for scoring (no calibration), same target bubbles as the locked test.
- Compared systems: unchanged S + frozen head + tuned noise, started (a) from true simulation windows, (b) from the saved model parents at 100/150/200 frames. T-A: windows ending 1–5 frames before a simulated pinch-off. T-B: windows ending 1–3 frames after a simulated departure.
- Metrics: F(30) per size stratum, T-A pinch probability within 10 frames, T-B share reaching 1 length unit and rise velocity, fall-back rate.
- Setup details: 30–60 frame forecasts; same noise seeds in (a) and (b); `strict=True` tracker.
- Success criterion (reading, not pass/fail): deficit from simulation starts → one-step map at fault; deficit only from model parents → errors build up (add pushforward arm A1). T-B < 70% of simulation or rise velocity < 0.7× → post-detachment dynamics wrong, skip surgery (Branch B fine-tune).
- Priority: MUST-RUN. 2–5 A100-h, $5–10.

### Block 2c, exploratory: split-head test (written Dec 12, before the run)

- Question: the head's residual lowers the rise rate from true states but seems to steady long rollouts (results/oracle/noise_off, results/start_state/arms). Which of its fields does which?
- Arms (frozen head seed 0, random noise on, tuned output_scale): **dfun** = the residual is added to the signed distance only; **tv** = added to temperature and the two velocities only. Next to the existing arms: noise (all four fields), backbone (none), simulation. Same 300 oracle events (T-A, T-B) and the same 229 start-state pairs. No training, free HPC3 GPU.
- Known without running: the vapor mask is dfun > 0, and the fields act on each other only through the next backbone call. So in forecast frames 1–5 of a fork from a true state, the tv mask must equal the backbone mask and the dfun mask must equal the noise mask. This is a check of the code, not evidence. It also means that the head's share of the **first-frame** merges (noise minus backbone) already comes from dfun. The run is informative only for frames 6 and later, for climb and F(30), and for the arms' own rollouts.
- Prediction: dfun behaves like noise (many merges, low F(30) from true states); tv behaves like backbone from true states. Open, with a weak guess of yes: whether tv also keeps the own-rollout states as good as noise does.
- Comparisons use the HPC3 seed 0 noise arm (same noise, same GPU type), 95% paired bootstrap (events, or starts).
- Reading rule 1, "the dfun residual causes the head's damage": at BOTH Twall, for T-B merges within 10 frames and for F(30) of all wall bubbles from true states, tv closes at least half of the noise-to-backbone gap with a tv minus noise interval that excludes 0, and dfun closes less than half of it. If dfun closes at least half and tv does not, the damage comes from temperature and velocity. Anything else: mixed, no single field to switch off.
- Reading rule 2, "tv is a candidate fix without training": rule 1 holds, and from own rollouts at BOTH Twall (a) the tv minus noise interval for F(30) of all wall bubbles has its lower end above -0.05, (b) F(30) is not above the simulation by more than 0.05 in total, (c) median blob size, vapor share and heat flux are each within 10% of the simulation or at least as close to it as noise. If (a) fails because the interval is wide, the answer is "not shown", not "no".
- Limits: one head seed, many comparisons, rules chosen after seeing the noise / backbone results. A pass would need the other seeds and a long rollout before any claim.

- **Result (Dec 12, job 60539014): rule 1 holds (the dfun residual causes the damage); rule 2 not shown** (97: tv minus noise -0.009 [-0.059, +0.039] from own rollouts; every other condition passes). Table: results/split_head/table.txt, future_work/04_step2_results.md section 5.

### Block 2d, confirmation on fresh seeds: temperature / velocity-only head (written Dec 12, before the run)

- Question: Block 2c left open whether dropping the dfun residual (arm **tv**) is safe in the model's own rollouts. One seed gave tv minus noise -0.009 [-0.059, +0.039] at Twall 97.
- Data: head seeds 1–5 only (seed 0 chose the variant and is not pooled in), arms noise and tv, the same 229 start-state pairs. Noise was already run at seeds 1 and 2 on Lambda; it is rerun here so that both arms share noise and GPU type. Free HPC3 GPU.
- Measure: F(30) of all wall bubbles, strict rule, tv minus noise. 95% bootstrap that resamples starts and seeds (crossed). With 5 seeds the seed part of the interval is rough, so the five per-seed differences are always shown.
- Rule S (safe): from own rollouts at BOTH Twall, the lower end of tv minus noise is above -0.05, F(30) is not above the simulation by more than 0.05, and median blob size, vapor share and heat flux are each within 10% of the simulation or at least as close to it as noise. Not safe: at either Twall the upper end is below -0.05, or another condition fails. Otherwise: not shown.
- Rule G (one-step gain repeats): from true states at BOTH Twall, the lower end of tv minus noise is above 0.
- Rule R (helps rollouts): from own rollouts at BOTH Twall, the lower end of tv minus noise is above 0. Expected to fail at 97.
- Prediction: G holds, S holds, R fails.
- What follows: S and G hold -> tv becomes the static baseline candidate, and the next free test is a long rollout (departure counts and heat flux against the simulation) plus Twall values not used here. S fails -> keep the full head in rollouts; the shape correction must be fixed, not dropped. In every case the own-rollout deficit that remains is the backbone's and needs training (not free, so ask first).
- Limits: the same starts and the same two Twall as the tests that suggested tv; not a held-out test of temperature.

- **Result (Dec 12, jobs 60544479 and one resubmission): G yes, S no, R no.** S fails at Twall 107 on the state checks (vapor share 0.042 vs 0.034, median blob 42 vs 34 cells), not on F(30). The prediction that S holds was wrong. Table: results/tv_seeds/table.txt.

### Block 2e: pick the height of a near-wall gate on training Twall only (written Dec 12, before the run)

- Why: the shape (dfun) correction hurts departures (2c), but dropping it everywhere lets vapor build up in rollouts at Twall 107, mostly high above the wall (2d, looked at after scoring). Arm **gate** = the full head, except that the signed-distance residual is 0 below a height and full above it.
- Project rule 2: thresholds come from training Twall. The idea came from 97 and 107, so the height must not. An earlier draft fixed it at coarse row 32 from the 97 / 107 data; it was never run and is dropped. Row 32 stays only as one of four candidates.
- Candidates: gate center at coarse row 16, 24, 32 or 48 (2, 3, 4, 6 l_c above the wall), linear taper of 4 rows on each side. No other values will be tried.
- Data: starts_train.npz (Twall 90, 94, 98, 102, 106, 110; 8 starts each), snapshots 100 / 150 / 200 frames, true and own-rollout states as in the start-state test, head seeds 0–2, arms noise, tv and the four gates. Free HPC3 GPU. The head was trained on these Twall, so its errors may be smaller here than on 97 / 107.
- Measures: F(30) of all wall bubbles (strict), median blob size, vapor share, heat flux; pooled over all six Twall, and for the cool (90, 94, 98) and hot (102, 106, 110) groups.
- A candidate is eligible if (i) from own rollouts, in BOTH groups, median blob size, vapor share and heat flux are each within 10% of the simulation or at least as close to it as noise; (ii) from own rollouts, pooled, its F(30) is at most 0.02 below noise; (iii) from true states, pooled, it closes at least half of the noise-to-tv gain in F(30). If tv is not above noise there, the step ends: nothing to gate.
- Pick: the eligible candidate with the highest pooled F(30) from true states; among eligible candidates within 0.01 of it, the LOWEST gate (it changes the head least). None eligible: stop, no run at 97 / 107.
- Point estimates decide the pick; intervals are printed. That is fine for choosing, not for claiming.

- **Result (Dec 12, jobs 60546596 and 60549334): PICK = coarse row 16** (2 l_c; taper rows 12 to 20). Eligible: 16 and 24. Rows 32 and 48 fail the blob-size check in the hot group. True-state F(30): simulation 0.291, noise 0.183, tv 0.255, gate16 0.249, gate24 0.252. Own rollouts: noise 0.223, gate16 0.208 (-0.015 [-0.052, +0.022]), gate24 0.220. Table: results/gate_dev/table.txt. **Frozen from here on.**

### Block 2f: one confirmation of the frozen gate (written Dec 12, before Block 2e ran)

- Runs once, only if 2e picks a gate. Arm gate at the picked height, Twall 97 and 107, head seeds 1–5, the 229 pairs; noise and tv reused from 2d. `scripts/tv_seeds_score.py results/tv_seeds 1,2,3,4,5 gate<row> results/gate_seeds`.
- Change before the run (Dec 12, no height picked yet, 2e results not read): Yajat asked for Lambda, so 2f runs on one A100 (`scripts/gate_confirm_lambda.sh`). Random numbers differ between GPU types, so the noise arm is rerun there at seeds 1–5 and the comparison uses only Lambda files: `scripts/tv_seeds_score.py results/gate_confirm 1,2,3,4,5 gate<row>`. tv is not rerun. Rules and limits are unchanged.
- Change before the run (Dec 12, gate frozen at row 16, nothing run at 97 / 107): the free A30 queue is open again, so 2f starts there (`scripts/gate_confirm.sbatch`) and reuses the A30 noise and tv files of 2d, as first planned: `scripts/tv_seeds_score.py results/tv_seeds 1,2,3,4,5 gate16 results/gate_seeds`. The Lambda version is the fallback if the free jobs are bumped and Yajat approves the cost. Whichever finishes first is the one confirmation; the other is not run.
- Rules: S (safe) and G (one-step gain) of Block 2d with the gate in place of tv, same limits; R is reported.
- Prediction: G holds, S holds, R fails.
- 97 and 107 were used for exploration in blocks 2c and 2d, so a pass is supportive, not clean. A clean check needs an unseen Twall (85 or 117), whose 512 x 512 data is not on HPC3 yet.
- S or G fails: stop adjusting the head by hand. The remaining options need training; ask first.

- **Result (Dec 12, job 60549833, free A30; the Lambda version was not run): G yes, S no at both Twall, R no.** Own rollouts, gate16 minus noise: 97 -0.023 [-0.051, +0.002], 107 +0.005 [-0.028, +0.045]; state checks fail on vapor share at 97 and median blob size at 107. The prediction that S holds was wrong. Adjusting the head by hand stops; training needs Yajat's go-ahead. Table: results/gate_seeds/table.txt.

### Block 3P: pushforward fine-tune of the backbone (written Dec 12; pilot approved Dec 12, full run not approved)

- Replaces Block 3 as the next step. Block 3 (neck cut) stays below unchanged but is deprioritized: pinch-off is near normal (future_work/04, section 2). Reasons, settings and costs: future_work/05_pushforward_plan.md.
- Claim tested: the rise deficit in own rollouts is drift of the one-step-trained backbone, and training on its own short rollouts reduces it.
- Baselines on the locked F(t) error at Twall 97 / 107 (files of Blocks 2–2f): backbone alone 0.020 from true states, 0.073 from own rollouts; full head 0.053 (seeds 1–5, A30) to 0.065 (seeds 0–2, A100) from own rollouts (locked value 0.0605, six seeds); simulation continuation 0.016.
- Arms, equal gradient steps, same target frames and order: **A0** one-step training continued; **A1** pushforward, 1 or 2 no-gradient bundles (uniform), share of unrolled samples 0 to 50% over the first quarter. Full Bubbleformer-S weights, original loss, Lion with 200 warm-up steps to 1e-5, cosine to 1e-6, weight decay 0.1, batch 8, no head.
- Data: fine-tune on Twall 90, 98, 106; every choice on 94, 102, 110; 97 and 107 (and 85, 117 if approved) once at the end with everything frozen.
- Checks before the pilot: speed and memory over 200 steps with every sample unrolled twice; exact weights after a kill and resume at step 200. One GPU type per comparison.
- Pilot: 2 training seeds per arm, 4,000 steps, free HPC3 GPU, about 8 GPU-hours. 24 new starts per development Twall x 100 / 150 / 200 frames; S, A0, A1, no head. Pooled over Twall, times and seeds.
- Conditions (own rollouts unless stated, point estimates): (1) A1 minus A0 in F(30), all wall bubbles, at least 0.04 and positive for both seeds; (2) A1 closes at least 1/3 of the S-to-simulation gap in F(30), and its F(t) error is below S and A0; (3) vapor share, median blob size, heat flux each within 10% of the simulation or at least as close as S, pooled and at Twall 110 alone, and F(30) at most 0.05 above the simulation; (4) from true states F(30) at most 0.02 below A0, one-step loss at most 5% above A0.
- Decision, read in this order: (3) or (4) fails -> **stop**. A0 alone closes 1/3 of the gap and beats S on F(t) error -> **pause**, S was under-trained, redesign. All four hold -> **go**. A1 minus A0 below 0.02 or seeds disagree in sign -> **stop**. Anything else -> one extension of both arms to 8,000 steps, scored once by the same order; anything but go is then a stop.
- Full run (after a go, Block 1, and a separate approval): the pilot's recipe and steps, A0 and A1, 5 new training seeds each. About 20 (4,000 steps) or 37 (8,000) A30-hours free on HPC3, or $24–30 / $42–52 on Lambda, hard cap $60.
- **Pass** (once, all): (1) A1's mean F(t) error from own rollouts at most 0.036, and A1 better than A0, S without head and the static arm on the same starts; (2) A1 above A0 in F(30) at both 97 and 107; (3) condition (3) at both Twall; (4) at 85 and 117 the same direction as (2) and F(30) at most 0.05 above the simulation. Intervals for (1) and (2): paired t over the 5 seeds and bootstrap over starts, both must exclude 0. Without 85 and 117 a pass is "supportive, on explored Twall", not "confirmed". Rules (2) and (3) without the 0.036 bar: "partial improvement", not a pass.
- Pilot approved by Yajat (Dec 12, free HPC3 only). Details fixed before the run: target frames start at frame 115 or later, so that every input window lies after frame 100; drop path 0.2 in the gradient step as in the original training, off in the model's own forecasts; 32-bit; the extension is a fresh run from the public checkpoint with its own 8,000-step schedule, so that the full run can repeat it exactly; "seeds disagree in sign" means one A1 minus A0 difference above 0 and one below; the one-step loss uses 216 fixed development windows. Code: `scripts/pushforward_v2.py`, `scripts/pushforward_score.py`, `tests/test_pushforward.py`. Preempted jobs are resubmitted at most twice.
- One Gemini review round (Dec 12) on the draft: adopted 5 seeds with t intervals, 2 pilot seeds, equal recipe in pilot and full run, shorter unroll with equal target frames, warm-up, the ordered decision table, comparison with A0 for short forecasts, resume and memory checks, labels before the full run. Not adopted: loosening the 0.036 bar (reviewers may add checks, not move thresholds).
- **Pilot result (Dec 13): STOP, condition 3 fails.** Own rollouts: A1 minus A0 +0.009 (seeds -0.010, +0.029); median blob 45 cells against 32 (simulation) and 37 (S); F(t) error 0.081 against 0.064 (S) and 0.060 (A0). Condition 4 holds. Table: results/pushforward/pilot/table.txt. The full run is therefore exploratory.
- **Final test (Dec 13, once, all 10 models): NO PASS, all four rules fail** (A1's F(t) error 0.082, bar 0.036, worse than A0 in all 5 seeds). Table: results/pushforward/full/table.txt.
- **Changes for the deadline (Dec 12, 11:55 PM PT, before any pilot result was read).** The write-up is due Sunday 11:59 PM; Yajat asked to skip nothing and approved Lambda up to $60 after the pilot.
  - The full run starts now on free GPUs, in parallel with the pilot, instead of waiting for a go: it costs nothing, and its recipe (4,000 steps, batch 8) was already fixed. Training seeds 10–14. The pilot is still scored once by its own table. If the pilot says stop or extend, the full run is reported as **exploratory**, whatever it shows.
  - It also starts before the tracker labels (Block 1). No result may be called confirmed until they exist.
  - Lambda is used only after the pilot is scored, only for seeds that are not finished on HPC3, hard cap $60 in all. A0 and A1 of one seed always run on the same GPU type. If a seed finishes on both, the HPC3 pair counts.
  - Final test, once: the ten models, S and the static arm at Twall 97 and 107 (the existing 229 pairs) and at the unseen Twall 85 and 117 (40 new starts each, `starts_unseen.npz`). Pass rules unchanged. Fewer than 5 finished pairs by Sunday 6 PM: scored with the pairs that exist and called partial.
  - Training state is now written to the node's disk first (the shared disk stalled during the pilot). The weights are not affected (restart test repeated on the CPU).
- Priority: next, after approval.

### Block 3: Fixed neck-wall correction vs the unchanged model (step 3)
- Claim tested: C3.
- Compared systems: no correction; redistance-only control; neck rule at h_c ∈ {1, 1.5, 2} coarse cells; size gate at the 75th/90th/95th percentile of simulation departure sizes. Neck and size thresholds calibrated on training Twall only.
- Setup details: label wall-attached vapor components, find the minimum-width row between wall and bulge, cut below h_c, rebuild the SDF by distance transform, at most one cut per bubble, velocity untouched. Same starting states (both kinds from B2) and same noise. New code behind a flag.
- Metrics: locked F(t) error (static 0.0605, δ = 0.0119), whole-field rising ratio, departure-size Wasserstein distance, re-attachment and fall-back within 10 frames, median area (simulation 44 cells), rising wait (simulation 15 frames), heat-flux W1, vapor fraction.
- Success criterion: F(t) error ≤ 0.036 with paired interval excluding 0; rising ratio ≥ 0.6 at Twall 97; cut-bubble rise velocity within 30% of simulation; heat-flux W1 within the locked margin; frozen ratio 0.8–1.25; Twall 85 overshoot ≤ 1.5.
- Kill: rising-ratio gain < 0.1 at both Twall; > 50% of cut bubbles re-attach or fall back; surgery removes > 2% of vapor volume.
- Failure interpretation: go to the fine-tune branch (three-arm pilot, $25–40).
- Priority: MUST-RUN if B2 says pinch-off fails. 2–6 A100-h, $5–15.

### Block 4: Confirm the correction (step 4)
- Claim tested: C3. 3 head seeds at Twall 97, 107, 85 and 117. 6–12 A100-h, $15–25. MUST-RUN only if B3 passes.

### Block 5: RL for timing only (step 5)
- Claim tested: C4. Locked fork harness, fixed correction as the comparison arm; first a preflight showing that the timing choice changes F(30). 15–20 A100-h, $30–40. NICE-TO-HAVE.

## Run Order and Milestones

| Milestone | Goal | Runs | Decision gate | Cost | Risk |
|---|---|---|---|---|---|
| M0 | Archive and checksum locked results | R000 | Checksums written | $0 | Raw files only on HPC3 / old Lambda disk |
| M1 | Tracker validated | R001–R002 | P, R ≥ 0.85 | $0 | Needs human labeling time |
| M2 | Mechanism | R010–R013 | Reading table in B2 | $5–10 | Finding pinch-off windows in 97/107 needs the CPU departure pass (R003) |
| M3 | Correction | R020–R026 | B3 pass / kill | $5–15 | Cut bubbles re-merge with the wall |
| M4 | Confirmation | R030 | B3 rule on 3 seeds | $15–25 | Seed variance |
| M5 | RL timing | R040–R041 | Beats fixed rule | $30–40 | Same failure as Fork RL |

## Compute and Data Budget
- Total estimated GPU-hours: 25–43 A100-h on Lambda, about $55–90 at $1.99/hour; cap $100.
- Data preparation needs: BubbleML 2.0 512 x 512 fields for training and test Twall from Hugging Face (pin revision); Bubbleformer-S checkpoint; the saved model parents of the locked test.
- Human evaluation needs: blind labels for B1.
- Biggest bottleneck: human labels (B1) and moving the locked parents onto a new Lambda instance.

## Risks and Mitigations
- Risk: an AI review loop tunes the work toward an AI reviewer's taste. Mitigation: pass/kill rules fixed here; reviewer may ask for more checks but may not move thresholds.
- Risk: idle GPU hours. Mitigation: terminate the instance after each milestone; human checkpoint before each launch.
- Risk: leaking test data into calibration. Mitigation: `fork_dev_gates.py` guard; thresholds from training Twall only.

## Final Checklist
- [x] Main tables covered (C0–C3)
- [x] Novelty isolated (mechanism split of an event-rate failure)
- [x] Simplicity defended (rule-based fix before any training)
- [x] Frontier contribution: RL only as an optional timing test
- [x] Nice-to-have separated (B5)
