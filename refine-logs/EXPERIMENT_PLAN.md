# Experiment Plan

**Problem**: Bubbleformer-S produces too few rising bubbles; small and medium wall bubbles rise at 0.26–0.47 of the simulation's rate within 30 frames (locked Fork RL test, static arm).
**Method Thesis**: Find where the rises are lost (tracker, start state, pinch-off or lift), then test a fixed neck-wall correction against the unchanged model with the same starting states and noise.
**Date**: Dec 11, 2026 (written from `future_work/01_*`, revised plan of Dec 10; ARIS `/experiment-plan` format)

All pass and kill thresholds below are proposals fixed before the runs. They are not changed after results are seen (CLAUDE.md rule 6).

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
- Setup details: first archive the raw locked results (`fork_results.tar`, `reference_eval.npz`, `starts_eval.npz`) with SHA-256 checksums. **Labels come from a human (Yajat or a second labeler), never from Claude.**
- Success criterion: precision and recall ≥ 0.85 on model clips.
- Failure interpretation: fix the tracker before any GPU run.
- Priority: MUST-RUN. CPU only, $0, 1–2 h of labeling.

### Block 2: Start-state test and oracle tests (step 2)
- Claim tested: C1, C2.
- Dataset / split: Twall 97 and 107 for scoring (no calibration), same target bubbles as the locked test.
- Compared systems: unchanged S + frozen head + tuned noise, started (a) from true simulation windows, (b) from the saved model parents at 100/150/200 frames. T-A: windows ending 1–5 frames before a simulated pinch-off. T-B: windows ending 1–3 frames after a simulated departure.
- Metrics: F(30) per size stratum, T-A pinch probability within 10 frames, T-B share reaching 1 length unit and rise velocity, fall-back rate.
- Setup details: 30–60 frame forecasts; same noise seeds in (a) and (b); `strict=True` tracker.
- Success criterion (reading, not pass/fail): deficit from simulation starts → one-step map at fault; deficit only from model parents → errors build up (add pushforward arm A1). T-B < 70% of simulation or rise velocity < 0.7× → post-detachment dynamics wrong, skip surgery (Branch B fine-tune).
- Priority: MUST-RUN. 2–5 A100-h, $5–10.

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
- Risk: an ARIS review loop tunes the work toward an AI reviewer's taste. Mitigation: pass/kill rules fixed here; reviewer may ask for more checks but may not move thresholds.
- Risk: idle GPU hours. Mitigation: terminate the instance after each milestone; human checkpoint before each launch.
- Risk: leaking test data into calibration. Mitigation: `fork_dev_gates.py` guard; thresholds from training Twall only.

## Final Checklist
- [x] Main tables covered (C0–C3)
- [x] Novelty isolated (mechanism split of an event-rate failure)
- [x] Simplicity defended (rule-based fix before any training)
- [x] Frontier contribution: RL only as an optional timing test
- [x] Nice-to-have separated (B5)
