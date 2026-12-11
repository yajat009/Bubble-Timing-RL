# Physics-based and hybrid corrections (including neck/detachment correction) for missing bubble departures and rises in Bubbleformer

Compiled 2026-12-10. About 16 searches and fetches (alphaXiv, web). This builds on `research_notes/Bubble departure timing methods/boiling_departure_physics.md` (cited below as "prior notes") and `reports/Bubble departure timing methods.md` ("prior report"). Material already covered there is not repeated: departure-frequency correlations, Flash-X Halton sites and wait time, detection methods, ML boiling metrics, and RPI/CHF relevance. Points where these notes add to or disagree with the earlier ones are marked **[ADD]** or **[DISAGREE]**.

Project facts these notes take as given (from the project, not re-verified): Bubbleformer emulator on BubbleML 2.0 subcooled FC-72, Twall 97 and 107, 128×128 grid. Rising-bubble ratio vs simulation is about 0.3 at Twall 97 and about 0.6 at Twall 107. A "rise" means the bubble center passes 1 length unit above the wall. Frozen-backbone add-ons (noise, RL, residual heads) failed.

Unit conversions used below:
- FC-72 capillary length l_c = 0.73 mm, and t_c = 8.6 ms (Bubbleformer Table 3).
- The subcooled FC-72 domain is 11.68 mm on 512×512 ([Bubbleformer Table 1](https://arxiv.org/abs/2507.21244)). That is 16 l_c, so the native cell is l_c/32.
- If the project's 128×128 grid is a 4× downsample of the full domain (an assumption: check this), one coarse cell = 0.125 l_c ≈ 0.091 mm.

---

## Q1. Neck/detachment correction: what it is, how to implement it on a learned SDF, and how to keep fields consistent

### Takeaway
Interface-capturing CFD already uses explicit "detect thin structure, then force topology change" algorithms. The best documented is "manifold death" (Chirco, Popinet, Zaleski et al.), which perforates films below a chosen thickness h_c and makes breakup timing grid-independent, losing under 1.3% volume. On a Bubbleformer SDF the simplest analogue has four steps:
1. Find the connected vapor component attached to the wall.
2. Measure its horizontal width profile and find the neck.
3. If the neck is narrower than h_c (about 1 to 2 coarse cells), flip the neck cells to liquid.
4. Rebuild the SDF with a distance transform, or redistance it.

The alternative trigger is a size gate: cut when the attached bubble grows past a departure size. That size should be calibrated from the simulation itself, not taken from Fritz, because BubbleML is 2D (see Q3). Both rules can be built in a few days. However, no published work applies such a rule to a learned emulator, so whether downstream dynamics stay correct is unknown and must be tested.

### Cited Findings
- **Numerical breakup is grid-scale in VOF and level-set methods** — [Chirco et al., "Manifold death", arXiv:2111.05668](https://arxiv.org/abs/2111.05668):
  - VOF films rupture "when their thickness reaches the order of the grid size", and "by refining the grid the breakup events are delayed".
  - For standard level-set methods, "an intrinsic breakup length scale (equal to the grid size or smaller, depending on the LS method) exists", and "mass/volume evaporation occurs when the filaments become thinner than the cell size".
  - The authors say they are "not aware of any similar mechanisms (either promoting reconnection or blocking it) for the Level-Set method."
- **How manifold death detects and cuts thin structures** — [Chirco et al.](https://arxiv.org/abs/2111.05668):
  - Detection uses quadratic moments of an indicator φ = 2C−1 over a ball of radius ≈ h_c. The eigenvalue signs (the "signature") flag sheets and ligaments.
  - A multilevel (coarsened-grid) version lets h_c be chosen independently of the mesh.
  - Holes are cut by setting C to the other phase in cubes of size h_c. They are called only every t_h, with at most n_h holes per call.
  - Holes smaller than the sheet thickness "will re-close to minimize the energy of the system".
  - If cuts happen every step the result is "unphysical". If t_h is too large, numerical breakup happens first.
- **Manifold death results** — [Chirco et al.](https://arxiv.org/abs/2111.05668):
  - With fixed h_c, breakup time becomes almost grid-independent. In the bag-breakup case it is 108.5 on all three grids, against 115.0–119.2 uncontrolled.
  - Smaller h_c gives later breakup.
  - Volume lost is a staircase "smaller than 1.3%".
  - Enstrophy jumps appear at each hole creation but "last for a very short period".
  - Signature cost is 1.9–7.2% of solver time.
- Related recent work on explicit topological surgery for 2D filament breakup in tracked interfaces ("Microscale Topological Surgery"). Only the abstract was seen — [arXiv:2606.27615](https://arxiv.org/abs/2606.27615) (2026-06)
- **Departure physics and the neck** — [Cannon, Endres, Mädler, Avila, arXiv:2609.24342](https://arxiv.org/abs/2609.24342) (2026-09):
  - A quasi-static attached bubble detaches when its h(V) curve turns vertical (∂V/∂h = 0). Detachment of spreading (non-pinned) bubbles is "always axisymmetric".
  - Fritz's maximum volume is V = 0.887 λ³ φ₀³ (φ₀ in radians). It is accurate at small contact angle but overpredicts as φ₀ → π. The largest stable bubble is V = 18.96 λ³.
  - The contact radius "reach[es] a maximum before the contact line recedes and the bubble detaches". This footprint signature can be measured on an SDF.
  - Code is on Zenodo (10.5281/zenodo.20720640).
- **Force-balance departure models** (Klausner et al. 1993, Zeng et al. 1993), as described by [Colombo & Fairweather, IJHMT 2015 (White Rose repository)](https://eprints.whiterose.ac.uk/id/eprint/83557/1/104%20Colombo%20Fairweather%20Int%20J%20Heat%20Mass%20Tran.pdf):
  - Forces: surface tension (with advancing/receding contact angles and contact diameter), buoyancy (4/3)πR³(ρv−ρl)g, unsteady growth drag −πρlR²(3/2·Ṙ² + R·R̈), quasi-steady drag, shear lift, hydrodynamic pressure, and contact pressure (σ/R)(πd_w²/4).
  - Departure happens when ΣF_x > 0 (sliding) or ΣF_y > 0 (lift-off).
  - The mechanistic model reached about 27% average error over a database, and lift-off tends to be underestimated. Zeng et al. report 19% for R113 lift-off.
  - These are 3D spherical-bubble models with empirical inputs (contact diameter d_w = d_B/15, fixed angles).
- **Bubbleformer's own departure-radius formula** — [Bubbleformer App. B.5.1](https://arxiv.org/abs/2507.21244):
  - It sets the constant-heat-flux wait times with R_d = 0.4251·ψ·√(2Bo) (Han and Griffith), where ψ is the static contact angle in radians and Bo is based on l_c.
  - Since l_c is the capillary length, Bo = 1, so D_d ≈ 1.20·ψ·l_c. That is the same as classical Fritz D_d = 0.0208·θ[deg]·l_c (1.19·ψ·l_c). At ψ = 90°, D_d ≈ 1.9 l_c ≈ 1.4 mm. (Arithmetic is mine.)
- Flash-X boiling uses "a dynamic contact angle ... to consider inertial effects", and nucleation embryos are "2–3 local grid cells". The fetched NASA TFAWS paper gives no angle values and no pinch-off treatment — [TFAWS 2024 paper](https://tfaws.nasa.gov/wp-content/uploads/TFAWS2024-AT-04-Paper.pdf)
- **Phase change makes the velocity field non-solenoidal at the interface.** The BubbleML continuity equation is ∇·u = −ṁ∇(1/ρ′)·n, with ṁ = St/(RePr)·(∇T_l·n − k′∇T_v·n). Surface tension enters as a sharp pressure jump via the ghost-fluid method — [BubbleML, arXiv:2307.14623](https://arxiv.org/abs/2307.14623)

### Inferences
**Implementation recipe (inference-time, CPU or GPU, no retraining).** Apply it after each 5-frame bundle, or only to the last frame of the bundle that is fed back.
1. Compute the vapor mask M = φ > 0 and label its connected components (`scipy.ndimage.label`). Keep components touching the heater rows.
2. For each wall component, compute the width profile w(y) as the count of vapor cells per row. For sub-cell accuracy, sum the interpolated zero-crossing distances instead.
3. Locate the neck as the minimum of w(y) between the wall and the component's widest row above it. Define the neck ratio r = w_neck / w_max(above).
4. **Neck trigger:** w_neck < h_c, with h_c ∈ {1, 1.5, 2} coarse cells (0.125–0.25 l_c), and an area gate A ≥ A_min. The gate prevents cutting fresh seeds, which in Flash-X start at radius 0.1 l_c.
5. **Size trigger (alternative):** the attached component's equivalent diameter D_eq = √(4A/π) exceeds the q-th percentile (e.g., 90th) of the departure-diameter distribution measured from the simulation's own departures (Q4). It then cuts at the neck. If no neck exists, it cuts one to two cells above the wall and leaves a small residual seed at the wall, as real departures do.
6. **Surgery:** set φ to −ε in the cut rows. Then rebuild the SDF as φ = d_out − d_in using `scipy.ndimage.distance_transform_edt` on the mask and its complement, scaled by dx. Alternatively, run a few iterations of a Sussman-type redistancing PDE. This also restores |∇φ| ≈ 1, which the Bubbleformer authors say is needed for stable rollouts (Eikonal < 0.1).
7. **Fields:**
   - Leave velocity unchanged. In the one-fluid formulation velocity is continuous across the interface apart from the evaporation jump. A plain divergence-free projection is wrong near a phase-change interface, because ∇·u ≠ 0 there.
   - Leave temperature unchanged too, or set the flipped neck cells to the local liquid value by nearest-neighbor fill. The flipped area is a few cells, so either choice is a small perturbation.
8. **Rate limiting** (from manifold death): allow at most one cut per bubble, and re-arm only after the component leaves the wall. This prevents chopping a bubble into fragments every step.

**Implementability.** Steps 1–6 are about 100–200 lines of NumPy/SciPy. The tunable parameters are h_c, A_min and the size-gate percentile. Mass change per cut is roughly w_neck × (a few rows) of cells, which is tiny relative to a bubble of about 15 coarse cells diameter.

**[ADD] A force-balance trigger is possible but not recommended first.** Klausner/Zeng needs contact diameter, contact angle (from ∇φ at the wall), Ṙ and R̈ from consecutive frames, and local liquid velocity. At 0.125 l_c resolution, contact angle and R̈ from a learned SDF will be noisy. The models are 3D and carry about 20–30% error even on their own data. A size gate calibrated on the simulation's own departures uses the same physics (buoyancy vs surface tension) with fewer error sources.

**[ADD] The main scientific risk is not the cut but what happens next.** The emulator conditions on 5 past frames, 4 of which still show the bubble attached. It may re-merge the bubble with the wall, or let the detached bubble stall or fall. This is the project's observed "short lift-off that falls back" behavior. A neck rule therefore only works if the backbone already moves a detached bubble upward correctly. Test that first (Q4, test T-B).

### Gaps
- Flash-X's contact-angle values (static, advancing, receding) for BubbleML 2.0 subcooled FC-72 were not found. They should be in the Lab-Notebooks par files. They matter for any Fritz-style estimate.
- No paper was found that applies an explicit pinch-off or topology rule to a neural surrogate's level-set output. This includes boiling, droplets and sprays. The closest neural work (spray breakup surrogates, e.g. [arXiv:2606.16587](https://arxiv.org/abs/2606.16587), [arXiv:2608.17825](https://arxiv.org/abs/2608.17825)) was seen only as abstracts, and none reported such a rule.
- How BubbleML's 512→128 downsampling is done (subsampling vs averaging of φ) is unverified. It determines whether pinch-off events in the training data look like clean topology changes or smeared transitions at 128².

---

## Q2. Hybrid physics corrections: solver-in-the-loop, solver fallback, conservation/redistancing projections. Do they fix event dynamics or only stability?

### Takeaway
Evidence for hybrid corrections is strong for stability, error growth and drift. It is almost absent for discrete event occurrence such as departures:
- Conserved-quantity projections improve long-rollout error and correlation, but nothing is reported about events.
- Solver fallback gated by an error map halves residual error. The same paper shows surrogate error concentrates at "shocks, fronts, and contacts", which is direct support for the claim that event regions are where emulators fail. But it needs the reference solver at inference.
- Solver-in-the-loop needs a differentiable solver. Neither of the last two is feasible in a week for 2D Flash-X boiling.

The cheap, feasible pieces are SDF redistancing and an explicit topology rule. Of these, only the topology rule acts directly on departures.

### Cited Findings
- **Hybrid Neural World Models** (Lossfunk, 2026-05) — [arXiv:2605.28317](https://arxiv.org/abs/2605.28317):
  - "Neural surrogates ... fail silently at sharp dynamical events such as shocks, fronts, and contact."
  - A step-doubling error map ‖f(s,T) − f(f(s,T/2),T/2)‖ concentrates on those events, with per-trajectory AUROC 0.81–0.97 on Euler 2D.
  - Gating a reference-solver fallback on 25% of trajectories "roughly halv[es] the surrogate's residual error".
  - The trust signal fails (AUROC 0.44) when the event statistics shift far out of distribution (Ball 3D).
  - Their ablation: pure solver-in-the-loop (DAgger, λ=1) was "3−9× worse" than mostly-supervised training, drifting "off the manifold of physically reachable states".
- **Conserved quantity correction** (OSU, 2026-01) — [arXiv:2601.22541](https://arxiv.org/abs/2601.22541):
  - Rescales or shifts outputs so domain integrals of mass and momentum are conserved: H = G·‖u_t‖₁/‖G(u_t)‖₁, or an additive shift.
  - On PDEBench compressible NS at 128², it lowers long-rollout error and extends the time with correlation above 0.9 (DPOT_c 28 steps vs 25 for baseline).
  - Gains are small (relative L2 at T=10 of 0.078 vs 0.084 for DPOT) and not significant at Mach 1.0 for DPOT.
  - The authors say all architectures still "struggle to learn high-frequency data features". No event metrics are reported.
- **Solver-in-the-loop and differentiable hybrids** exist for single-phase turbulence and coastal flows:
  - Diff-NekRS (Argonne, 2026-09) — [arXiv:2609.23208](https://arxiv.org/abs/2609.23208)
  - Shell-model closure — [arXiv:2411.13194](https://arxiv.org/abs/2411.13194)
  - INC indirect neural corrector (TUM, 2025-11) — [arXiv:2511.12764](https://arxiv.org/abs/2511.12764)
  - XRePIT OpenFOAM hybrid — [arXiv:2510.21804](https://arxiv.org/abs/2510.21804)
  - Only abstracts or summaries were seen. None involve phase change or level-set topology.
- A data-free physics-informed neural operator for level-set advection exists (2026-09) — [arXiv:2609.38195](https://arxiv.org/abs/2609.38195). Only the abstract was seen. It addresses advection, not pinch-off.
- **The emulator does not see or predict pressure.** Bubbleformer predicts only φ, T and u. Flash-X needs pressure, ghost-fluid jump conditions, AMR blocks and the 512² grid — [Bubbleformer](https://arxiv.org/abs/2507.21244); [BubbleML](https://arxiv.org/abs/2307.14623)
- Bubbleformer states that "a valid signed distance field is essential to learn renucleation" and that Eikonal loss "below 0.1 ... [is] sufficient to ensure stable interface evolution". Reported Eikonal losses are 0.12–0.22 on subcooled FC-72 — [Bubbleformer §4, App. C, Table 8](https://arxiv.org/abs/2507.21244)

### Inferences
**Ranking of hybrid options for this project:**

| Option | Acts on departures? | Week-feasible? | Notes |
|---|---|---|---|
| Explicit neck/size topology rule + redistance (Q1) | Yes, directly | Yes (2–4 days) | Only option targeting the failure; no ML precedent |
| SDF redistancing every bundle (no topology rule) | Indirectly: may let the model "see" thin necks more cleanly | Yes (hours) | Good control arm. Eikonal 0.12–0.22 shows the model's SDF is already not quite an SDF |
| Vapor-volume / mass projection | No. Could suppress growth and so reduce departures | Yes | Subcooled vapor volume is not conserved (evaporation + condensation), so the target is unclear. Do not use as a fix |
| Divergence-free projection of u | No, and wrong near the interface (∇·u ≠ 0 with phase change) | Yes | Only valid away from the interface; low value |
| Few Flash-X steps / solver fallback | Possibly | No: needs pressure, 512² re-init, HPC setup | Mention as future work |
| Solver-in-the-loop training | Possibly | No: no differentiable two-phase solver | Future work |

**[ADD]** The Hybrid Neural World Models step-doubling map is a cheap diagnostic that fits Bubbleformer, which already predicts a 5-frame bundle:
- Compare frame t+4 predicted directly with frame t+4 predicted by feeding the bundle back, or compare overlapping bundles.
- If disagreement concentrates at bubble necks and contact lines just before simulated departures, that is independent evidence that pinch-off is where the emulator is unsure.
- Caveat: that paper trained explicitly multi-horizon and showed single-horizon training breaks the probe. Bubbleformer's bundle is only a partial analogue.

**[DISAGREE, partial] with prior report baseline 7 (nucleation-injection hybrid).** Flash-X re-seeds only when the four cells around a site are liquid (prior notes Q3). If the project's diagnosis is right (bubbles stay attached or never neck), the sites never clear, and seed injection has nothing to act on. Seed injection could even add vapor to bubbles that are still attached. Departure correction is logically upstream of re-seeding. Run injection only after the departure step is fixed, or only at sites that are actually liquid.

### Gaps
- No study was found that measures event frequency (breakup, detachment, nucleation) before and after a conservation or hybrid correction in any multiphase emulator.
- Whether the step-doubling probe works on Bubbleformer's bundled single-horizon training is untested.

---

## Q3. Physical diagnosis: why would a 128² learned emulator under-predict departures, and which field diagnostics separate the mechanisms?

### Takeaway
Six mechanisms are plausible. They make different predictions, so each can be tested from existing rollouts on CPU:
- (a) Topology/neck failure: bubbles grow past the simulation's departure size but stay attached, with the neck stalling at 1–2 cells.
- (b) Growth/thermal failure: bubbles never reach departure size, from a wrong superheat layer or evaporation rate.
- (c) Contact-line pinning: the footprint never recedes.
- (d) Rise/buoyancy failure: bubbles detach but stall or fall. The project's "short lift-offs that fall back" point here.
- (e) Condensation error in subcooled liquid: bubbles shrink before reaching 1 l_c.
- (f) Metric artifact: tall attached bubbles, or fragments, are counted wrongly.

Published Bubbleformer numbers give two clues. Bubbleformer-S has mean relative vapor-volume error of 2.3–2.7 on subcooled FC-72 97/107 °C. That is only possible with large *over*-prediction of vapor (if the reported value is an absolute relative error). This favors (a) or (e) over (b). Bubbleformer already fails to capture FC-72 single-bubble growth-time trends.

### Cited Findings
- Bubbleformer Table 8 (subcooled pool boiling) — [Bubbleformer](https://arxiv.org/abs/2507.21244):

  | Model | 97 °C RVV | 107 °C RVV | 97 °C KL | 107 °C KL | Eikonal (both) |
  |---|---|---|---|---|---|
  | Bubbleformer-S | 2.658 | 2.318 | 1.060 | 0.722 | 0.119 / 0.166 |
  | Bubbleformer-L | 0.376 | 0.123 | 1.407 | 0.124 | — |

  RVV is defined as the mean over the rollout of (V_ML − V_GT)/V_GT, written in the paper without an explicit absolute value.
- Single-bubble FC-72: "the decreasing trend of bubble growth time with increasing wall superheat is captured correctly for R515B, the model fails to do so for FC-72". Vapor volume "does not maintain a good correlation ... for the latter half of the rollout in FC-72" — [Bubbleformer App. C.3](https://arxiv.org/abs/2507.21244)
- Bubbleformer describes nucleation as governed by "microscale surface physics, contact angles, and thermal boundary layers" — [Bubbleformer §3.1](https://arxiv.org/abs/2507.21244)
- The native simulation cell is 1/32 l_c (a 0.5 × 0.5 block holds 16 × 16 cells, chosen by grid sensitivity on a single bubble) — [BubbleML App. A.3](https://arxiv.org/abs/2307.14623)
- Breakup in interface-capturing methods happens when the structure thins to about one grid cell — [Chirco et al.](https://arxiv.org/abs/2111.05668)
- Attached-bubble geometry before departure — [Cannon et al.](https://arxiv.org/abs/2609.24342):
  - The contact radius grows, peaks, then recedes before detachment.
  - The tallest attached spreading bubble is h = 2.213 λ (3D axisymmetric).
  - For 2D columnar pendant shapes the analytical height limit is 3.42 λ (Sumesh & Govindarajan, cited there).
  - So 2D and 3D detachment geometry differ.
- Pool-boiling force balance: departure needs buoyancy plus contact pressure to beat surface tension plus growth drag. Growth rate enters through the unsteady-drag term — [Colombo & Fairweather 2015](https://eprints.whiterose.ac.uk/id/eprint/83557/1/104%20Colombo%20Fairweather%20Int%20J%20Heat%20Mass%20Tran.pdf)

### Inferences
**Scale argument [ADD].**
- Taking ψ ≈ 90° as a placeholder, the simulation departure size is D_d ≈ 1.9 l_c ≈ 15 coarse cells at 128².
- The neck just before pinch-off in the native 512² simulation is about 1–3 fine cells, i.e. 0.25–0.75 coarse cells.
- So the last stage of necking is sub-cell at 128², and in training data pinch-off appears as a jump between frames 0.1 t_c (≈0.86 ms) apart.
- A model trained with relative-L2 regression, facing a bimodal outcome ("pinched" vs "not yet"), tends to predict an average. On an SDF that average sits near φ ≈ 0 in the neck, a thin, ambiguous bridge.
- This is a mechanism hypothesis, not a measured fact. Q4 test T-C checks it: necks stalling at about 1 cell.

**[ADD] Fritz is the wrong absolute yardstick here.** BubbleML pool-boiling runs are 2D planar: bubbles are cylinders per unit depth. Fritz, Han-Griffith, Klausner and Zeng are 3D axisymmetric. Bubbleformer still uses the 3D Han-Griffith form for its a priori wait-time estimate. Use the simulation's own departure-size distribution as the reference, and quote Fritz only as an order-of-magnitude check (≈1.9 l_c at 90°). **[DISAGREE, mild]** with prior notes' suggestion to compare departure sizes to f·D_d correlations directly: the f·D scalings are also 3D.

**Diagnostic matrix** (all computed from existing GT and emulator rollouts):

| Diagnostic | Definition on fields | (a) topology/neck | (b) growth/thermal | (c) pinning | (d) rise/buoyancy | (e) condensation | (f) metric artifact |
|---|---|---|---|---|---|---|---|
| Max attached size | max D_eq of wall-attached component per bubble life | ≫ GT departure size | < GT departure size | ≥ GT | ≈ GT | ≈ GT | ≈ GT |
| Departure size distribution | D_eq at last wall-contact frame | fewer, larger | smaller | larger | ≈ GT | ≈ GT | — |
| Neck-width trajectory w_neck(t) | min row-width between wall and bulge | stalls at 1–2 cells, no pinch | no neck forms (bubble too small) | — | GT-like pinch | GT-like | — |
| Footprint (contact width) trajectory | vapor width in heater row | — | — | never recedes | recedes | recedes | — |
| Growth curve D_eq(t) | per-bubble since nucleation | GT-like then over-grows | slower slope | GT-like | GT-like | GT-like | — |
| Superheat layer δ_T | height where T falls to T_sat over liquid-covered wall | ≈ GT | thinner/cooler | ≈ GT | ≈ GT | — | — |
| Post-detachment centroid velocity v_c(t) and Δy | track detached components | — | — | — | v_c too small / negative, fall-back | size decays fast | — |
| Detached size decay dA/dt | area loss of detached bubble in subcooled bulk | — | — | — | — | faster than GT | — |
| Evaporation budget residual | dV/dt − ∮ṁ ds using ṁ = St/(RePr)(∇T_l·n − k′∇T_v·n) | — | large residual | — | — | large residual | — |
| Buoyancy integral | ∫ vapor-region vertical velocity / area; compare to GT | — | — | — | low | — | — |
| Metric audit | fraction of counted "rises" whose component still touches wall; fragments < A_min | — | — | — | — | — | non-zero |

**Interpretation of the RVV clue.** If the student's own runs also show vapor over-prediction, the evidence favors (a): attached bubbles over-growing. It could also be (e): vapor not condensing. Then the rising-ratio deficit can come from bubbles that are too big and stuck, or that lift off and stall. Under-prediction would instead point to (b). The sign of the student's own RVV is the first number to check, along with whether they use the -S or -L checkpoint.

**Twall dependence.** Twall 97 is worse than 107 (0.3 vs 0.6). Lower superheat means slower growth and a smaller margin over the departure threshold. Both (a) and (b) predict a worse result at lower superheat, so the diagnostic matrix, not the Twall trend, has to separate them.

### Gaps
- No published measurement of departure-diameter distributions in BubbleML 2.0, or of neck-width dynamics in Flash-X boiling, was found. The diagnostics above must be computed by the project.
- I found no 2D-planar analogue of the Fritz or Cannon detachment volume (per-unit-depth bubble). The simulation-calibrated threshold avoids needing one.
- The exact definition of the RVV sign or absolute value in the code was not checked. The >1 inference holds only if it is an absolute relative error.

---

## Q4. Cheap physics-guided tests, a concrete first experiment, metrics and a kill criterion

### Takeaway
Before building any correction, run three oracle-style tests from simulation-initialized windows. Each is inference-only and takes GPU-hours:
- **T-A:** does the emulator complete a pinch-off that the simulation is about to make?
- **T-B:** does it carry an already-detached simulation bubble above 1 l_c?
- **T-C:** do its own attached bubbles over-grow with stalled necks?

T-B is the gate. If the emulator cannot lift a correctly detached bubble, no neck rule will fix rises, and the base-model conclusion is confirmed. If T-B passes and T-A/T-C fail, run the neck/size surgery as the first intervention.

### Cited Findings
- Prior report P0 requires validating the detector by eye on ≥20 departures, with a ≥2-frame detachment rule and minimum vapor size — [prior report](prior_research/bubble_departure_timing_methods.md)
- Manifold death guidance: rate-limit cuts (t_h, n_h), choose h_c independent of the grid, and expect small staircase volume loss (<1.3%) and short transients at each cut — [Chirco et al.](https://arxiv.org/abs/2111.05668)
- Flash-X re-seeds a site only when its four surrounding cells are liquid, after t_wait = 0.4 t_c for FC-72 — [Bubbleformer App. B](https://arxiv.org/abs/2507.21244)

### Inferences
**Step 0: calibration from simulation only (CPU, half a day).**
- From the simulation trajectories at Twall 97 and 107, extract every departure: D_eq at last contact, neck-width trajectory over the 10 frames before pinch-off, footprint trajectory, and post-departure rise velocity and time to reach 1 l_c.
- Also check whether any counted "rise" occurs while the component still touches the wall. Tall attached bubbles could have a centroid near 1 l_c; see Cannon's 2.2–3.4 λ heights.
- This gives the reference distributions, A_min and the size gate.

**Step 1: oracle tests (GPU-hours, existing checkpoint).**
- **T-A, pinch completion.** Start emulator rollouts from simulation windows ending 1–5 frames before each simulated pinch-off. Metric: P(emulator pinches within 10 frames). A low value means mechanism (a).
- **T-B, rise given detachment.** Start from simulation windows ending 1–3 frames after a simulated pinch-off. Metric: P(that bubble's centroid reaches 1 l_c), compared with the simulation's value, which is ≈1 by construction. Also record rise-velocity ratio and fall-back rate. A low value means mechanism (d) or (e), and surgery is futile.
- **T-C, over-growth.** On free rollouts, measure the fraction of attached bubbles whose D_eq exceeds the simulation's 95th-percentile departure size, and their neck-width minima. A high fraction with necks of 1–2 cells means (a).

**Step 2 (only if T-B passes and T-A or T-C fails): inference-time neck/size surgery.**
- Arms:
  1. Baseline.
  2. Redistance-only control.
  3. Neck rule with h_c ∈ {1, 1.5, 2} cells.
  4. Size gate at the simulation's 75th, 90th and 95th percentile D_eq.
- At least 3 seeds × ≥10 rollouts per Twall. Same rollout length as the project's existing evaluations.
- Compute is inference only, roughly the same GPU time as the baseline rollouts, plus CPU post-processing.

**Metrics:**
- Primary: rising-bubble ratio (emulator rises / simulation rises), mean ± bootstrap CI over rollouts and seeds.
- Departure-size distribution: KS distance or Wasserstein distance to the simulation.
- Detachment validity:
  - Re-attachment rate, i.e. a cut component touching the wall again within 10 frames.
  - Fall-back rate.
  - Fraction of rises coming from surgically cut bubbles vs natural ones.
- Do-no-harm:
  - Heat-flux KL vs baseline.
  - Mean vapor volume and RVV.
  - Eikonal residual.
  - Volume removed by surgery (Σ over cuts / total vapor).
  - Inter-departure CV (prior report's metric).

**Kill criteria (pre-register):**
- **Kill surgery before building it** if T-B shows that the emulator carries less than ~70% of correctly detached simulation bubbles to 1 l_c. Then the deficit is downstream of detachment, and the conclusion is "base-model dynamics".
- **Kill after Step 2** if any of these holds:
  - The best arm raises the rising ratio by less than 0.1 absolute at both Twall, with CI overlapping the baseline.
  - Over 50% of cut bubbles re-attach or fall back within 10 frames.
  - Heat-flux KL worsens by more than 25% relative.
  - Surgery removes more than 2% of the vapor volume.
- **Report as "physics closure works"** only if three things hold: the rising ratio improves; the departure-size distribution moves toward the simulation's, not just the count; and rises come with rise velocities within about 30% of the simulation's. Otherwise it is a faked departure.

**Main risks:**
- (i) Faked departures: the count goes up but the cut bubbles do not rise, or rise at the wrong speed. Guarded by the post-cut rise-velocity and fall-back metrics.
- (ii) Metric gaming: the cut threshold is tuned on the evaluation trajectories. Calibrate the size gate and h_c on training-split simulation trajectories only.
- (iii) Mass loss and re-seeding interplay: cutting leaves liquid at the site, which in Flash-X logic would trigger re-nucleation. The emulator may or may not re-seed, which is a second-order effect on rates.
- (iv) A grid-dependent answer: h_c in coarse cells encodes the 128² resolution. Report the sensitivity across h_c, as manifold death does.

### Gaps
- No precedent sets expected effect sizes. All thresholds above (70%, 0.1, 25%, 2%, 30%) are proposed judgment calls, not literature values.

---

## Q5. What one student can implement in about a week, and with what evidence

### Takeaway
Feasible in a week:
- Step 0 calibration plus diagnostics, 1–2 days.
- Oracle tests T-A, T-B and T-C, 1 day.
- Neck/size surgery with redistancing and a sweep, 2–3 days.

Not feasible: Flash-X-in-the-loop or solver-in-the-loop. Direct evidence that topology rules work exists only inside CFD solvers (manifold death: controlled, grid-independent breakup with <1.3% mass loss). No ML-emulator precedent was found. Even a negative result is publishable as a sharper diagnosis: "the backbone fails at detachment" vs "fails at rise after detachment".

### Cited Findings
- Manifold-death style controlled topology change works inside a solver, with low overhead (1.9–7.2%) and small mass loss — [Chirco et al.](https://arxiv.org/abs/2111.05668)
- Hybrid solver fallback halves error but needs the reference solver at inference — [arXiv:2605.28317](https://arxiv.org/abs/2605.28317)
- Conservation projections give modest stability gains with no event evidence — [arXiv:2601.22541](https://arxiv.org/abs/2601.22541)
- Bubbleformer-S training took about 48 h on 4 A30 GPUs. Retraining the backbone is outside a one-week budget if repeated — [Bubbleformer App. C.1](https://arxiv.org/abs/2507.21244)

### Inferences
**Suggested order:**
1. Day 1: Step 0 calibration and the RVV sign check.
2. Day 2: T-B, then T-A and T-C.
3. Days 3–5: surgery sweep, only if gated in.
4. Days 6–7: write-up with the diagnostic matrix.

Even if surgery is killed, the diagnostic matrix tells the paper which physical step the backbone misses. That supports the project's existing claim ("the base model is the likely cause") with mechanism-level evidence rather than the failure of add-ons alone.

### Gaps
- Not known whether the project's pipeline can start rollouts from arbitrary simulation windows, which T-A and T-B need. It should be possible, since Bubbleformer conditions on 5 simulation frames, but this was not checked against the project code.
