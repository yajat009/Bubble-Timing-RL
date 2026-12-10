# Diagnose the departure, then retrain the backbone

**Bottom line.** Every method tried so far has left Bubbleformer-S frozen, and the locked Fork RL test now confirms what Exp 5–7 suggested: no change to the noise near the wall makes wall bubbles rise sooner. Noise can only lower the rise rate, and RL finished 0.0052 worse than the one-decision arm on the locked metric ([Fork RL locked results](../results/fork_rl/Fork%20RL%20-%20full%20results%20of%20the%20locked%20test.pdf)). The next step is therefore not another add-on. It is a short set of diagnostics costing about $10–15, which decide where the missing rises are lost, followed by the cheapest fix that targets that place. The best-supported options are an inference-time neck/size "surgery" rule (if bubbles fail to pinch off) and a short fine-tune of the S weights with departure-window oversampling and a near-wall interface loss (if the one-step map itself is biased). A CRPS "probabilistic retrofit" that unfreezes the backbone is the generative option with the best cost profile. Diffusion from scratch, PDE foundation models, solver-in-the-loop hybrids and simply switching to the L model rank last. One new reading of the project's own data shifts the priorities. The locked test started from true simulation windows and scored only 30 frames ahead, yet small and medium wall bubbles still rose at only a quarter to a half of the simulation's rate. So most of the deficit appears within six bundles of a correct state. Long-rollout drift, the target of pushforward/unrolled training, is probably not the main cause. All thresholds below are proposals. Almost all of the 2026 literature is preprints, several read only as abstracts, and no published work measures bubble departures or event rates after any of these fixes. The budget is now under $100 (revised Dec 9). The split is about $15 on diagnostics, $10 on surgery, $25–40 on a three-arm fine-tune pilot and $25–30 on confirmation seeds, about $65–95 in all. There is no separate reserve: the CRPS retrofit replaces the fine-tune pilot only if the diagnostics point to under-dispersion.

Statement tags: **[Measured]** = a number from the project's own files; **[Literature]** = a cited paper (2026 items are mostly arXiv preprints read via alphaXiv summaries or abstracts); **[Inference]** = this report's reasoning or arithmetic.

## The locked test shows the rise deficit appears within 30 frames of a true state

The Fork RL test started each target wall bubble from a real simulation window and tracked it for 30 frames. A "rise" was scored when the bubble's center sat at or above 1 length unit with the bubble still off the wall 3 frames later. Even the static arm (frozen S, frozen head, tuned noise) under-produced rises in every stratum **[Measured]** ([Fork RL locked results](../results/fork_rl/Fork%20RL%20-%20full%20results%20of%20the%20locked%20test.pdf)):

| Twall, bubble size | Simulation F(30) | Static arm F(30) | Static / simulation |
|---|---|---|---|
| 97, small | 0.118 | 0.031 | 0.26 |
| 97, medium | 0.211 | 0.075 | 0.36 |
| 97, large | 0.446 | 0.339 | 0.76 |
| 107, small | 0.155 | 0.041 | 0.26 |
| 107, medium | 0.219 | 0.103 | 0.47 |
| 107, large | 0.629 | 0.466 | 0.74 |

In the static arm, 47% of target bubbles were still on the wall after 30 frames and 25% were absorbed into another blob **[Measured]**. Over the full rollouts, the earlier audit found the same picture from a different angle. The simulation's median bubble area is 44 coarse cells, against 85 for S and 63 for tuned noise. Its rising wait is 15 frames, against 55 for S and 28 for tuned noise **[Measured]** ([RL audit](prior_research/rl_audit_for_bubble_timing.md)). Whole-field rising ratios are 0.29–0.30 at Twall 97 and 0.54–0.63 at 107 for S alone. The best add-on, tuned noise plus R3d, reaches only 0.62 and 0.79 **[Measured]** ([Exp 5/6 results](../results/posttrain/RESULTS_EXP5_EXP6.md)).

Three inferences follow, and they reorder the literature's menu **[Inference]**. First, because the deficit appears 1–6 bundles after a correct start, pure exposure bias (error building up over long autoregressive rollouts) cannot be the main cause. That lowers the expected payoff of pushforward or unrolled training, the one method with measured event-count gains elsewhere. Second, the deficit is size-graded: large bubbles rise at about three quarters of the simulation rate, small ones at about a quarter. That pattern fits a model that cannot complete pinch-off for small attached bubbles, which then merge, more than a model that moves detached bubbles too slowly. Third, capacity does not fix it. Bubbleformer-L cuts relative vapor-volume error by about 7–19× over S on these Twall values ([Bubbleformer, Table 8](https://arxiv.org/abs/2507.21244)), yet its rising ratio is 0.25 against S's 0.29 **[Measured]**. "Use the bigger model" can be killed now.

The training recipe explains why the base model behaves this way. Bubbleformer is trained only with teacher forcing ("the model inputs are always the simulation ground truths"), on a one-step, five-frame-bundled loss: the sum of per-field relative L2 norms, with no noise, no unrolling and no data augmentation ([Bubbleformer App. C](https://arxiv.org/abs/2507.21244)). The released code computes one forward pass and one `LpLoss` per batch. An `eikonal_loss` function exists but is unused ([HPCForge/bubbleformer](https://github.com/HPCForge/bubbleformer)). Because each field is normalized by its whole-field norm, a neck a few cells wide barely moves the loss **[Inference]**. The data also make the last stage of necking hard to learn. At the project's 128×128 tracking grid one cell is 0.125 l_c. A departing bubble is about 15 coarse cells across, while the final neck in the 512² simulation is only 1–3 fine cells, so pinch-off shows up as a jump between frames 0.1 t_c apart ([BubbleML App. A.3](https://arxiv.org/abs/2307.14623); [Bubbleformer Table 1](https://arxiv.org/abs/2507.21244)) **[Inference]**. A regression model facing a "pinched or not yet" fork tends to predict the average, a thin ambiguous bridge, which is consistent with "fewer, larger, merged". Bubbleformer's authors list nucleation discontinuities and FC-72 growth-time trends as known weaknesses ([Bubbleformer §7, App. C.3](https://arxiv.org/abs/2507.21244)). Direct boiling evidence that pointwise losses reward quiet rollouts comes from Walrus: on BubbleML 2.0, an MPP model "appears to learn to stop predicting bubbles to minimize loss" ([Walrus, arXiv 2511.15684](https://www.alphaxiv.org/abs/2511.15684)) **[Literature]**.

One correction to the notes: they assumed the backbone runs on a 128×128 grid. The Lambda pipeline instead loads `Twall_*_fields512.npy` and builds the 128×128 vapor mask by a 4×4 majority vote for tracking only (Lambda compute files (Lambda compute notes, project files; not in this repo)) **[Measured]**. Treat S as running at native 512×512. Two consequences follow. Fresh seeds (radius 0.1 l_c ≈ 3 fine cells) are visible to the model, so the "seed falls below one cell" artifact in the notes is unlikely for the model itself, though it applies to the tracker. And fine-tuning costs should be estimated at 512², not 128² **[Inference]**.

## Three cheap oracle tests decide between surgery, fine-tuning and generative fixes

Run these first. Each needs only existing checkpoints, and the fork code already launches S from arbitrary simulation windows and tracks bubble fates (`scripts/lifecycle.py`, `fork_*` scripts). The Lambda preflight measured about 61 frames/s for one fork pair on an A100 40 GB **[Measured]**, so even several hundred short starts cost GPU-minutes. Most of the cost is CPU post-processing.

**Step 0 (CPU, $0, half a day).** Extract every simulation departure at the training and test Twall. Record:
- equivalent diameter at last wall contact,
- neck-width trajectory over the 10 frames before pinch-off,
- contact-width (footprint) trajectory,
- post-departure rise velocity and time to reach 1 l_c.

These give reference distributions for the size gate and the neck threshold. Calibrate them on training-Twall simulations only, never on 97 or 107. In the same pass:
- Check the sign of S's vapor-volume error on the project's rollouts. The paper's RVV of 2.3–2.7 for S suggests over-prediction ([Bubbleformer Table 8](https://arxiv.org/abs/2507.21244)), which would favor over-grown attached bubbles over too-slow growth.
- Count rising events in the simulation at 512 and after the 4×4 majority downsample. This establishes the achievable ceiling at 128, and whether some "missing" rises are lost by the mask itself.
- Count departure-containing windows per training file. The gray-swan result says emulators do not produce events their data under-represent ([arXiv 2612.09432](https://arxiv.org/abs/2612.09432), abstract-level) **[Literature]**.
- Read the per-heater site lists (`nuc_sites_x_k`, `nucWaitTime`) from the BubbleML 2.0 JSON ([bubbleml2_croissant.json](https://github.com/HPCForge/bubbleformer)).

**Step 1 (about 3–5 A100-h, $6–10).** Run three oracle tests and one bias check:
- **T-B (rise given detachment).** Start S from windows ending 1–3 frames after a simulated pinch-off, and score whether that bubble reaches 1 l_c, its rise velocity, and its fall-back rate. This test is the gate. If the model cannot lift a correctly detached bubble, no topology rule or seeder can help.
- **T-A (pinch completion).** Start from windows ending 1–5 frames before a simulated pinch-off, and score the probability that the model pinches within 10 frames.
- **T-C (over-growth).** On free rollouts, measure the fraction of attached bubbles larger than the simulation's 95th-percentile departure size, and their minimum neck widths.
- **D2 (per-phase one-step bias).** On true windows, compare one-step predictions with the truth in each phase (growth, necking, lift-off, rising). Measure the signed SDF error in an interface band, the neck width, the centroid vertical velocity and the area per bubble.

T-A, T-B and T-C come from the physics notes. D2 is adapted from the local-versus-propagated error split of "Do Neural PDE Solvers Learn the Right Dynamics?" ([Li et al., arXiv 2610.06952](https://arxiv.org/abs/2610.06952)). That paper also warns that aggregate event rates can hide conditional failures: in one branch case, 10 of 11 solver configurations predicted 0% events where DNS gave 100% **[Literature]**. The thresholds below are proposed judgment calls, not literature values **[Inference]**.

| Result | Reading | Next branch |
|---|---|---|
| T-B < 70% of simulation, or rise velocity < 0.7× | Post-detachment dynamics wrong (buoyancy or subcooled condensation) | Skip surgery and seeding; fine-tune with rise-window oversampling and a velocity-weighted loss (Branch B) |
| T-B passes; T-A low; T-C high with necks stalled at 1–2 cells; D2 shows thick necks | Pinch-off failure in the one-step map | Surgery (Branch A) now; learned version via near-wall interface loss (Branch B, arm A3) |
| T-A and T-B pass, D2 unbiased, but free rollouts fail | Drift after many steps | Pushforward fine-tune (Branch B, arm A1) |
| D2 unbiased with large spread; the true event appears in a noisy ensemble at a low rate | Under-dispersion | CRPS retrofit (Branch C) |

The size-graded F(30) table already leans toward the second row. Step 1 is still worth its $10, because it separates "cannot pinch" from "pinches but cannot lift", and those lead to different fixes **[Inference]**.

## Ten methods ranked by expected payoff per dollar

Prices are Lambda on-demand: A100 40 GB at $1.99/h, A100 80 GB at $3.19/h, H100 at $4.59/h, B200 at $7.69/h ([Lambda pricing](https://lambda.com/pricing)). The A100 40 GB is the right card: a 29.5M-parameter model gains little per dollar from an H100 **[Inference]**.

The cost anchor is the original S training: 250 epochs × 1,000 iterations, batch 4 per GPU on 4 A30s, about 48 h, i.e. about 192 A30-GPU-h ([Bubbleformer App. C](https://arxiv.org/abs/2507.21244)). Assuming an A30 delivers 0.5–0.65 of an A100's throughput (unverified), that is about 100–130 A100-h, or $200–260 for a full retrain. A full retrain does not fit **[Inference]**. Per 1,000 iterations at the paper's batch of 16, the same arithmetic gives roughly 0.4 A100-h. A 10k-step one-step fine-tune is then about 4 A100-h ($8), and short pushforward roughly doubles that. Time 200 steps on the instance before committing; this is the largest uncertainty in the budget **[Inference]**.

| Rank | Method | Cost on Lambda | Evidence for events | Expected payoff | Gate |
|---|---|---|---|---|---|
| 1 | Diagnostics (Step 0–1) | $6–15 | n/a | Decides branch; publishable mechanism even if all fixes fail | none |
| 2 | Inference-time neck/size surgery + SDF redistancing (Branch A) | $5–10, no training | Solver-side only (manifold death); no ML precedent | High if T-A fails and T-B passes; zero otherwise | T-B pass |
| 3 | Fine-tune S: oversampling of departure windows + near-wall interface loss, ± short pushforward (Branch B) | $25–40 pilot (3 arms), $25–30 confirm | Partial, indirect (pushforward −60%→−44% on Kolmogorov; importance sampling shifts rain frequency only partly) | Medium–high: the only option that changes the map where the deficit sits | Step 1 shows map bias |
| 4 | CRPS probabilistic retrofit, backbone unfrozen (Branch C) | $30–80 | Field CRPS 20–54% better; no event metrics | Medium; untested on events | D2 unbiased/under-dispersed, or B fails |
| 5 | Sussman reinitialization alone | $2–5 | Max-error gains in NUCLEUS-MoE; no event metrics | Low–medium; good control arm for surgery | none |
| 6 | Hybrid nucleation seeder (Flash-X rule) | $2–5, no training | None for ML | Low now: sites re-seed only once liquid, and 47% of bubbles stay on the wall | site audit shows seed deficit |
| 7 | Temporal coarsening / multi-stride head | $20–50 | Turbulence statistics (>98% error cut), not events; NUCLEUS-MoE argues the opposite for nucleation | Low–medium, conflicting evidence | after B |
| 8 | Adversarial OT / statistics-matching loss | $30–80 | Histograms and Lyapunov exponents; DySLIM overshoots events +17% | Low–medium, high tuning risk | after B |
| 9 | Diffusion or flow-matching emulator from scratch | $80–140 training, ~20× inference | ACDM keeps vortex shedding alive; bubbly-flow FM beats regression on shape statistics | Low per dollar | none under this cap |
| 10 | PDE foundation-model fine-tune; solver-in-the-loop or solver fallback; switching to L | Exceeds cap, or infeasible, or measured null | None for boiling | Very low | drop |

### Surgery targets the failure directly but has no ML precedent

Interface-capturing CFD already uses "detect thin structure, then force topology change" rules. Chirco et al.'s manifold death makes breakup time nearly grid-independent: 108.5 on all three grids, against 115–119 uncontrolled. Volume loss stays below 1.3%, and overhead is 1.9–7.2% ([Chirco et al., arXiv 2111.05668](https://arxiv.org/abs/2111.05668)) **[Literature]**. On Bubbleformer's SDF the analogue takes about 150 lines of SciPy:
1. Label the wall-attached vapor components.
2. Find each component's minimum-width row between the wall and its bulge.
3. Cut when the neck is narrower than h_c ∈ {1, 1.5, 2} coarse cells, or when the attached bubble's equivalent diameter passes a percentile of the simulation's departure sizes.
4. Rebuild the SDF with a distance transform.
5. Rate-limit to one cut per bubble.

Leave velocity alone. With phase change, ∇·u ≠ 0 at the interface ([BubbleML](https://arxiv.org/abs/2307.14623)), so a divergence-free projection would be wrong **[Inference]**. Calibrate the gate from the simulation's own departures, not from Fritz or Han–Griffith. BubbleML is 2D planar, and those correlations are 3D. Cannon et al. give 2.2 λ as the tallest attached 3D bubble against 3.42 λ for 2D columnar shapes ([arXiv 2609.24342](https://arxiv.org/abs/2609.24342)) **[Literature]**. The main risk is what happens after the cut. Four of the five history frames still show the bubble attached, so the model may re-merge it with the wall. T-B and a re-attachment metric guard against this.

**First experiment (Branch A).** Arms:
- baseline,
- redistance-only control,
- neck rule at three h_c values,
- size gate at the 75th, 90th and 95th percentile.

Run 3 seeds × at least 16 rollouts per Twall at 97 and 107, plus 85 and one training Twall. The primary metrics are the locked F(t) error (static 0.0605, δ = 0.0119) and the whole-field rising ratio. Secondary metrics:
- departure-size Wasserstein distance,
- re-attachment and fall-back within 10 frames,
- share of rises that come from cut bubbles,
- median area (target 44),
- rising wait (target 15).

**Pass** requires all of: F(t) error at most 0.0605 − 2δ ≈ 0.036 with the paired interval excluding 0; rising ratio at least 0.6 at Twall 97; rise velocity of cut bubbles within 30% of the simulation's; heat-flux W1 within the locked margin; frozen ratio in 0.8–1.25. **Kill** on any of: a rising-ratio gain below 0.1 at both Twall; more than 50% of cut bubbles re-attaching or falling back; Twall 85 overshoot above 1.5; surgery removing more than 2% of vapor volume. Cost: inference plus CPU, about $5–10 **[Inference]**.

### Fine-tuning the weights is the only fix that changes the map

No paper fine-tunes Bubbleformer or any BubbleML emulator for event rates **[Literature]**. That gap is both the risk and the contribution. The evidence for each ingredient is partial and comes from other systems:

- **Pushforward.** In a controlled Kolmogorov study, an 8-step pushforward fine-tune from a one-step U-Net checkpoint moved the event-frequency bias from −60% to −44%. Direct 4-step bundling overshot to +61%, and DySLIM overshot to +17% ([arXiv 2610.06952](https://arxiv.org/abs/2610.06952)). PDE-Refiner found pushforward gave no gain on Kuramoto–Sivashinsky ([arXiv 2308.05732](https://www.alphaxiv.org/abs/2308.05732)). GraphCast found that longer MSE unrolls blur ([arXiv 2212.12794](https://www.alphaxiv.org/abs/2212.12794)).
- **Event oversampling.** Wet-biased training of a diffusion nowcaster raised the 38 dBZ frequency bias only from 0.606 to 0.687, and it amplified light-rain over-prediction ([Metzl et al., arXiv 2610.26486](https://www.alphaxiv.org/abs/2610.26486)).
- **Interface losses.** These are fragile. In NUCLEUS-MoE, an Eikonal weight of 0.1 worked, weights of 1 or more were catastrophic, and test-time reinitialization beat every weight on maximum error ([arXiv 2605.27722](https://www.alphaxiv.org/abs/2605.27722)).

All of these are **[Literature]**. Expect a partial gain. Because the locked test places the deficit within 30 frames, oversampling and the near-wall loss should matter more than unroll length **[Inference]**.

**First experiment (Branch B).** Four compute-matched arms from the public checkpoint. Each runs 5–10k Lion steps at learning rate 1e-5 to 5e-5 with a cosine schedule, keeps a one-step anchor term, and uses FC-72 training Twall only:
- **A0:** plain continued one-step training. This controls for "more training".
- **A1:** short pushforward, 1–3 no-grad bundles back, with the probability ramped from 0 to 0.5.
- **A2:** A1 plus ×4 sampling of windows whose target bundle contains a ground-truth rise or wall-contact break. Take the labels from the simulation SDF, never from the failed detector. Log acceptance probabilities so the result can be inverse-weighted.
- **A3:** A2 plus an extra relative-L2 term on φ in the near-wall band and the |φ| < few-cell interface band. If T-B failed, also add a vapor-region vertical-velocity term.

Score each arm with 32 rollouts per Twall at 97, 107, 85 and two training Twall, using paired starts and perturbation seeds. Do not reuse the existing head and tuned noise: evaluate the fine-tuned backbone bare and with tuned noise, so the comparison with S stays clean.

**Pass to confirmation** requires all of: at both 97 and 107, a rising ratio at least 0.15 above A0 (the RL audit's paired MDE for 6 seeds is about 0.2, so confirmation needs 3 training seeds); F(t) error below 0.036; training-Twall rising ratio in 0.8–1.25; median area moving at least 20% of the way from 85 toward 44; heat-flux W1 at most 1.5× S. **Kill** on any of:
- no arm beats A0 by 0.10,
- gains come only with Twall 85 overshoot above 1.5 or median area below 30 cells (spurious blobs),
- A0 alone closes the gap. That would mean S was under-trained, which is itself a finding.

Training seeds matter. In the project's own Kolmogorov audit, an FNO's burst rate ranged from 0.70 to 1.55 of the simulation depending only on the training seed (Kolmogorov audit summary (Kolmogorov audit summary, project files; not in this repo)) **[Measured]**. Never report a single training seed. With all four arms the pilot would cost about 4 × 4–8 A100-h ≈ $35–65; under the $100 cap, run three (A0, A2, A3) for about $25–40, plus evaluation minutes. Data staging is billed too: 512² four-field frames are about 4 MB each in float32, so pre-select frames and store float16 **[Inference]**.

### A CRPS retrofit is the generative option worth paying for

The generative evidence is mixed. On the positive side:
- **ACDM benchmark.** The diffusion model reproduced the vortex-shedding frequency where deterministic baselines settled into a mean flow ([Kohl et al., arXiv 2309.01745](https://arxiv.org/abs/2309.01745)).
- **Bubbly flow.** In the closest multiphase case, flow matching roughly halved the kinematic and morphology distribution errors of a regression ablation (W_IQR 0.311 to 0.164 and 0.495 to 0.229), though only over 30-frame windows ([arXiv 2610.16327](https://www.alphaxiv.org/abs/2610.16327)).

Against them:
- **Event frequencies.** Flow matching can get state frequencies wrong ([arXiv 2610.16780](https://www.alphaxiv.org/abs/2610.16780)).
- **Out-of-support events.** Diffusion emulators cannot sample events outside their training support ([arXiv 2612.09432](https://arxiv.org/abs/2612.09432)).
- **The project's own head.** It was a 3.9M flow-matching residual on frozen features, and it moved rising only from 0.29 to 0.36 at Twall 97 **[Measured]**.

The method that changes backbone weights cheaply is probabilistic retrofitting ([Diaconu et al., arXiv 2603.01949](https://www.alphaxiv.org/abs/2603.01949)) **[Literature]**:
- It feeds a low-dimensional noise vector into AdaLN modulation in the transformer blocks and unfreezes the backbone at a low learning rate.
- It trains with fair CRPS on 3–4 members for about 50 epochs.
- It cut rollout CRPS by 20–54% across Walrus, Lola and Poseidon.
- Diffusion retrofits "struggled to leverage" the pretrained weights.
- It reports no event metrics.

Bubbleformer already has FiLM, so the noise embedding slots in **[Inference]**. At 512², 50 epochs is 20% of the original schedule, about 20–26 A100-h before the 2–4× ensemble overhead, which exceeds the cap. Cap the pilot at 10–15 epochs (about $30–50) with a 5-epoch check: stop if the rising ratio has moved less than 0.1. Kill if the ratio at Twall 97 stays below 0.5, or if the frozen ratio or the Twall 85 overshoot leaves its band. Also report spread-skill and per-site waiting-time CV as collapse checks **[Inference]**. Run this only if D2 points to under-dispersion, or if Branch B fails and money remains.

### Why the other methods rank low

- **Nucleation seeding.** BubbleML 2.0 metadata makes a Flash-X-style seeder easy to build. The BubbleML repo already ships `nucleation.py`, which inserts seeds when the four cells around a site are liquid ([HPCForge/BubbleML](https://github.com/HPCForge/BubbleML)). But a seed is inserted only once the site is liquid. With 47% of target bubbles still on the wall after 30 frames, departure sits upstream of re-seeding, so a seeder would mostly add vapor to bubbles that are still attached **[Inference]**. Run it only if the Step 0 site audit shows a seed deficit at sites that are already clear.
- **Temporal coarsening.** Stride-conditioned predictors cut long-time turbulence-statistics errors by more than 98% ([arXiv 2604.12794](https://arxiv.org/abs/2604.12794)). Against that, NUCLEUS-MoE reports that small Δt was what made nucleation learnable ([arXiv 2605.27722](https://www.alphaxiv.org/abs/2605.27722)) **[Literature]**. With conflicting evidence and no event result, it is a later experiment.
- **Foundation models.** Fine-tuned PDE foundation models beat scratch baselines at short horizons. But full-horizon error exceeded short-horizon error in 140 of 144 configurations, and none has been tested on boiling ([arXiv 2610.31935](https://arxiv.org/abs/2610.31935)). Walrus at 1.3B parameters does not fit the cap.
- **Hybrid solver methods.** Solver fallback halves residual error but needs Flash-X at inference, with pressure and AMR ([arXiv 2605.28317](https://arxiv.org/abs/2605.28317)). Solver-in-the-loop needs a differentiable two-phase solver that does not exist.
- **Evaluation-only tools.** Ensemble conditioning, test-time adaptation, Onsager–Machlup steering and rare-event splitting estimate or steer toward events. None fixes an emulator's own rate.

## The recommended order spends $15 before choosing a branch and stays under $100

| Step | What | Compute | Cost | Decision |
|---|---|---|---|---|
| 0 | Re-mine existing outputs: simulation departure statistics, RVV sign, 512-vs-128 rise ceiling, departure windows per training file, site lists; confirm whether the Sussman pilot from the RL audit ever ran | CPU | $0 | Sets gates and the achievable ceiling |
| 1 | T-B, T-A, T-C, D2, plus a 200-step training-speed timing at 512² | 3–6 A100-h | $6–12 | Chooses Branch A, B or C |
| 2 | Branch A surgery sweep (if T-B passes, T-A fails) with redistance-only and Sussman controls | 2–5 A100-h | $5–10 | Pass/kill as above |
| 3 | Branch B 3-arm fine-tune pilot (A0 control, A2 oversampling, A3 oversampling + near-wall loss), 1 training seed; or the CRPS retrofit pilot (10 epochs) instead, if D2 says under-dispersed | 12–20 A100-h | $25–40 | Advance at most one arm |
| 4 | Confirmation: 3 training seeds of the winner (or of surgery + best fine-tune), paired against S and tuned noise at 97, 107, 85, 117 | 12–15 A100-h | $25–30 | Final claim |

Under the $100 cap the total is roughly $60–95 **[Inference]**. The pushforward arm (A1) is dropped first, because the locked test shows the deficit appearing within 30 frames of a true state, which is not the drift that pushforward targets. Set a hard stop: if step 1's 200-step timing shows fine-tuning at 512² costs more than about 0.6 A100-h per 1,000 iterations, cut step 3 to two arms (A0 and A3). If Branch A passes and Branch B is not needed, the whole plan costs about $25–50. Stop the instance between jobs: billing is per minute, and the Fork RL run idled for about 4.5 of its 19.5 hours ([Fork RL locked results](../results/fork_rl/Fork%20RL%20-%20full%20results%20of%20the%20locked%20test.pdf)) **[Measured]**. With the paper due Dec 11, only steps 0–2 fit before submission. Steps 3–5 are the paper's "next steps" and the work that would follow it.

Two caveats limit every number in this plan. The departure detector never passed its labeling gate (best second-set precision 0.70 on rollouts), so the plan uses only the detector-free rising count and the locked lifecycle tracker. Even that tracker is unsure of the identity of 28–52% of target bubbles, depending on the arm **[Measured]** ([Exp 5/6 results](../results/posttrain/RESULTS_EXP5_EXP6.md); [Fork RL locked results](../results/fork_rl/Fork%20RL%20-%20full%20results%20of%20the%20locked%20test.pdf)). And all results come from one backbone (S) and one fluid (FC-72).

## Conclusion

The project's failures now form a usable map rather than a dead end. Seven experiments that left the weights frozen showed that the missing rises are not reachable by sampling, selection or rewards. The locked test adds the sharper fact that the loss appears within six bundles of a correct state, and that it is worst for small bubbles. That moves the problem from "the emulator drifts into a quiet regime" to "the one-step map does not complete departure". It is a narrower and more testable claim, and it explains why the literature's favorite fix (unrolled training) is likely to underdeliver here. Either way, the oracle tests are worth more to the paper than any single fix. A result such as "S lifts 90% of correctly detached bubbles but completes only 30% of imminent pinch-offs" would be the first mechanism-level account of an event-rate failure in a learned boiling emulator.

The most plausible success is a combination: a physics topology rule that proves departure is the bottleneck, then a short fine-tune with departure-window oversampling and an interface loss that learns what the rule imposes. The rule is cheap and interpretable but hand-tuned. The fine-tune is general but its gain is likely partial. Reporting both against the same locked metric, with three training seeds and the Twall 85 overshoot guard, would be a defensible contribution even if neither reaches a rising ratio of 1.0.
