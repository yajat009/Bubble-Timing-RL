# Check the tracker, then test a fixed neck-wall correction

> **Revision, Dec 10, 2026.** This revision changes two things. Where the text below disagrees with this box or with the revised plan near the end, this box and the plan win.
>
> 1. **Correction.** The locked Fork RL test did **not** start from true simulation states. `scripts/fork_rl_v2.py` (`farm` mode, `SNAPSHOTS = (20, 30, 40)`) saves its parent states from rollouts of the static tuned model, 100, 150 and 200 frames after a true start. So the 30-frame F(t) deficit was measured from the model's own states, already 100–200 frames into a rollout. It cannot tell a one-step failure from errors that build up over time. Earlier versions of this report said that the deficit "appears within 30 frames of a true state" and used that to rank pushforward training low. That inference was wrong and has been withdrawn. A direct test (step 2 of the plan) now decides it.
> 2. **Direction (Yajat, Dec 10).** Pursue a **fixed correction that helps an attached bubble break away at the neck and keep rising**, not another policy that adjusts random noise. Before Friday, start no GPU runs. The paper leads with the finding that the emulator can look right frame by frame and still produce too few rising bubbles, and it reports the tracker's uncertainty alongside that result. After Friday, the order is:
>    1. validate the tracker against blind human labels;
>    2. test a small correction where the bubble's neck meets the hot wall, against the unchanged model with the same starting states and noise;
>    3. if a fixed correction works, keep it as the baseline. RL returns only to test whether choosing *when* to apply the correction beats the fixed rule.

**Bottom line.** Every method tried so far has left Bubbleformer-S frozen, and the locked Fork RL test now confirms what Exp 5–7 suggested: no change to the noise near the wall makes wall bubbles rise sooner. Noise can only lower the rise rate, and RL finished 0.0052 worse than the one-decision arm on the locked metric ([Fork RL locked results](../results/fork_rl/Fork%20RL%20-%20full%20results%20of%20the%20locked%20test.pdf)). The next step is therefore not another add-on. It is a short set of diagnostics costing about $10–15, which decide where the missing rises are lost, followed by the cheapest fix that targets that place. The best-supported options are an inference-time neck/size "surgery" rule (if bubbles fail to pinch off) and a short fine-tune of the S weights with departure-window oversampling and a near-wall interface loss (if the one-step map itself is biased). A CRPS "probabilistic retrofit" that unfreezes the backbone is the generative option with the best cost profile. Diffusion from scratch, PDE foundation models, solver-in-the-loop hybrids and simply switching to the L model rank last. The locked test scored 30 frames ahead from states the model had itself produced 100–200 frames into a rollout. In those states, small and medium wall bubbles rose at only a quarter to a half of the simulation's rate. Whether that deficit comes from a single wrong step or from errors that build up over the rollout is still open (see the revision box), so pushforward training stays on the list until a start-state test decides it. All thresholds below are proposals. Almost all of the 2026 literature is preprints, several read only as abstracts, and no published work measures bubble departures or event rates after any of these fixes. The budget is under $100. The revised plan (Dec 10) costs about $55–90: $0 on tracker validation, $5–10 on a start-state test, $5–15 on a fixed neck-wall correction, $15–25 on confirming it, and $30–40 on an RL test of when to apply it. The fine-tune pilot ($25–40) runs instead of the correction's later steps only if the correction fails.

Statement tags: **[Measured]** = a number from the project's own files; **[Literature]** = a cited paper (2026 items are mostly arXiv preprints read via alphaXiv summaries or abstracts); **[Inference]** = this report's reasoning or arithmetic.

## The locked test shows a size-graded rise deficit from the model's own states

The Fork RL test started each target wall bubble from a parent state that the static tuned model had produced 100, 150 or 200 frames after a true start (corrected Dec 10), and tracked the bubble for 30 frames. A "rise" was scored when the bubble's center sat at or above 1 length unit with the bubble still off the wall 3 frames later. Even the static arm (frozen S, frozen head, tuned noise) under-produced rises in every stratum **[Measured]** ([Fork RL locked results](../results/fork_rl/Fork%20RL%20-%20full%20results%20of%20the%20locked%20test.pdf)):

| Twall, bubble size | Simulation F(30) | Static arm F(30) | Static / simulation |
|---|---|---|---|
| 97, small | 0.118 | 0.031 | 0.26 |
| 97, medium | 0.211 | 0.075 | 0.36 |
| 97, large | 0.446 | 0.339 | 0.76 |
| 107, small | 0.155 | 0.041 | 0.26 |
| 107, medium | 0.219 | 0.103 | 0.47 |
| 107, large | 0.629 | 0.466 | 0.74 |

In the static arm, 47% of target bubbles were still on the wall after 30 frames and 25% were absorbed into another blob **[Measured]**. Over the full rollouts, the earlier audit found the same picture from a different angle. The simulation's median bubble area is 44 coarse cells, against 85 for S and 63 for tuned noise. Its rising wait is 15 frames, against 55 for S and 28 for tuned noise **[Measured]** ([RL audit](prior_research/rl_audit_for_bubble_timing.md)). Whole-field rising ratios are 0.29–0.30 at Twall 97 and 0.54–0.63 at 107 for S alone. The best add-on, tuned noise plus R3d, reaches only 0.62 and 0.79 **[Measured]** ([Exp 5/6 results](../results/posttrain/RESULTS_EXP5_EXP6.md)).

Three inferences follow, and they reorder the literature's menu **[Inference]**. First (corrected Dec 10), the parent states were themselves 100–200 frames into a rollout. So this test cannot separate a one-step failure from exposure bias, meaning errors that build up over long autoregressive rollouts. The comparison of short forecasts from simulation states with forecasts from the model's own states (step 2 of the plan) settles it. Second, the deficit is size-graded: large bubbles rise at about three quarters of the simulation rate, small ones at about a quarter. That pattern fits a model that cannot complete pinch-off for small attached bubbles, which then merge, more than a model that moves detached bubbles too slowly. Third, capacity does not fix it. Bubbleformer-L cuts relative vapor-volume error by about 7–19× over S on these Twall values ([Bubbleformer, Table 8](https://arxiv.org/abs/2507.21244)), yet its rising ratio is 0.25 against S's 0.29 **[Measured]**. "Use the bigger model" can be killed now.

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

Leave velocity alone. With phase change, ∇·u ≠ 0 at the interface ([BubbleML](https://arxiv.org/abs/2307.14623)), so a divergence-free projection would be wrong **[Inference]**. Calibrate the gate from the simulation's own departures, not from Fritz or Han–Griffith. BubbleML is 2D planar, and those correlations are 3D. Cannon et al. give 2.2 λ as the tallest spreading 3D bubble (2.64 λ for a pinned one) against 3.42 λ for 2D columnar shapes ([arXiv 2609.24342](https://arxiv.org/abs/2609.24342)) **[Literature]**. The main risk is what happens after the cut. Four of the five history frames still show the bubble attached, so the model may re-merge it with the wall. T-B and a re-attachment metric guard against this.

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

All of these are **[Literature]**. Expect a partial gain. Whether oversampling and the near-wall loss matter more than unroll length depends on the start-state test in step 2 of the plan (corrected Dec 10) **[Inference]**.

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

## Revised plan (Dec 10): tracker first, then a fixed neck-wall correction, then RL only for timing

| Step | What | Compute | Cost | Decision |
|---|---|---|---|---|
| Friday | No GPU runs. The paper leads with the finding that the emulator looks right frame by frame but produces too few rising bubbles, and reports the tracker's identity uncertainty (28–52% by arm) next to it | none | $0 | Submission |
| 1 | **Validate the tracker against blind human labels**, using clips whose source (simulation, model, noise arm) is hidden. Before that, archive the raw results with checksums. Score with `lifecycle.table(..., strict=True)` (added Dec 10). Under the default, a bubble that vanishes or merges during the 3-frame confirmation window still counts as a rise; the locked score used that default. Using the same starting states with and without noise, check whether the extra threshold crossings under noise are bubbles that detach and keep rising, or small fragments | CPU + 1–2 h labeling | $0 | Pass: precision and recall ≥ 0.85 within 3 frames on model clips; otherwise fix the tracker first |
| 2 | **Start-state test.** Run short forecasts (30–60 frames) of the unchanged model from true simulation windows and from the model's own parent states (the saved 100/150/200-frame parents), with the same target bubbles and noise. Add the oracle tests T-A (start just before a real pinch-off) and T-B (start just after a real departure) | 2–5 A100-h | $5–10 | Deficit from simulation starts means the one-step map is at fault; deficit only from model states means errors build up |
| 3 | **Fixed neck-wall correction against the unchanged model.** Use a small, rule-based correction where the neck of an attached bubble meets the hot wall: the neck/size surgery described above (thin the neck by 1–2 cells, redistance the SDF, at most one cut per bubble), with redistance-only and no-correction controls. Use the same starting states (both kinds from step 2) and the same noise | 2–6 A100-h | $5–15 | Pass: F(t) rise timing improves (paired interval excludes 0), median bubble size moves toward the simulation's (44 cells) and not past it, heat-flux W1 and vapor fraction within the locked margins, Twall 85 overshoot ≤ 1.5 |
| 4 | If step 3 passes, **keep the fixed correction as the new baseline** and confirm it with 3 head seeds at 97, 107, 85 and 117 | 6–12 A100-h | $15–25 | Final claim for the correction |
| 5 | **RL only for timing.** Test whether a policy that chooses *when* (and on which bubble) to apply the fixed correction beats applying it by rule. Reuse the locked fork harness with the fixed correction as the comparison arm, and gate it first on a preflight showing that the timing choice changes F(30) | 15–20 A100-h | $30–40 | RL is worth reporting only if it beats the fixed rule |

Total: about $55–90 under the $100 cap **[Inference]**. If step 3 fails, or distorts bubble size or heat flux, the budget goes instead to the fine-tune branch (three-arm pilot, $25–40). Add the pushforward arm A1 back if step 2 shows that errors build up rather than a one-step failure. The CRPS retrofit stays a reserve. Stop the instance between jobs: billing is per minute, and the Fork RL run idled for about 4.5 of its 19.5 hours ([Fork RL locked results](../results/fork_rl/Fork%20RL%20-%20full%20results%20of%20the%20locked%20test.pdf)) **[Measured]**.

Two caveats limit every number in this plan. The departure detector never passed its labeling gate (best second-set precision 0.70 on rollouts), so the plan uses only the detector-free rising count and the locked lifecycle tracker. Even that tracker is unsure of the identity of 28–52% of target bubbles, depending on the arm **[Measured]** ([Exp 5/6 results](../results/posttrain/RESULTS_EXP5_EXP6.md); [Fork RL locked results](../results/fork_rl/Fork%20RL%20-%20full%20results%20of%20the%20locked%20test.pdf)). And all results come from one backbone (S) and one fluid (FC-72).

## Conclusion

The project's failures now form a usable map rather than a dead end. Seven experiments that left the weights frozen showed that the missing rises are not reachable by sampling, selection or rewards. The locked test adds that, from the model's own mid-rollout states, the loss is worst for small bubbles. Whether the one-step map fails to complete departure or errors build up over the rollout is now a direct, cheap test (step 2). Either answer narrows the problem. Either way, the oracle tests are worth more to the paper than any single fix. A result such as "S lifts 90% of correctly detached bubbles but completes only 30% of imminent pinch-offs" would be the first mechanism-level account of an event-rate failure in a learned boiling emulator.

The most plausible success is a combination: a physics topology rule that proves departure is the bottleneck, then a short fine-tune with departure-window oversampling and an interface loss that learns what the rule imposes. The rule is cheap and interpretable but hand-tuned. The fine-tune is general but its gain is likely partial. Reporting both against the same locked metric, with three training seeds and the Twall 85 overshoot guard, would be a defensible contribution even if neither reaches a rising ratio of 1.0.
