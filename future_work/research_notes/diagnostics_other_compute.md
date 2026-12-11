# Diagnostics, other methods, and compute for fixing Bubbleformer's missing bubble rises

Scope note: these notes cover only what earlier project reports did not cover. Those reports already cover noise tuning, pushforward and unrolled training, flow-matching and diffusion heads, PDE-Refiner, Thermalizer, SMC and Feynman-Kac steering, CEM calibration, Sussman reinitialization and NUCLEUS-MoE, re-seeding nucleation sites, longer context (5 to 10 frames), and RL rewards. See `reports/Bubble departure timing methods.md` and `reports/RL audit for bubble timing.md`. Project numbers come from `RESULTS_EXP5_EXP6-20261207T195133-2cf5.md` and the RL audit. Searched on Dec 10, 2026.

## Q1. Which 2-3 diagnostics decide between "fix the training objective", "go generative", and "add physics correction"?

### Takeaway
Three diagnostics can sort the failure, and two of them need no training. (1) A curve of rise recall against lead time, starting from true simulation windows, says whether the one-step map can produce a rise at all. (2) A rise count on training-Twall rollouts and on downsampled simulation data rules out extrapolation and resolution as causes. (3) Per-phase one-step error on true windows, together with a model ensemble launched from true states, says whether the model is biased, which needs a physics or objective fix, or under-dispersed, which a generative fix can address. Bubbleformer's own paper and config remove two candidate explanations: Twall 97 and 107 lie inside the training range, and the larger L model has far lower vapor-volume error than S, yet the project measured L's rise ratio as no better than S's (0.25 against 0.29).

### Cited Findings
**Facts about the base model and data (Bubbleformer paper and repo):**
- Bubbleformer is trained only with teacher forcing. "The model inputs are always the simulation ground truths [ϕ, T, u] t−k:t−1", with temporal bundling: 5 history frames predict the next 5 frames. The loss is relative L2 on the SDF, temperature and velocity, with no data normalization. The authors say that "a valid signed distance field is essential to learn renucleation." — [Bubbleformer, arXiv 2507.21244, App. C.1-C.2](https://arxiv.org/abs/2507.21244)
- Sizes: S has 29.5M parameters (embed 384, 6 heads). L has 115.8M (embed 768, 12 heads). Both have 12 blocks and a 16x16 patch. Training ran 250 epochs x 1000 iterations, batch 4 per GPU, Lion optimizer, learning rate 5e-4. — [Bubbleformer App. C, Tables 4-5](https://arxiv.org/abs/2507.21244)
- The released subcooled pool-boiling config trains on FC-72 at Twall 86, 88, ..., 116 (every even value) plus R515B at 15-45 °C. Validation uses FC-72 Twall 97 and R515B 30. Other settings: `downsample_factor: 1`, `time_window: 5`, `start_time: 100`. — [HPCForge/bubbleformer `poolboiling_subcooled.yaml`](https://github.com/HPCForge/bubbleformer)
- The subcooled FC-72 dataset covers Twall 85-117. The number of nucleation sites grows with Twall: 15 at 97 °C and 25 at 107 °C. Each simulation is 512x512 on an 11.68 x 11.68 mm domain, Δt = 0.1 nondimensional, 2000 steps. — [Bubbleformer Table 1 and Table 13](https://arxiv.org/abs/2507.21244)
- For constant wall temperature, Flash-X re-seeds a bubble after a nucleation wait time of 0.4 t_c for FC-72. "New bubbles reappear on the heater surface at nucleation sites with seed radii after specified wait time." — [Bubbleformer Sec. 3.1, App. B.5.2](https://arxiv.org/abs/2507.21244)
- On the paper's own metrics for subcooled FC-72, L beats S on relative vapor-volume error: 0.376 against 2.658 at 97 °C and 0.123 against 2.318 at 107 °C. L is worse on heat-flux KL at 97 °C (1.407 against 1.060). The authors attribute L's advantage to "condensation vortices". — [Bubbleformer Table 8](https://arxiv.org/abs/2507.21244)
- In the single-bubble study, out-of-distribution wall superheats (29, 45) were "significantly worse". For FC-72, the model "fails" to capture the decrease in bubble growth time as superheat rises. The authors therefore held out only in-distribution trajectories for pool boiling. — [Bubbleformer App. C.3-C.4](https://arxiv.org/abs/2507.21244)
- The authors note that FFNO and UNet show "large error spikes during violent bubble detachment events", while Bubbleformer's error stays uniformly low. That is a trajectory-error claim, not an event-count claim. — [Bubbleformer Sec. 6.3](https://arxiv.org/abs/2507.21244)

**Literature on diagnosing missed events:**
- "Do Neural PDE Solvers Learn the Right Dynamics?" evolves ensembles of nearby initial states under both DNS and each solver, and compares conditional event probabilities case by case. Models whose aggregate extreme-event frequency matches DNS can still over- or under-estimate event probability within individual initial-state ensembles. In one branch-separation case, 10 of 11 configurations (U-Net, AFNO, DPOT, PDE-Refiner, ACDM, DySLIM) predicted 0% events where DNS gave 100%. The one configuration that recovered the events also predicted events in 69.6% of the DNS non-event group. — [Li et al., arXiv 2610.06952](https://arxiv.org/abs/2610.06952)
- The same paper splits rollout error into a local one-step error (the true solver applied to the predicted state) and propagated error. It shows that lower trajectory error can hide larger local errors, for example U-Net H1 against H4, and FNO members that later blew up. It also reports that ensemble contraction (under-dispersion) is widespread among neural solvers. — [arXiv 2610.06952](https://arxiv.org/abs/2610.06952)
- Data-ablation evidence: an EDM diffusion emulator of the Holton-Mass model, trained with all transition windows removed, produced no transitions in free rollouts, and initial-condition optimization also failed to produce them. FourCastNet trained without strong cyclones could not extrapolate to them (Sun et al. 2025, as cited in this paper). — [Darman, Abbot and Chattopadhyay, arXiv 2612.09432 (Dec 6, 2026)](https://arxiv.org/abs/2612.09432)
- Benchmarks of PDE foundation models select checkpoints by one-step teacher-forced validation MSE (FNO, DeepONet, DPOT, GPhyT, Poseidon). Walrus is the exception and selects by multi-step rollout loss. Across all models, full-horizon error exceeds short-horizon error in 140 of 144 configurations. Checkpoint selection is therefore a hidden part of the objective. — [Park et al., arXiv 2610.31935](https://arxiv.org/abs/2610.31935)

### Inferences
**D1. Rise recall against lead time, starting from true states. Cost: about 1-3 GPU-h, no training.**
1. For every rising event in the Twall 97 and 107 simulations, find the frame at which its center crosses 1 length unit above the wall.
2. Start the model from the true 5-frame window ending τ = 0, 5, 10, 20 and 40 frames earlier.
3. Roll forward 10 to 60 frames with no noise, and score whether a rise occurs within ±4 frames of the true time and position.
4. Score matched non-event windows the same way to get false positives.

Each start is only 2-12 bundles, so 200-400 starts are cheap. How to read the result:
- Recall near 1 at τ ≈ 0-5, falling with τ: the map can do lift-off, and the loss comes from drift in free rollouts. Fix the objective (pushforward, unrolled or multi-stride training, rollout-based checkpoint selection).
- Recall low even at τ ≈ 0, when the neck is already pinching: the one-step map cannot complete pinch-off. Add a physics correction (interface reinitialization, re-seeding), or change the representation or resolution.
- Recall moderate, with the true event inside the model's noisy ensemble at a low rate: the rise is under-dispersed but reachable. Go generative.

This turns the "can it do it at all" question of the gray-swan paper and the conditional-probability idea of 2610.06952 into one cheap test. [Inference]

**D2. Per-phase one-step error and bias on true windows. Cost: about 1 GPU-h plus CPU.** Label true frames by phase (growth, necking, lift-off, rising) with the existing tracker. Compare one-step predictions with the truth:
- signed SDF error in a band around the interface,
- neck width,
- vertical velocity of the bubble centroid,
- vapor area per bubble.

A systematic bias (thicker necks, slower rise velocity, areas pulled toward merged sizes) points to deterministic regression to the mean and to a physics or objective fix. Unbiased error with a large spread points to stochasticity, which a generative model addresses. The project already measured merged bubbles in rollouts: median area 85 cells for S against 44 in the simulation. D2 tests whether that bias already appears in one step. [Inference]

**D3. Rule out extrapolation and resolution. Cost: CPU, plus about 2-4 GPU-h of rollouts.**
- (a) Twall 97 and 107 lie inside the trained grid (96/98 and 106/108 are training files). Run the rise count on S rollouts at 96, 98, 106 and 108. If those are also near 0.3-0.6 of the simulation, the deficit is not a generalization failure. [Inference from the repo config]
- (b) The released config uses `downsample_factor: 1`, meaning 512x512 training. The project runs on 128x128. Run the detector-free rise count on the simulation at 512 and at 128 (block-average the SDF and recompute). If the 128 version already loses rises, through thin necks or small departing bubbles merging at grid scale, the ceiling is below 1.0 and the target must be renormalized. At 128 the cell size is 11.68/128 ≈ 0.091 mm, so the simulation's median bubble of 44 cells is only about 7 cells across. [Inference]
- (c) Count rising events per training file and per 5+5 training window. This gives the number of lift-off examples the loss sees and their fraction of all windows. [Inference]

**Capacity and history.** The paper shows L reduces vapor-volume error by about 7-19x, yet the project measured L's rise ratio at 0.25 against S's 0.29. Capacity therefore does not fix rises, which argues against "just scale up". A history-length ablation needs retraining, which is costly (see Q3), and an earlier project probe found that time since the last departure adds almost nothing. Do D1-D3 first. [Inference from cited Table 8 and project numbers]

**Decision rule:**
- D1 high at short lead and D2 unbiased: fix the objective (rollout training, multi-stride).
- D1 low at τ ≈ 0, or D2 biased at the neck: add physics correction (reinit, re-seeding) or work at higher resolution.
- D1 shows the event in a noisy ensemble at a low rate, with D2 unbiased: go generative or use selection (SMC).
- D3a shows the same deficit at training Twalls: the problem is in the base model's dynamics, not interpolation.
- D3b shows rises lost by downsampling: change the target before changing the model.

[Inference]

### Gaps
- I found no published paper on "teacher-forced conditional event recall" for PDE emulators under that name. The nearest are 2610.06952 (conditional event probability over perturbed initial-state ensembles, which needs a DNS ensemble that the project cannot afford) and the gray-swan data-ablation papers.
- No paper measures how the BubbleML 512→128 downsampling affects departure counts.
- I did not verify whether the project's S/L checkpoints were trained at 128 or 512. The released config says downsample 1, but the project runs at 128x128.
- The number of departures per training window is not published anywhere and must be computed.

## Q2. Which non-standard methods have real evidence for fixing event statistics in emulators?

### Takeaway
Few have direct evidence for event rates. The strongest are multi-stride or temporal-coarsening prediction, which fixed long-time turbulence statistics, and ensemble-informed conditioning, which improved exceedance frequency in quasi-geostrophic flow when data were limited. Fine-tuned PDE foundation models help short-horizon accuracy but still amplify error over rollouts, and none has been tested on boiling. Test-time adaptation, Onsager-Machlup steering and rare-event splitting are evaluation or what-if tools. None has evidence that it fixes an emulator's own event rate.

### Cited Findings
**Temporal coarsening and multi-stride prediction:**
- Fixed fine-stride autoregressive neural operators degrade long-time statistics. On turbulent channel flow at 10 DNS steps per snapshot, fixed-stride IFF errors exceeded 100% for RMS-fluctuation and Reynolds-stress profiles. Stride-conditioned independent predictors at power-of-two strides, plus a trained fusion module, cut them by more than 98%: RMS error 1.42 to 0.046, and to 0.027 after refinement. On homogeneous isotropic turbulence, energy-spectrum error fell from 10.5 to 0.145. Stage 2 freezes the predictors and trains only a small fusion module with statistical losses on long rollouts. — [Pan et al., arXiv 2604.12794](https://arxiv.org/abs/2604.12794)
- Both very small and very large time steps degraded neural-operator long-time predictions in forced isotropic turbulence (prior work as summarized in 2604.12794). — [arXiv 2604.12794, Sec. 1](https://arxiv.org/abs/2604.12794)
- Bubbleformer uses Δt = 0.1 nondimensional, with bundles of 5 frames. The FC-72 nucleation wait time is 0.4 t_c. — [Bubbleformer](https://arxiv.org/abs/2507.21244)

**Ensemble-informed conditioning and nudging:**
- Mechanism-aware ensemble conditioning (NeurIPS 2026) adds a small FiLM network fed by the mean and spread of a nudged ensemble. With 20x less training data, it beat the unconditioned STORN on high-threshold quasi-geostrophic exceedance diagnostics. Event-frequency error fell from 0.147 to 0.069 for ψ2, and the averaged value from 0.121 to 0.072. A random-direction control was much worse. It requires a cheap imperfect simulator to run the nudged ensemble. — [Thiel, Bello-Rivas, Kevrekidis and Sapsis, arXiv 2609.30746](https://arxiv.org/abs/2609.30746)

**Foundation models:**
- Seven-model benchmark: DPOT-L (509M), GPhyT-L (385M), Poseidon-L (629M) and Walrus (1.3B) fine-tuned, against FNO and DeepONet trained from scratch. At least one fine-tuned foundation model beat both scratch baselines in 26 of 30 short-horizon cells and 21 of 24 full-horizon cells.
- In the same benchmark, full-horizon VRMSE exceeded short-horizon VRMSE in 140 of 144 cases (median amplification 2.04). Walrus had the lowest full-horizon error in 16 of 24 cells, with median amplification 2.70. On cylinder flow, scratch FNO's full-horizon error was more than 10x lower than every foundation model's.
- No boiling or BubbleML data appear in that benchmark. GPhyT's pretraining includes "multiphase systems". — [Park et al., arXiv 2610.31935](https://arxiv.org/abs/2610.31935)

**Steering toward unseen events:**
- Onsager-Machlup action minimization over a whole trajectory, using a diffusion emulator's learned score, produced gray-swan transitions the emulator never saw in training. Free rollouts and initial-condition optimization both failed. The method gives plausible paths to a set endpoint, not correct event rates. It needs a score, so it does not apply to deterministic emulators. — [arXiv 2612.09432](https://arxiv.org/abs/2612.09432)

**Rollout-training objectives without event evidence:**
- HERO (history-enriched rollout training) cut nRMSE@100 by about 34-36% over the strongest baseline on 9 PDE benchmarks, at no inference cost and a few percent slower training. It reports trajectory error and stable-step counts only, not event statistics. — [HERO, arXiv 2607.29135](https://arxiv.org/abs/2607.29135)
- DoPr ("Optimization for Test-Time Performance, not Validation Loss") targets the gap between one-step training and rollout deployment. I read only the abstract. — [arXiv 2606.06418](https://arxiv.org/abs/2606.06418)

**Test-time adaptation (abstracts only):**
- The papers found target distribution shift of steady-state or engineering surrogates, not event statistics in chaotic rollouts: SIMSHIFT ([arXiv 2506.12007](https://arxiv.org/abs/2506.12007)), D-optimal TTA ([arXiv 2602.15820](https://arxiv.org/abs/2602.15820)) and neural operator splitting ([arXiv 2602.00884](https://arxiv.org/abs/2602.00884)).
- Event-Triggered Context Healing (ETCH) stabilizes foundation-model rollouts by repairing context when triggered. Abstract only. — [arXiv 2609.32321](https://arxiv.org/abs/2609.32321)

**Rare-event sampling:**
- Forward Flux Sampling coupled to a neural weather emulator estimated conditional tropical-cyclogenesis rates. Abstract only. — [arXiv 2606.30920](https://arxiv.org/abs/2606.30920)
- AMS and twisted-SMC rare-event estimators exist for language models and SDEs ([arXiv 2608.21736](https://arxiv.org/abs/2608.21736); [arXiv 2611.00903](https://arxiv.org/abs/2611.00903)). These estimate the probability of rare outcomes. They do not change an emulator's rate.

**Mixture of experts in the released code:**
- The HPCForge repo already contains `models/moe_pot.py`, `layers/moe_conv_layers.py` and `data/moepot_dataset.py`. The Bubbleformer paper names patch-level MoE routing as future work. — [HPCForge/bubbleformer repo tree](https://github.com/HPCForge/bubbleformer); [Bubbleformer Sec. 7](https://arxiv.org/abs/2507.21244)

### Inferences
**Temporal coarsening is the best-supported idea not yet tried.**
- If the wait time is in units of t_c and Δt = 0.1 t_c, the whole re-seed wait is about 4 frames, shorter than one 5-frame output bundle. The FC-72 rise of 1 length unit takes on the order of 10 frames (t_c = l_c/u_c).
- The cheapest version freezes S and trains only a small stride-2 or stride-4 head, or fine-tunes S at stride 2 (every other frame). Rollouts then take 2-4x fewer autoregressive steps, which also makes evaluation cheaper.
- Evidence comes from turbulence statistics, not bubble events. [Inference]

**Foundation-model fine-tuning is a poor bet under $150.**
- It brings no evidence for events and costs a lot: Walrus has 1.3B parameters, and 512x512 four-field boiling would need adapters.
- The benchmark shows these models still amplify error over long rollouts, and they would face the same teacher-forcing issue.
- GPhyT is the only one whose pretraining mentions multiphase flow. [Inference]

**Ensemble conditioning and nudging do not fit directly.** There is no cheap imperfect simulator to nudge. One could use S itself, run as a noise-perturbed ensemble, as the "sensor" and FiLM-condition a small head on its spread, but no study has tested that. [Inference]

**Test-time adaptation and OM steering belong in the paper's discussion, not as fixes.** The gray-swan result supports the claim that an emulator cannot produce events its training data under-represents. Use it to argue for D3c (counting departures per training window). [Inference]

**Rare-event splitting (AMS or FFS) fits evaluation, not training.** The rising count is a frequent event (tens per rollout), so the rare-event machinery is not needed to estimate it. The bottleneck is chaos across seeds, which plain replication with more rollouts handles better. [Inference]

**MoE by bubble phase.** The released code may make a phase or region router cheap to try. NUCLEUS-MoE (covered earlier) is the precedent. [Inference]

**Seed averaging and ensembles.** Averaging the fields from several seeds would smooth interfaces and reduce rises. Average statistics across seeds, never fields. [Inference]

### Gaps
- No paper found applies Poseidon, DPOT, MPP, Walrus or GPhyT to BubbleML or to any boiling or nucleation dataset.
- No paper found applies test-time training to fix event rates in a chaotic emulator.
- No paper found tests stride or temporal coarsening on discontinuous events such as bubble pinch-off.
- Several papers (ETCH, DoPr, FFS-cyclogenesis, the TTA papers) were seen only as abstracts.

## Q3. What does $150 on Lambda buy, and which candidates fit?

### Takeaway
Lambda's public on-demand prices (page footer "© 2026", read Dec 10, 2026) are $1.99 per GPU-hour for an A100 40 GB, so $150 buys about 75 A100-40GB hours. That is about 47 h on an A100 80 GB, 33 h on an H100 or 19.5 h on a B200. A10 and GH200 are not listed. A full Bubbleformer retrain does not fit: S took 48 h on 4 A30s and L took 60 h on 2 A100s at the paper's resolution. Short fine-tunes and all the diagnostics above fit easily.

### Cited Findings
- Lambda on-demand per-GPU-hour prices, as listed:

  | GPU | Memory | Price per GPU-hour |
  |---|---|---|
  | HGX B200 | 180 GB | $7.69 |
  | HGX H100 | 80 GB | $4.59 |
  | HGX A100 | 80 GB | $3.19 |
  | HGX A100 | 40 GB | $1.99 |
  | Tesla V100 | 16 GB | $0.79 |

  Other terms: "Pay by the minute", "no egress fees", prices exclude sales tax/VAT. The page offers 8x, 4x, 2x and 1x configurations but does not say which apply to each GPU. No effective date is shown beyond "© 2026". A10 and GH200 are not on the price list (GH200 is only mentioned in passing). Reserved and 1-Click Cluster B200 prices are $8.87-9.86. — [Lambda pricing (lambda.ai/pricing redirects to lambda.com/pricing)](https://lambda.com/pricing); [Lambda instances](https://lambda.com/instances)
- Bubbleformer training cost, with S and L on the same schedule (250 epochs x 1000 iterations, batch 4 per GPU, 4 GPUs for S and 2 for L):

  | Model | Hardware | Wall time | GPU-hours |
  |---|---|---|---|
  | S | 4x A30 (DDP) | about 48 h | about 192 A30-h |
  | L | 2x A100 (DDP) | about 60 h | about 120 A100-h |

  — [Bubbleformer App. C.1-C.2](https://arxiv.org/abs/2507.21244)
- Project-internal estimate from the RL audit: 48 rollouts take about 6 GPU-h on the course's free GPUs, about 0.125 GPU-h per rollout. — `reports/RL audit for bubble timing.md`, Bet 3 [project estimate, not measured on Lambda]

### Inferences
**Full retrain.** S's 192 A30-hours are roughly 100-130 A100-hours, about $200-260. This assumes A30 throughput is about 0.5-0.65 of an A100's, which I did not verify. L's 120 A100-hours are about $240 on 40 GB, or $383 if 80 GB was needed. Neither fits $150 at the paper's settings. If the project trains at 128x128 instead of 512x512, tokens drop 16x and cost should fall several-fold, but this must be measured. [Estimate]

**What $150 (about 75 A100-40GB hours) buys.** Each line is a separate candidate.

| Candidate | GPU-hours | Cost |
|---|---|---|
| All diagnostics D1-D3 | about 5-8 | about $10-16 |
| About 600 rollouts of 1000 frames each (at 0.125 GPU-h per rollout, assuming similar A100 speed) | 75 | $150 |
| A 3-seed x 8-rollout x 2-Twall evaluation grid of one arm (48 rollouts) | about 6 | about $12 |
| Stride-2/4 fine-tune or frozen-backbone stride head on S (10-20% of the original schedule, 25-50 epochs) | about 10-25, plus 6 per evaluated arm | about $20-50, plus $12 per arm |
| Pushforward or rollout-selection fine-tune of S, 1 seed (prior report estimated 1-3 GPU-days) | about 10-25 per seed | 3 seeds may reach $60-150 |
| Context 5→10 retrain | effectively a full retrain | does not fit |
| Foundation-model fine-tune (Walrus 1.3B, Poseidon-L 629M), including evaluation | likely tens to hundreds | likely does not fit |

The foundation-model fine-tune also may not fit in 40 GB at 512x512 without memory tricks. [Estimate]

**Suggested split.** About $15 on D1-D3. If D1 says "objective", put $50-80 into one objective fix (stride head or pushforward fine-tune), with 3 seeds x 8 rollouts at 97/107 and at two training Twalls. Keep $40-60 as reserve for confirmation seeds, since seeds differ a lot. Buy A100 40 GB rather than H100: S fits in 40 GB, and per-dollar throughput for a 30M-parameter model is unlikely to favor the H100. [Inference]

**Billing.** Billing is per minute, so stop instances between jobs. Dataset staging time is billed too. The FC-72 subcooled set is 320 GB at full resolution for all fluids. Pre-downsample to 128 before upload, or keep the data on the instance's local SSD. [Inference from cited dataset size and billing terms]

### Gaps
- Lambda's page shows no effective date for prices and no 1x availability per GPU type. A10 and GH200 prices were not found on the official page.
- Throughput of the A30 relative to the A100 was not verified.
- Actual S rollout speed on a Lambda A100 at 128x128 is not published. The 0.125 GPU-h figure is the project's own estimate on different hardware.
- The paper does not say whether its A100s were 40 GB or 80 GB.
- No fine-tuning cost for Walrus or Poseidon on a dataset of BubbleML size was found.
