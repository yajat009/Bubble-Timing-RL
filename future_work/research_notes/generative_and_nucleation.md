# Generative emulators and nucleation conditioning as fixes for missing Bubbleformer rises

Scope: generative (diffusion, flow-matching, CRPS) emulators, turning the pretrained deterministic Bubbleformer-S into a generative model, conditioning on nucleation, and other boiling and multiphase ML emulators. Research date: 2026-12-10. Dates are first-arXiv dates. Most 2026 papers were read as alphaXiv summaries or abstracts. The exceptions, read in full or by targeted text search, are Bubbleformer, NUCLEUS-MoE, the ACDM benchmark and the gas-liquid flow-matching paper (2610.16327).

Relation to the prior reports (read first):
- "Bubble departure timing methods" already covers the ACDM benchmark ("mostly settle into a mean flow"), Addison et al. precipitation diffusion, Legasa over-dispersion, HB-ARFM damping, the Flash-X Halton-site and t_wait rule, NUCLEUS-MoE's linear site count, and the P0 "seed count vs departure count" split. It cut PDE-Refiner. These notes do not repeat those points. They add: (a) BubbleML 2.0 metadata that gives per-heater nucleation-site coordinates, (b) a ready-made renucleation routine in the BubbleML repo, (c) the "probabilistic retrofitting" literature (unfreeze the backbone and train with CRPS), which none of the three reports covers, (d) compute numbers for training a generative emulator from scratch, and (e) evidence that generative models do not automatically fix event frequencies.
- "RL audit" concluded that the deficit sits in the backbone ("fewer, larger, merged bubbles"). These notes agree. Every method the project has tried kept the backbone frozen. The retrofitting literature is the main published route that changes backbone weights cheaply.
- Disagreement or refinement: the timing report treats the wait rule as a minor contributor because t_wait is about 4 frames. A different mechanism may matter more at 128x128. A fresh seed (radius 0.1 l_c) may be about one grid cell or smaller, so the emulator may not represent the seed at all (see Q3, Inferences). This has to be checked against the actual grid spacing.

## Q1. Do generative full-field emulators restore intermittent events and correct event rates, or only sharpen fields?

### Takeaway
Generative emulators reliably beat MSE emulators on sharpness, spectra, marginal distributions and long-rollout "liveness". Examples: vortex shedding is kept alive, and bubble kinematics and morphology distributions are better matched. But almost no published PDE work measures event rates or waiting times directly. Several 2026 papers show generative models can still get state frequencies wrong, or cannot produce events that are absent from training. So the published evidence on generative emulators supports "probably helps", not "proven to fix rates".

### Cited Findings
- In the ACDM benchmark, the diffusion model (ACDM) closely reproduces the main vortex-shedding frequency peak over about 8 shedding periods (T=240). The transformer-VAE and PDE-Refiner baselines "fail to accurately reproduce the main vortex shedding frequency" — [Kohl, Chen, Thuerey, ACDM benchmark (arXiv 2309.01745)](https://arxiv.org/abs/2309.01745)
- In the same benchmark, ACDM without conditioning noise loses its error tolerance, and adding tuned training noise "mostly restores" it. A U-Net with tuned training noise reaches "competitive temporal stability compared to ACDM" but "does not provide deterministic models with the ability for posterior sampling" — [ACDM benchmark, App. G](https://arxiv.org/abs/2309.01745)
- Bubbly flow (closest multiphase case found): a flow-matching surrogate of 32-bubble Front-Tracking swarms (BubbleSH) was compared with a deterministic-regression ablation of the same network. Regression gave the best IoU and Chamfer distance but the worst distribution alignment. Kinematics W_IQR was 0.311 for regression vs 0.164 for flow matching, and morphology 0.495 vs 0.229. The authors' reading: "mode-averaging primarily harms the marginal kinematic and shape statistics rather than the point-based ones." Limits: 30-frame windows only. "Long rollout stability and bifurcations have not been evaluated." No nucleation, no departure. (Oct 2026) — [Bennema ten Brinke et al., arXiv 2610.16327](https://www.alphaxiv.org/abs/2610.16327)
- Lost in Latent Space (NeurIPS 2025): latent diffusion emulators were "consistently" more accurate than deterministic latent solvers. They did better on VRMSE and power-spectrum RMSE even at the first step, with spread-skill near 1. The metrics are fields and spectra only, with no event statistics. Data: The Well Euler, Rayleigh-Bénard and turbulence-gravity-cooling. — [Rozet et al., arXiv 2507.02608](https://arxiv.org/abs/2507.02608)
- A CVAE probabilistic emulator of the stochastic Holton-Mass model (a sudden-stratospheric-warming proxy) reportedly reproduces "rare transition rates", regime persistence, the committor and the expected transition lead time. These claims come from the abstract only. No numbers and no deterministic baseline were seen. (Oct 2026) — [arXiv 2610.02069](https://www.alphaxiv.org/abs/2610.02069)
- Counter-evidence: a diffusion emulator of Holton-Mass trained without transition-region data "cannot produce transitions through direct sampling (rollout)". Transitions appear only after Onsager-Machlup action minimization. (Dec 6, 2026, abstract only) — [arXiv 2612.09432](https://www.alphaxiv.org/abs/2612.09432)
- Counter-evidence: "flow matching ... may get how often each state occurs wrong". On CIFAR-10 at a 100:1 class ratio, class-mass error was 0.088 (OT-CFM) and 0.096 (I-CFM) vs 0.049 with their mass-preserving coupling. Images and synthetic data only; no scientific application. (Oct 2026) — [G-MPCF, arXiv 2610.16780](https://www.alphaxiv.org/abs/2610.16780)
- StocBench (TUM, Aug 2026) evaluates on stochastic Kolmogorov flow. Flow matching gave the best one-step conditional distribution at high NFE. Stochastic samplers (DDPM) preserved the enstrophy spectrum better in the stochastic setting, while deterministic samplers (DDIM, DPM-2) did better in the deterministic-forcing setting. Results "do not translate between the two settings" — [Pfister, Holzschuh, Thuerey, arXiv 2608.22309](https://www.alphaxiv.org/abs/2608.22309)
- A 2026 turbulence perspective argues that "visual realism, pointwise error, and low-order spectral agreement [are] insufficient". It lists "rare-event fidelity", mode-collapse and calibration tests as required extra checks for generative models — [Biferale, Buzzicotti et al., arXiv 2610.35123](https://www.alphaxiv.org/abs/2610.35123)
- HiRO-ACEv2 (Oct 2026) matches 3 km precipitation, wind and pressure climatologies "up to the 99.9999th percentile" and produces realistic tropical cyclones in free runs. Event intensity comes from a diffusion downscaler, but event occurrence is set by a coarse autoregressive emulator — [Kwa et al., arXiv 2610.17693](https://www.alphaxiv.org/abs/2610.17693)
- Bubbleformer's own authors note that "the re-nucleation process learned by Bubbleformer is stochastic" even though it is trained with a relative-L2 regression loss — [Bubbleformer, arXiv 2507.21244](https://arxiv.org/html/2507.21244v1)

### Inferences
- The best-matched published analogue to "missing departures" is ACDM keeping vortex shedding alive where deterministic models decay to a mean flow. That is a periodic event, not a stochastic nucleation process. No boiling, nucleation or departure-rate result exists for a generative emulator. A generative Bubbleformer would itself be the first such test.
- The Holton-Mass gray-swan result implies that generative sampling only produces events inside the training support. Departures are abundant in BubbleML training data, so this is not the blocker. It does mean generative noise cannot invent the extra departures if the backbone's conditional distribution has already collapsed. That matches the project's own preflight finding that noise only removes rises.
- The 2610.16327 ablation is the cleanest evidence that deterministic regression specifically damages shape and kinematic distributions in bubbly flow. It is consistent with the measured "fewer, larger, merged bubbles" (median area 85 vs 44 cells).
- Any generative fix must be scored with event metrics plus over-production checks (Twall 85 overshoot, frozen ratio). Generative models can mis-weight state frequencies (G-MPCF) or be over-dispersed (Legasa, in the prior report).

### Gaps
- No paper was found that reports event counts or waiting-time distributions for a generative PDE emulator against a deterministic one on the same data. Event rates appear only in climate and toy systems, and mostly at abstract level.
- The Well's probabilistic baselines were not checked for event metrics. The Well paper itself was not opened.
- DYffusion, GenCast and PDE-Refiner were not re-read here. The prior report covers GenCast and PDE-Refiner, and no event-rate claim for DYffusion was found.

## Q2. Can a pretrained deterministic emulator be fine-tuned into a generative one, and at what compute?

### Takeaway
Yes. The best-supported recipe is "probabilistic retrofitting" (Polymathic/Cambridge, Mar 2026). It injects a low-dimensional noise vector through AdaLN modulation in every (or every other) transformer block, unfreezes the backbone at a low learning rate, and trains with fair CRPS on ensembles of 3–4 members for about 50 epochs. In the same paper, diffusion retrofitting "struggled to leverage" the pretrained weights. This differs from everything the project tried: a frozen backbone with a residual head, input or wall noise, and RL. It also fits Bubbleformer, an axial ViT that already uses FiLM.

### Cited Findings
- Retrofitting method: a global noise ε~N(0,I) goes through an MLP into AdaLN scale, shift and gate parameters in transformer blocks. The backbone is initialized from the deterministic checkpoint. Learning rates differ: low for the backbone, high for the noise branch. Noise layers are initialized small (×1e-2). The loss is fair CRPS — [Diaconu, Cranmer, Turner, Marwah, Mukhopadhyay, "Probabilistic Retrofitting of Learned Simulators", arXiv 2603.01949](https://www.alphaxiv.org/abs/2603.01949)
- Results: 20–54% lower rollout CRPS across Walrus (axial transformer, pixel space), Lola (latent) and Poseidon backbones. VRMSE of the ensemble mean improved by up to about 30% (e.g., Walrus 29.6% on Euler, 21.5% on Rayleigh-Bénard). On a 640M HalfWalrus foundation model, CRPS improved up to 40% and VRMSE up to 15% vs continued deterministic fine-tuning. Datasets are from The Well — [arXiv 2603.01949](https://www.alphaxiv.org/abs/2603.01949)
- Ablations: the learning rate is the most critical hyperparameter. Training-ensemble size beyond about 3–4 gives diminishing returns. Gains plateau after about 50 epochs. Injecting into every other layer is competitive. Models with temporal history (Walrus, Lola) were more robust, while single-frame Poseidon became over-dispersed — [arXiv 2603.01949](https://www.alphaxiv.org/abs/2603.01949)
- Against diffusion: with Lola, CRPS retrofitting matched or beat a compute-matched diffusion baseline, and diffusion needed 48× more forward passes. Diffusion "struggled to leverage" pretrained initialization and often did no better than training from scratch — [arXiv 2603.01949](https://www.alphaxiv.org/abs/2603.01949)
- Caveat: the evaluation covers VRMSE, CRPS and spread-skill only. No event or intermittency statistics are reported — [arXiv 2603.01949](https://www.alphaxiv.org/abs/2603.01949)
- Residual generative heads on a deterministic base are standard in weather and climate downscaling, e.g., CorrDiff's "residual corrective diffusion" ([arXiv 2309.15214](https://www.alphaxiv.org/abs/2309.15214)) and HiRO-ACEv2's diffusion residual added to a deterministic base ([arXiv 2610.17693](https://www.alphaxiv.org/abs/2610.17693)). ArchesWeatherGen pairs a deterministic and a generative model ([arXiv 2412.12971](https://www.alphaxiv.org/abs/2412.12971)). Its exact residual formulation was not re-read here.
- ReAl (in the prior reports) is the PDE version of the frozen-backbone CFM residual refiner, about 5M parameters — [arXiv 2610.20369](https://www.alphaxiv.org/abs/2610.20369)
- Baseline compute for the model to be retrofitted: Bubbleformer-S has 29.5M parameters. It was trained 250 epochs, batch 4 per GPU, on 4×A30 for about 48 h. Bubbleformer-L has 115.8M parameters and trained on 2×A100 for about 60 h. History window 5, forecast window 5 (temporal bundling), 16×16 spatiotemporal patches. Native pool-boiling grid 512×512 — [Bubbleformer, arXiv 2507.21244](https://arxiv.org/html/2507.21244v1)

### Inferences
- The project's frozen-backbone flow-matching residual head (3.9M) is the ReAl/CorrDiff design. The retrofitting paper's result explains its failure: a generative head on frozen deterministic features cannot change the representation, and the project's own coverage data place the deficit in that representation.
- Mapping to Bubbleformer: its FiLM layers already modulate blocks with 9 fluid parameters. Add a noise embedding (dim 16–32) to the FiLM/AdaLN input in every other axial block. Unfreeze the backbone at about 0.1× the original LR, train with fair CRPS on M=4 members, and run about 50 epochs.
- Compute estimate (inference, not measured): the original S training was about 192 A30-GPU-h, roughly 80–100 A100-h at about 0.4–0.5× A100 throughput. Fifty epochs is 20% of 250 epochs. M=4 members multiply forward and backward cost by up to about 4×, but the batch can shrink, so call it roughly 2–4× per sample. That gives about 15–40 A100-h at 512×512. At 128×128 (16× fewer tokens) it would be well under 10 A100-h. That fits the 20–60 GPU-h budget, including 2–3 seeds.
- Inference cost: CRPS models produce one member per forward pass, so N rollouts cost N× Bubbleformer-S. A diffusion head with R denoising steps costs R× per step. In ACDM, R=20 was about 20× slower than a U-Net (see Q5).
- Expected effect on rises is uncertain. CRPS rewards spread at each pixel. Whether that turns into more seed or lift-off events, rather than noisier interfaces, is untested anywhere.

### Gaps
- No published retrofitting on multiphase or boiling data, and no published retrofit that measures event rates.
- No consistency-model or stochastic-interpolant fine-tune of a pretrained PDE emulator was found with event metrics. Xaurora (stochastic interpolants from a foundation-model prior, [arXiv 2610.06509](https://www.alphaxiv.org/abs/2610.06509)) was seen only in a search listing.
- The A30-to-A100 conversion is an assumption.

## Q3. Can nucleation be given to the emulator (site maps, timing, stochastic nucleation process, hybrid seeding)? Does BubbleML 2.0 include the metadata?

### Takeaway
Yes, the metadata exists and is easy to use. BubbleML 2.0's per-simulation JSON includes, per heater, `nuc_sites_x_k`, `nuc_sites_y_k`, `nuc_seed_radii_k`, `nucWaitTime` and `nucTemp`. Bubbleformer feeds only the scalar `nucWaitTime` and `wallTemp` into FiLM, never the site positions. The original BubbleML repo also ships a renucleation routine (Halton sites, a 4-cell liquid check, seed SDF insertion). A rule-based "hybrid seeder" can therefore be applied to emulator rollouts with no training. No boiling ML paper was found that conditions on site maps or uses a point-process seeder.

### Cited Findings
- The BubbleML 2.0 Croissant schema lists, per heater k: `nuc_seed_radii_k`, `nuc_sites_x_k`, `nuc_sites_y_k` (arrays) and `heater_k/nucWaitTime`, `heater_k/nucTemp`, `wallTemp`, `advAngle`, `rcdAngle`, `velContact`, `tblThickness` — [bubbleformer repo, bubbleml2_croissant.json](https://github.com/HPCForge/bubbleformer)
- Bubbleformer's `BubbleForecast` dataset returns FiLM parameters `[inv_reynolds, cpgas, mugas, rhogas, thcogas, stefan, prandtl, heater.nucWaitTime, heater.wallTemp]`. It does not use site coordinates. The paper lists the same nine descriptors — [bubbleformer/data/dataset.py](https://github.com/HPCForge/bubbleformer); [Bubbleformer paper](https://arxiv.org/html/2507.21244v1)
- The BubbleML repo's `sciml/op_lib/nucleation.py` provides three functions. `heater_init` places sites by Halton sequence (seed=1). `dfun_init` inserts seeds of radius 0.1 at height r·cos(π/4). `tag_renucleation` flags a site when the mean of the 4 surrounding dfun cells is <0 (liquid) and `curr_iter % (nuc_wait_time*10) == 0`. `renucleate` takes the max of the current dfun and the seed SDF. Native grid spacing is `DX = 0.03125` — [HPCForge/BubbleML, nucleation.py](https://github.com/HPCForge/BubbleML)
- Bubbleformer describes Flash-X nucleation as algorithmic and non-differentiable reinitialization at heater sites after a wait time. It reports that UNet and FNO "do not learn to nucleate new bubbles" in rollouts while Bubbleformer does. Wait times are 0.4 (FC-72) and 0.6 (R515B) simulation time units in the single-bubble study. Future work names "extending neural operators to handle nucleation discontinuities" — [Bubbleformer](https://arxiv.org/html/2507.21244v1)
- Prior BubbleML models needed "future bubble positions" (φ_next) as input, making them "fundamentally unsuitable for forecasting" — [Bubbleformer](https://arxiv.org/html/2507.21244v1)
- The NUCLEUS-MoE dataset (Opteon 2P50, released as a BubbleML 2.0 extension on Hugging Face) assumes "nucleation site density ... increase[s] linearly with increasing heater temperature" — [NUCLEUS-MoE, arXiv 2605.27722](https://www.alphaxiv.org/abs/2605.27722)
- NUCLEUS-MoE found that "using relatively small time intervals Δt significantly improved results. Bubble nucleation occurs on relatively small timescales, so the model attempting to 'skip' too many timesteps makes it challenging to learn nucleation" — [arXiv 2605.27722](https://www.alphaxiv.org/abs/2605.27722)

### Inferences
- The prior report's "verify the site count per Twall" item can now be settled directly. Read `len(nuc_sites_x_1)` from the Twall 97 and 107 JSONs.
- Seed size vs grid (needs checking): seed radius 0.1 l_c is 3.2 native cells at DX=0.03125. If the project's 128×128 grid is a 4× downsample of 512×512, a fresh seed is about 0.8 cells in radius. Nearest-neighbor downsampling (the Bubbleformer loader uses `mode="nearest"`) may then drop seeds from training targets entirely, or keep them only intermittently. If so, the emulator never sees clean nucleation events at 128×128. That would be a resolution artifact, not a model failure, and a strong reason to try explicit seeding or site-map conditioning.
- Three ways to use nucleation, in increasing cost:
  1. Hybrid rule seeder, no training. After each emulator step, keep a per-site timer that starts when the 4-cell mean dfun at a site turns liquid. After nucWaitTime, insert a seed SDF (and optionally set local temperature to the saturation or wall value) into the predicted dfun. This replicates the solver's own sub-grid model, so it does not "cheat" relative to Flash-X. Note that `nucleation.py` uses a global clock (`curr_iter % interval`), not a per-site timer. A per-site timer is closer to the Flash-X description in Bubbleformer App. B.4.
  2. Site-map conditioning, which needs fine-tuning. Add input channels: a binary heater-site mask, and optionally a "time since site cleared" channel. Fine-tune S on these at low LR. This gives the backbone the information the solver uses, without a hand rule at inference time.
  3. Stochastic point-process seeder: fit per-site inter-nucleation intervals from simulation and sample seeds from a renewal process. Flash-X nucleation is rule-based and deterministic given the state, so this adds randomness the solver does not have. Use it only if per-site intervals look irregular.
- Bubbleformer predicts 5-frame bundles. Together with the NUCLEUS-MoE Δt finding, this suggests one more cheap ablation: roll out with shorter bundles if a k=1 checkpoint exists, or fine-tune for k=1–2. That is a hypothesis, not a tested claim for Bubbleformer.

### Gaps
- Whether Flash-X also gates renucleation on `nucTemp` (a wall-temperature threshold), and the exact per-site timer semantics. Check in the Flash-X par files or the lab-notebooks capsule ([Outflow-Forcing-BubbleML](https://github.com/Lab-Notebooks/Outflow-Forcing-BubbleML)), which were not opened here.
- The actual domain size and DX of the Twall 97/107 files at 128×128. The prior report flags 11.68 mm vs 8.4 mm. Read `x_min`/`x_max` from the JSON.
- No published boiling emulator conditioned on site maps or with a hybrid seeder was found.

## Q4. How do other boiling and multiphase ML emulators handle departure?

### Takeaway
None handles departure explicitly or measures it. NUCLEUS-MoE (same group, KDD 2026) is the strongest deterministic successor. It uses neighborhood attention, mixture-of-experts, and Sussman SDF reinitialization at test time, and it evaluates with field-distribution distances (EMD) only. Generative multiphase work exists for reconstruction and for Lagrangian bubble swarms, not for nucleating boiling.

### Cited Findings
- NUCLEUS-MoE: a neighborhood-attention transformer with MoE layers and FiLM for fluid parameters. It applies a Sussman SDF reinitialization after each inference step. Max error with reinitialization beat every Eikonal-loss weight tested, and w≥1 was "catastrophically" bad. Training used random flips plus "additive zero-mean Gaussian noise with randomly sampled magnitude". It was trained on one A30 for up to 40 epochs at batch size 4. Evaluation uses EMD on temperature and velocity distributions, which the authors say "capture nucleation activity and vapor removal rates". Global (ViT-style) attention is criticized for wasting capacity on distant regions. Code: therml-ai/NUCLEUS. (May 2026, KDD '26) — [arXiv 2605.27722](https://www.alphaxiv.org/abs/2605.27722)
- HB-ARFM (UC Irvine, May 2026): flow matching for inverse boiling reconstruction from partial observations, on BubbleML (amplitude drift is covered in the prior report) — [arXiv 2606.00349](https://www.alphaxiv.org/abs/2606.00349)
- Latent diffusion maps phase-indicator maps to temperature fields on BubbleML flow boiling (Jan 2025, KAERI/POSTECH). This is a field-inference task, not forecasting — [arXiv 2501.16510](https://www.alphaxiv.org/abs/2501.16510)
- Bubble2Heat (UC Irvine, May 2025): physics-encoded generative AI from optical bubble images to thermal fields — [arXiv 2505.00823](https://www.alphaxiv.org/abs/2505.00823)
- A flow-matching bubble-swarm surrogate on spherical harmonics (Oct 2026) is Lagrangian, with no nucleation or detachment. Training took 2–8 h on one V100/RTX 3080 — [arXiv 2610.16327](https://www.alphaxiv.org/abs/2610.16327)
- Multiphase-Diff (Aug 2026) does physics-constrained diffusion for sharp-interface, high-contrast multiphase fields. It was seen in a search listing only — [arXiv 2608.13669](https://www.alphaxiv.org/abs/2608.13669)
- Guided diffusion reconstructs bubbly flows from gappy data (Jun 2026, TIFR). Search listing only — [arXiv 2606.29843](https://www.alphaxiv.org/abs/2606.29843)
- Benchmarks: MPFBench (lattice-Boltzmann droplets and rising bubbles, [arXiv 2502.07080](https://www.alphaxiv.org/abs/2502.07080)) and Neptuna (compressible multiphase, [arXiv 2607.22280](https://www.alphaxiv.org/abs/2607.22280)), plus a 2026 review of two-phase heat-transfer ML datasets ([arXiv 2605.23037](https://www.alphaxiv.org/abs/2605.23037)). None of these were opened.
- A physics paper on collective nucleation reports that bubble interactions govern "whether sites activate reproducibly, persist" (Jun 2026, abstract) — [arXiv 2606.14567](https://www.alphaxiv.org/abs/2606.14567)

### Inferences
- NUCLEUS-MoE's Sussman reinitialization is already Bet 2 in the RL audit, so it is not new. New here: NUCLEUS uses local (neighborhood) attention, versus Bubbleformer's axial attention, which the RL audit describes as low-pass on interfaces. Its authors also argue that small Δt helps nucleation. Both are architecture changes, so they mean retraining rather than a fix layered on S.
- If the NUCLEUS-MoE checkpoint is public (therml-ai/NUCLEUS), running the project's rising-bubble audit on it is a near-free comparison: is the deficit specific to Bubbleformer or shared by the family?

### Gaps
- No boiling or multiphase emulator was found that reports departure frequency, site activity or rising-bubble counts. Level-set and phase-field learned models were not covered beyond the PINO level-set advection listing ([arXiv 2609.38195](https://www.alphaxiv.org/abs/2609.38195)).
- Whether a NUCLEUS-MoE checkpoint is released was not verified.

## Q5. Compute for a 128×128 generative emulator, inference cost for many rollouts, and a concrete first experiment with kill criteria

### Takeaway
A from-scratch pixel-space diffusion emulator at 128×128 is trainable on one GPU in about 40–70 GPU-h (ACDM-scale), but inference is about 20× slower than a deterministic model. A CRPS retrofit of Bubbleformer-S is cheaper, at an estimated ≤10–40 A100-h, with no inference slowdown. The cheapest and most diagnostic step uses the nucleation metadata: a per-site seed audit, then a zero-training hybrid seeder. Run that before any generative training.

### Cited Findings
- ACDM benchmark (128×64 domains) on a single RTX A5000 (24 GB): ACDM training took 66/42/62 h (Inc/Tra/Iso) at batch 64. A 1000-step rollout took 194 s with R=20 diffusion steps and 973 s with R=100, vs 9.4 s for the U-Net and 30–93 s for PDE-Refiner R2–R8 — [ACDM benchmark, Table B.3](https://arxiv.org/abs/2309.01745)
- Latent diffusion emulation ran at about 3 s per full Euler trajectory on an A100 and beat a larger pixel-space deterministic solver. The authors recommend latent-space diffusion for cost — [Lost in Latent Space](https://arxiv.org/abs/2507.02608)
- Bubbleformer-S training cost: 4×A30, about 48 h, 250 epochs — [Bubbleformer](https://arxiv.org/html/2507.21244v1)
- CRPS retrofitting plateaus at about 50 epochs with M≈3–4 members — [arXiv 2603.01949](https://www.alphaxiv.org/abs/2603.01949)
- The flow-matching bubble-swarm surrogate trained in 2–8 h on a single consumer or V100 GPU — [arXiv 2610.16327](https://www.alphaxiv.org/abs/2610.16327)

### Inferences
Proposed sequence. These are estimates; no costs were measured here.

1. **E0, site audit (CPU, about 2–4 h).** Load `nuc_sites_x_1` for Twall 97/107. For simulation and for existing S rollouts, count three things per site: (i) seed appearances (new small vapor at a site), (ii) site-clear-to-reseed delay, (iii) seeds that reach a rising bubble. Compare per-site seed rate and seed-to-rise conversion.
   - Decision: if the rollout seed rate is below about 0.6× the simulation rate, the deficit is nucleation → E1. If the seed rate is close to the simulation but conversion is low → lift-off or merging → E2 (and Sussman reinit, from the RL audit).
   - Also report seed radius in 128-grid cells.
2. **E1, hybrid rule seeder (about 1–2 GPU-h inference, no training).** Per-site timer plus seed SDF insertion into the predicted dfun each step (adapt `nucleation.py`).
   - Metric: rising-bubble ratio (rollout rises ÷ simulation rises at height 1) over ≥8 rollouts × ≥3 start states × Twall 97 and 107, with bootstrap 95% CIs.
   - Guardrails: frozen ratio within 0.8–1.25, heat-flux W1 ≤1.5× S, Twall 85 rising ratio ≤1.5, median bubble area moving toward 44 cells.
   - Pass: ratio at Twall 97 rises from 0.30 to ≥0.6 (ideally 0.8–1.25), with guardrails held.
   - Kill: Δratio <0.15, or inserted seeds are absorbed or merged without rising (seed-to-rise conversion stays low). That would show the backbone cannot carry a seed to departure.
   - Variant E1b, if E1 passes but is "rule-dependent": fine-tune S at low LR with a site-mask input channel (about 5–20 GPU-h). Same metrics, with the seeder removed at test time.
3. **E2, CRPS retrofit of S (about 10–40 A100-h, 2 seeds).** Noise into FiLM/AdaLN in every other block, backbone LR about 0.1×, fair CRPS with M=4, about 50 epochs. Seeder off.
   - Metrics as in E1, plus spread-skill ratio and per-site waiting-time CV (collapse check).
   - Kill: rising ratio at Twall 97 <0.5 for both seeds after 50 epochs, or frozen ratio or Twall 85 overshoot out of band. Mid-run check at 15 epochs: if the ratio has not moved by ≥0.1, stop.
4. **E3, only with leftover budget: train from scratch.** Use a pixel- or latent-space conditional flow-matching emulator (ACDM-like, 128×128, about 40–70 single-GPU hours). Inference at R=10–20 steps is about 10–20× S per rollout, so 50 rollouts × 1000 frames is likely tens of GPU-h. Lowest prior of success per GPU-hour, given the retrofitting paper's finding that diffusion does not reuse pretrained weights.

### Gaps
- No timing for Bubbleformer-S inference per step at 128×128 was found, so rollout costs above are relative, not absolute.
- No published kill-criterion precedent exists for event-rate fixes in PDE emulators. The thresholds above are project-specific proposals built on the RL audit's guardrail bands.
