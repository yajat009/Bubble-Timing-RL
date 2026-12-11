# Training-objective fixes to the Bubbleformer base model (S) for missing bubble rises

Scope: changes to how the base model is trained or fine-tuned (losses, unrolled training, data reweighting). Inference-time knobs, RL heads and SMC are covered in the prior reports and are not repeated here. Dates are flagged; most 2026 items are arXiv preprints read through alphaXiv full text (not peer-reviewed unless a venue is named). "Rising ratio" = emulator rising-bubble crossings / simulation crossings (the project's trusted metric).

Relation to prior reports (read first):
- "Bubble departure timing methods" already listed pushforward / training-noise fine-tune (baseline 4), DySLIM, Jiang et al. OT, and a soft-count differentiable loss as P3 ideas, and cited the ACDM benchmark claim that "unrolled training kept vortex shedding alive". **These notes add direct event-frequency numbers for unrolled training (2610.06952), and they partly disagree**: in the only controlled event-count study found, pushforward fine-tuning reduced but did not remove an event deficit (-60% to -44%), and PDE-Refiner found pushforward gave zero gain on KS. Unrolled training should be expected to give a partial fix at best.
- "RL audit" concluded the deficit sits in the backbone (fewer, larger, merged bubbles; median area 85 vs 44 cells; rising wait 55 vs 15 frames). These notes agree and add the training-side reason: Bubbleformer was trained with pure teacher forcing on a one-step relative-L2 loss with no noise or unrolling (checked in the code), so a backbone fine-tune is the untried lever.
- New here: Bubbleformer's exact training budget (about 192 A30-GPU-hours for S), the checkpoint location, the fact that NUCLEUS-MoE (same lab) found Eikonal-loss weights of 1 or more catastrophic, and the Walrus finding that an MPP model "learns to stop predicting bubbles to minimize loss" on BubbleML. That last finding is direct boiling evidence that pointwise losses reward quiet rollouts.

## Q0. What is known about Bubbleformer itself (loss, cost, checkpoints, sizes, failure modes, follow-ups)?

### Takeaway
Bubbleformer-S (29.5M parameters) was trained for 250 epochs × 1,000 iterations with Lion, using a one-step, 5-frame-bundled relative-L2 loss and pure teacher forcing. Training took about 48 h on 4 A30 GPUs (about 192 A30-GPU-h). Checkpoints are public on Hugging Face. The authors report nucleation and OOD-superheat timing as weak points. No follow-up work fine-tunes it for event rates.

### Cited Findings
- Training task: given k = 5 past frames of [φ (SDF), T, u], predict the next 5 frames "in a bundled fashion"; loss is the sum of per-field relative L2 norms; S = 29M and L = 115M parameters; k = 5; 250 epochs; Lion optimizer; warm-up cosine schedule — [Bubbleformer, arXiv 2507.21244 §6.1](https://www.alphaxiv.org/abs/2507.21244)
- Table 4: S has embed 384, MLP 1536, 6 heads, 12 blocks, patch 16, 29.5M params; L has embed 768, 12 heads, 115.8M params — [Bubbleformer App. C.1](https://www.alphaxiv.org/abs/2507.21244)
- "Each model is trained in a supervised manner using teacher forcing and temporal bundling. The model inputs are always the simulation ground truths." No data normalization ("a valid signed distance field is essential to learn renucleation"). No data augmentation — [Bubbleformer App. C.1–C.2](https://www.alphaxiv.org/abs/2507.21244)
- Hardware: S trained with DDP on 4 NVIDIA A30 and L on 2 A100. 250 epochs at per-GPU batch 4 took "around 48 hours for the S models and 60 hours for the L models". Hyperparameters: 1,000 iterations per epoch, Lion lr 5e-4, weight decay 0.1, 1,000 warm-up steps, cosine to 1e-6, history 5, forecast window 5 — [Bubbleformer App. C.1–C.2, Table 5](https://www.alphaxiv.org/abs/2507.21244)
- Code confirms a single forward pass per batch: `pred = self.model(inp); loss = self.criterion(pred, tgt)` with `LpLoss(d=2, p=2, reduce_dims=[0,1,2], reductions=["mean","mean","sum"])` (relative L2 per 2D field, summed over fields). An `eikonal_loss` function exists in `utils/losses.py` but is not used in `ForecastModule.training_step`. There is no pushforward, unroll or noise — [HPCForge/bubbleformer modules.py and utils/losses.py](https://github.com/HPCForge/bubbleformer)
- Checkpoints: "All models are hosted here on Hugging Face" (hpcforge/Bubbleformer); repo is MIT-licensed; NeurIPS 2025 spotlight — [bubbleformer model-zoo/README.md](https://github.com/HPCForge/bubbleformer/tree/main/model-zoo); [README](https://github.com/HPCForge/bubbleformer)
- Authors' own failure modes. Single-bubble OOD superheats are "significantly worse … a potential failure mode". For FC-72 the model "fails" to capture the decreasing bubble growth time with superheat, and vapor volume loses correlation in the second half of the rollout. Neural operators "struggle to capture the sharp discontinuities associated with nucleation events". Attention acts as a low-pass filter, which motivated the frequency scaling — [Bubbleformer App. C.3, §4.1, §7](https://www.alphaxiv.org/abs/2507.21244)
- FiLM conditions on 9 parameters, including heater temperature and nucleation wait time. The model is therefore told Twall explicitly — [Bubbleformer §4.1](https://www.alphaxiv.org/abs/2507.21244)
- Follow-up from the same lab (NUCLEUS-MoE, KDD 2026, arXiv 2605.27722, May 2026). It trains with relative **L1** loss, random horizontal flips and **additive Gaussian noise of random magnitude "to improve robustness during autoregressive inference"**. It applies Sussman SDF reinitialization at test time, on one A30 for up to 40 epochs. Bubbleformer "exhibit[s] catastrophic failures when trained on the unified dataset". Few-shot fine-tuning (5 epochs, lr 1e-5) "only takes minutes" — [NUCLEUS-MoE §3.4, §4.2, §4.4](https://www.alphaxiv.org/abs/2605.27722)
- NUCLEUS-MoE Eikonal-loss ablation: an Eikonal weight of w = 0.1 matched Sussman reinit on mean SDF error (0.062 vs 0.049 at OP2P50 93 °C), but w ≥ 1 was catastrophic (mean error 0.81–1.19) and max error was always worse than reinit — [NUCLEUS-MoE App. B, Table 7](https://www.alphaxiv.org/abs/2605.27722)
- Walrus (Polymathic, ICML 2026) fine-tuned foundation models on BubbleML 2.0 PoolBoilSubcool. "MPP-AViT-L eventually surpasses WALRUS [in VRMSE] though qualitatively speaking, the MPP model appears to learn to stop predicting bubbles to minimize loss." Walrus "continues to generate bubbles over time rather than converging to a smooth mean state". Each model was fine-tuned with 500K samples — [Walrus, arXiv 2511.15684 §5.1, App. F.2.2](https://www.alphaxiv.org/abs/2511.15684)

### Inferences
- One full S retrain costs about 192 A30-GPU-h. A30 dense FP16/BF16 tensor throughput is roughly half of A100 (spec-sheet ratio, not measured here), so this is about 100 A100-h or about 35–50 H100-h. A 20–60 A100-h budget is roughly 20–60% of the original training. A fine-tune of a few percent to about 15% of the original steps is affordable even with 2–4× per-step overhead from unrolling. The original run trained on the full 512×512 data. At the project's 128×128 grid, per-step cost should be much lower, so these figures are an upper bound.
- The loss normalizes each field by its whole-field L2 norm. A neck pinch-off or a small seed changes φ only near the wall or the neck, so it moves the loss very little. Liquid-side SDF changes over a seed's Voronoi region, so seeds are seen somewhat, but neck width is nearly invisible. This is a mechanistic reason why one-step relative L2 under-weights departures. It is an inference: no ablation of it was found.
- The Walrus/MPP observation is the closest published evidence that VRMSE-type training on BubbleML rewards emulators that stop making bubbles. This is the same direction as the project's deficit.
- No paper found fine-tunes Bubbleformer, or any BubbleML emulator, with event, departure or timing objectives. The gap is real as of Dec 2026.

### Gaps
- Exact GPU-h for fine-tuning S at 128×128 on HPC3. Measure it: time 200 steps of one-step training and 200 steps of a K-step pushforward.
- Whether the HF checkpoint used by the project is the subcooled FC-72 S model trained with Twall 97/107 held out. Check the data config `poolboiling_subcooled.yaml` split.
- No public training logs or val-loss curves were found to show whether S was under-trained (that would favor "just train longer" as a control arm).

## Q1. For each training-objective method, what evidence shows it restores intermittent or event statistics (not only MSE)?

### Takeaway
Direct evidence on event counts exists only for unrolled/pushforward training and for statistics-matching regularizers. It comes from one controlled Kolmogorov-flow study (Oct–Nov 2026 preprint). That study shows partial recovery of an event deficit (-60% to -44%) and frequent over-correction (+17% to +61%) by other objectives. It also shows that matching the aggregate rate can hide large per-condition errors. Oversampling event windows raises event frequency only partially and costs calibration. Spectral, adversarial and OT losses improve histograms, spectra and Lyapunov exponents, but none reports discrete event counts.

### Cited Findings

**Unrolled / pushforward / multi-step**
- Controlled study on 2D Kolmogorov flow, with events defined as same-sign vortex regions with |ω| ≥ 10 covering ≥0.5% of the domain. Event-frequency bias relative to DNS: U-Net H4 one-step **−60.36%**; **U-Net H4 K8 (8-step pushforward fine-tuned from the H4 checkpoint, 7 no-grad steps then gradient on the 8th) −44.33%** (excess 17.06, deficit 61.39); U-Net H4 P4 (direct 4-step output bundle) **+60.83%**; AFNO H4 −6.93% vs AFNO H4 K2 (2-step full unroll) −16.51%; DySLIM H1 K10 (MMD + pushforward curriculum) +17.16%; PDE-Refiner +0.44% bias but 36.74% excess and 36.30% deficit — [Li et al., "Do Neural PDE Solvers Learn the Right Dynamics?", arXiv 2610.06952 (Oct/Nov 2026), Table 1, Table 3](https://www.alphaxiv.org/abs/2610.06952)
- Same study: "matching overall event frequencies can conceal failures to predict persistent extreme events". In a branch-separation case, "10/11 configurations miss the persistent event group entirely". On rollout training: "states displaced by earlier prediction errors are trained toward the original reference trajectory, whose continuation may differ from their own" — [arXiv 2610.06952 §5, §6](https://www.alphaxiv.org/abs/2610.06952)
- Same study: training with input noise (denoising, as in DPOT) "lowers the rollout prediction error but overly compresses the ensemble relative to the DNS reference". "Ensemble contraction is a widespread phenomenon" across solvers — [arXiv 2610.06952 §3, Fig. 3](https://www.alphaxiv.org/abs/2610.06952)
- PDE-Refiner (NeurIPS 2023), on KS: pushforward high-correlation time was 75.4 ± 1.1 s vs 75.4 ± 1.1 s for the one-step baseline, so "does not improve performance in our setting, confirming previous results". Reason given: "no gradients are backpropagated through the predicted input", so it "cannot learn to include the low-amplitude information". Sobolev-norm losses made rollouts worse (71.4, 66.9, 8.7 s for k = 0, 1, 2) — [Lippe et al., arXiv 2308.05732 §4.1, Table 4](https://www.alphaxiv.org/abs/2308.05732)
- GraphCast: increasing autoregressive steps in the MSE loss "improves GraphCast performance at longer lead time and encourages it to express its uncertainty by predicting spatially smoothed outputs, leading to blurrier forecasts". Power at short-to-mid wavelengths falls further with lead time — [Lam et al., GraphCast, arXiv 2212.12794, main text and Supp. 7.4.4, 7.5.3](https://www.alphaxiv.org/abs/2212.12794)
- HERO (Jul 2026 preprint) compares one-step, pushforward (PF), PDE-Refiner and recurrent training on 9 PDEs. FNO-PF lowers 100-step nRMSE on most of them (e.g. 2D decaying NS 13.63 → 6.27), but it "delays the onset of degradation … but retains a similar long-horizon growth trend". Only field-error and stable-step metrics are reported; there are no event statistics — [HERO, arXiv 2607.29135, Tables 9–10](https://www.alphaxiv.org/abs/2607.29135)

**Statistics-matching / adversarial / spectral losses**
- Adversarial OT regularization (ICML 2026) uses one-step MSE plus a Sinkhorn or WGAN-style OT term on learned summary statistics. It is trained with teacher forcing, "warm-start pretraining on the MSE objective, and subsequent activation of the OT term". On Kolmogorov flow (clean), L1 histogram error fell 0.266 → 0.178 (Sinkhorn) / 0.190 (WGAN), and spectral distance 0.205 → 0.129. One-step RMSE rose slightly (0.202 → 0.221). The L96 leading Lyapunov exponent went from 1.615 (MSE) to 2.336 (WGAN; truth 2.334). Fixed handcrafted OT statistics did less well on spectra — [Melo, Santiago, Lu, arXiv 2604.21097, Tables 2–3, App. D](https://www.alphaxiv.org/abs/2604.21097)
- DySLIM (ICML 2024) is invariant-measure MMD regularization with a pushforward curriculum. It is cited in the prior report. In the 2610.06952 event test it over-produced events (+17%) — [arXiv 2610.06952 Table 1](https://www.alphaxiv.org/abs/2610.06952)
- Weather/fluids: the MSE-trained MPP model on BubbleML "learn[s] to stop predicting bubbles to minimize loss" — [Walrus App. F.2.2](https://www.alphaxiv.org/abs/2511.15684)

**Data reweighting / importance sampling toward events**
- Wet-biased (importance-sampled) training of a diffusion nowcasting model "forecasts more rain than its uniformly trained counterpart, yet remains far from calibrated". Frequency bias at 38 dBZ on the deployment-consistent test set: **0.687 (IS-trained) vs 0.606 (uniform)**, so both under-predict strong rain. At 10 dBZ: 1.541 vs 1.379, so IS training amplifies light-rain over-prediction. "Wet-biased training is thus a trade-off: better skill for rain at a modest cost in calibration". Evaluating on an event-selected test set flips the calibration diagnosis (mean-rank bias −0.065 vs +0.260) and "rewards the wetter model" — [Metzl et al., arXiv 2610.26486 (Oct/Nov 2026), Table 1, §4](https://www.alphaxiv.org/abs/2610.26486)
- Same paper: an ideal generative model trained on target-selected data learns p_train(y|x) ∝ a(y)·p(y|x). The tilt is exact and invertible by inverse-probability weighting (IPW) if acceptance probabilities are known and nonzero — [arXiv 2610.26486 §2b](https://www.alphaxiv.org/abs/2610.26486)
- NUCLEUS-MoE uses vertical-velocity distribution tails (fast-rising bubbles) as an evaluation statistic. MLP baselines "underestimat[e] tails associated with bubble-induced mixing" — [NUCLEUS-MoE §4.3](https://www.alphaxiv.org/abs/2605.27722)

**Interface / SDF losses**
- Eikonal loss on the SDF: workable only at small weight (w = 0.1); w ≥ 1 is catastrophic. Test-time Sussman reinit beats it on max error — [NUCLEUS-MoE App. B](https://www.alphaxiv.org/abs/2605.27722). No study found links any SDF/interface loss to bubble departure counts.

### Inferences
- Unrolled training is the only method with a measured, partial recovery of an event deficit. In 2610.06952 the closest analogue to the project (a fine-tune of a one-step H4 checkpoint with an 8-step pushforward) moved bias from −60% to −44%, about a quarter of the deficit. Applied naively, the same 1.0-to-0.3 gap would land near 0.4–0.5, not 1.0. This is an analogy across systems, not a prediction.
- Unrolled MSE pulls in two directions. It fixes exposure bias, which should help: in the project's rollouts, the drift into "fewer, larger, merged bubbles" is a model-induced state never seen in training. But in chaotic systems it also rewards blurring toward the conditional mean (GraphCast), which suppresses discrete events. The 2610.06952 critique applies directly: once a bubble pinches off one frame early in the rollout, the K-step target still describes the original trajectory. Expect the gain to depend on short unroll length (2–4 bundles, 10–20 frames, well within the decorrelation time). Long unrolls may smooth.
- Direct multi-step bundling (P4) overshot events by +61%, and the project's noisy methods overshot at Twall 85. Any fix must be checked for over-production at training Twalls, not only for recovery at 97/107.
- Oversampling departure windows should shift the model toward more departures, but only partially: the nowcasting model's tilt was well below the theoretical one. It will likely add spurious small events (the light-rain analogue), and every evaluation must use uniform-time rollouts, never event-selected windows.
- A learned-summary OT/adversarial term on short rollout windows is the most principled event-agnostic option. It avoids a hand-built differentiable departure detector, which the prior report flagged as a hacking surface. But it has no event-count evidence and adds a critic to train.

### Gaps
- No paper found reports discrete event counts or waiting times before and after unrolled training on a multiphase or boiling emulator.
- ExtremeCast/Exloss and similar asymmetric "extreme" losses for weather: the paper could not be retrieved in this session (wrong arXiv ID tried), so its numbers are not reported.
- "Extreme Event Aware (η-) Learning" (MIT, arXiv 2510.19161) and "Weighted Score-Oriented Losses for Temporally Localized Event Prediction" (arXiv 2606.23145) were found in search but not read.
- No source tested focal-type or interface-cell-weighted losses for departure counts. Turbulence-burst reweighting papers were not found in this pass.

## Q2. What fine-tuning compute does each method need for S, and does it fit in 20–60 A100/H100 GPU-h?

### Takeaway
Yes, for pushforward fine-tuning, oversampling and loss reweighting. Each is a few percent to about 15% of the original about-100-A100-h training. Adversarial OT fits if the critic is small. Full backprop through long rollouts, or a full retrain, does not fit comfortably once evaluation (many chaotic rollouts) is counted. Evaluation, not training, is likely the binding cost.

### Cited Findings
- Original S budget: 250 × 1,000 iterations at 4 GPUs × batch 4, about 48 h on 4 A30 — [Bubbleformer App. C](https://www.alphaxiv.org/abs/2507.21244)
- GraphCast's rollout curriculum was 11,000 updates (2→12 steps, +1 per 1,000) at lr 3e-7, after 300,000 one-step updates. That is about 3.5% of updates, but with up to 12× forward/backward cost per update — [GraphCast Supp. 4.5](https://www.alphaxiv.org/abs/2212.12794)
- In 2610.06952 the pushforward variant (K8) started from the one-step checkpoint and "advances seven updates without gradients before differentiating the eighth-step loss" — [arXiv 2610.06952 App. D](https://www.alphaxiv.org/abs/2610.06952)
- HERO measured training throughput: pushforward is about 6% slower per optimization step than one-step training in their FNO setup (HERO is 4.4% below PF and 10.1% below one-step). This is a small-model figure — [HERO App. C.4](https://www.alphaxiv.org/abs/2607.29135)
- NUCLEUS-MoE fine-tuning to a new fluid: 5 epochs at lr 1e-5, "only takes minutes" — [NUCLEUS-MoE §4.4](https://www.alphaxiv.org/abs/2605.27722)
- Project measurement (from the prior report): one 1,000-frame S rollout is about 0.125 GPU-h on HPC3 free-gpu, and E = 4 rollouts × 2 Twall is about 1 GPU-h — [RL audit report, local file](prior_research/rl_audit_for_bubble_timing.md)

### Inferences
Estimates, not measurements, for S on 128×128:
| Method | Per-step cost vs one-step | Plausible fine-tune | Est. A100-h | Fits? |
|---|---|---|---|---|
| Continue one-step training (control) | 1× | 10–20k steps, batch 16 | 4–8 | yes |
| Pushforward, K = 2–4 bundles (10–20 frames), grad on last only | ≈1 + (K−1)/3 | 10–20k steps | 6–16 | yes |
| Full BPTT unroll K = 2–3 bundles | ≈K× plus memory (checkpointing) | 10k steps | 10–25 | yes, tight on memory |
| Departure-window oversampling ×4 (sampler change only) | 1× (with PF ≈ PF cost) | same as above | +0 | yes |
| Near-wall / interface-weighted loss term | ≈1× | same | +0 | yes |
| Adversarial OT on 10–20-frame windows (small CNN critic) | ≈1.5–3× of PF | 10–20k steps | 15–40 | probably |
| Full retrain from scratch with new loss | — | 250k steps | ~100 (A30-equiv 192) | no |
- Evaluation dominates. Rollouts are chaotic (1e-4 perturbations spread counts widely), so each arm needs at least about 8 rollouts × 2 held-out Twall plus 2 training Twall, at about 0.125 GPU-h each, or about 2 GPU-h per arm per seed. Three seeds for 4 arms is about 24 GPU-h of evaluation alone. Training plus evaluation for a 4-arm pilot fits in about 40–60 GPU-h. A confirmation run with 3 training seeds per arm pushes toward the top of the range.

### Gaps
- Exact per-step cost of S at 128×128 on A100/H100. Time it before committing.
- Whether bf16 is safe for S's SDF. The paper does not state precision.

## Q3. Known failure modes of each method

### Takeaway
Unrolled training: smoothing/blurring, ensemble contraction, and targets that are wrong after the rollout has diverged, so gains are partial. Direct multi-output and statistics-matching objectives can over-produce events. Reweighting: partial shift, plus spurious light events and miscalibration that event-selected evaluation hides. Interface/Eikonal losses: high sensitivity to weight. Noise/denoising training: lower RMSE through ensemble contraction.

### Cited Findings
- Rollout training targets: displaced states "are trained toward the original reference trajectory, whose continuation may differ from their own"; denoising "encourages insensitivity that may … suppress physically meaningful differences" — [arXiv 2610.06952 §6](https://www.alphaxiv.org/abs/2610.06952)
- Over-production: P4 bundling +60.83%, DySLIM +17.16%, FNO H10 K10 +14.75% to +67.69% depending on trajectory allocation — [arXiv 2610.06952 Tables 1, 10](https://www.alphaxiv.org/abs/2610.06952)
- Blurring grows with unroll horizon in MSE training — [GraphCast Supp. 7.4.4](https://www.alphaxiv.org/abs/2212.12794)
- Pushforward without gradient through the input cannot learn low-amplitude components — [PDE-Refiner §4.1](https://www.alphaxiv.org/abs/2308.05732)
- Importance-sampled training: tilt only partial, light-event over-prediction amplified, test-set selection flips the calibration verdict and selects the most aggressive tuning (frequency bias at 38 dBZ jumped from 0.69 to 6.47 when guidance was tuned on the wet-biased set) — [arXiv 2610.26486 §4](https://www.alphaxiv.org/abs/2610.26486)
- Eikonal weight ≥ 1 catastrophic — [NUCLEUS-MoE App. B](https://www.alphaxiv.org/abs/2605.27722)
- Adversarial OT: "Without structural constraints on f, the adversarial objective may become ill-posed, lose stability"; they used gradient clipping, a 10-epoch warm-up and λ = 0.2 on L63 — [arXiv 2604.21097 Remark 5.5, App. D.4](https://www.alphaxiv.org/abs/2604.21097)
- Pointwise-loss models on BubbleML can stop generating bubbles — [Walrus App. F.2.2](https://www.alphaxiv.org/abs/2511.15684)

### Inferences
- For this project, the most likely failure of a pushforward fine-tune is to stabilize the present "merged large bubble" regime rather than restore pinch-off. Unrolled MSE rewards keeping the rollout close to truth in L2, and a large merged bubble may be a lower-L2 hedge than an early pinch-off. Watch the median bubble area (sim 44 vs S 85 cells): if it does not move toward 44, the fix is not working, even if the rising ratio moves.
- Oversampling may raise rises by creating small spurious blobs. Gate on bubble area and heat-flux W1, as the RL audit already requires for SMC.
- The detector failed its labeling gate, so do not use any departure-detector output as a loss weight or sampling label. Derive event windows from the simulation's detector-free rising crossings (ground truth only) and from wall-contact changes in the true SDF. Simulation-side labels are cleaner than rollout-side ones.
- Fine-tuning can also damage the general skill that makes S stable (2,000-step rollouts in the paper). Keep a one-step anchor term and check the heat-flux histogram and vapor fraction.

### Gaps
- No evidence was found on whether unrolled training changes chaotic divergence rates (Lyapunov) for Bubbleformer-like transformers. The 2610.06952 FNO/U-Net results may not transfer to axial-attention transformers.

## Q4. Concrete first experiment, metric and kill criterion

### Takeaway
Run a 4-arm, compute-matched fine-tune of S from the public checkpoint. Arms: one-step continuation (control), short pushforward, pushforward plus departure-window oversampling, and pushforward plus oversampling plus a near-wall loss weight. Score each arm by the rising ratio over at least 8 rollouts per Twall, at held-out (97/107) and at least 2 training Twall, with paired seeds. Kill if no arm beats the control by at least 0.10 in rising ratio at held-out Twall without over-producing at training Twall.

### Cited Findings
- Recipe precedents: start from the one-step checkpoint and add pushforward with no-grad steps — [arXiv 2610.06952 App. D](https://www.alphaxiv.org/abs/2610.06952); short curriculum at low lr after one-step training — [GraphCast Supp. 4.5](https://www.alphaxiv.org/abs/2212.12794); random-magnitude input noise during training — [NUCLEUS-MoE §3.4](https://www.alphaxiv.org/abs/2605.27722); MSE warm start, then turn on the distributional term — [arXiv 2604.21097 App. D](https://www.alphaxiv.org/abs/2604.21097)
- Evaluate on deployment-consistent (uniform-time) rollouts, never on event-selected windows — [arXiv 2610.26486 §5](https://www.alphaxiv.org/abs/2610.26486)
- Report excess and deficit separately, not only the net ratio — [arXiv 2610.06952 §5.1](https://www.alphaxiv.org/abs/2610.06952)

### Inferences (proposed design; all numbers are suggestions to pre-register)
- **Arms (same lr schedule, same number of optimizer steps, e.g. 10k steps at batch 16, Lion lr ≈ 1e-5 to 5e-5 cosine):**
  - A0: continue one-step relative-L2 training. This controls for "more training" and for lr effects.
  - A1: pushforward. With probability p (ramp 0 → 0.5), replace the input bundle by the model's own no-grad prediction 1–3 bundles back (5–15 frames). Loss on the next bundle only, plus a 0.5× one-step anchor.
  - A2: A1 plus a sampler that draws training windows whose target bundle contains a ground-truth rising crossing or a wall-contact break in the true SDF, at ×4 their base rate. Record acceptance probabilities so IPW is possible.
  - A3: A2 plus an extra relative-L2 term on φ restricted to the near-wall band (for example, rows within about 1 length unit of the heater) and to |φ| < a few cells. This targets necks and seeds that the whole-field norm dilutes.
  - Optional A4, only if A1–A3 pass: A1 plus adversarial OT on 10–20-frame windows of near-wall φ statistics.
- **Metric:** rising ratio, computed from the detector-free crossings with the project's existing script. Use 8 rollouts per Twall per arm, at Twall 97 and 107 (held-out) and at 2 training Twall including 85 (where noise methods overshot). Use the same initial states and the same 1e-4 perturbation seeds across arms (paired design). Secondary metrics: median bubble area (target 44 cells), rising wait time (target 15 frames), heat-flux W1, vapor fraction, and one-step validation loss.
- **Statistics:** paired difference vs A0 per (Twall, seed), with a bootstrap CI. With the observed chaos, estimate the per-rollout SD from the existing S rollouts first and set n so that a 0.10 difference is detectable (MDE). If 8 is not enough, add rollouts before adding arms.
- **Pass (advance to 3 training seeds, longer fine-tune):** at both 97 and 107, rising ratio ≥ A0 + 0.10 (CI excluding 0). At training Twall, rising ratio within 0.8–1.25. Median bubble area moves toward 44 by at least 20% of the gap. Heat-flux W1 ≤ 1.5× S.
- **Kill:** (a) no arm reaches A0 + 0.10 at the held-out Twall after the pilot budget (about 10 GPU-h training plus about 12 GPU-h evaluation); or (b) gains come only with training-Twall over-production above 1.25, or with median bubble area falling below 30 cells (spurious blobs); or (c) A0 itself closes most of the gap. In case (c), the finding is "S was under-trained", which is also publishable.
- **Why this order:** A1 isolates exposure bias, the one mechanism with event-count evidence. A2 tests the data-imbalance hypothesis for nearly zero extra cost. A3 tests the "loss dilution" hypothesis specific to Bubbleformer's whole-field relative L2. The A1→A3 increments attribute any gain to a cause, which the paper needs more than one best number.

### Gaps
- The right unroll length relative to the S rollout decorrelation time is unknown. Measure the frame at which two 1e-4-perturbed S rollouts decorrelate (for example, φ correlation below 0.9), and keep the unroll shorter than that.
- No literature baseline exists for the expected size of the effect in boiling, so the 0.10 threshold is a judgment call tied to the project's measured noise.
