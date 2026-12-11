# External audit and roadmap (received Dec 9, 2026)

> Source: an outside audit that Yajat shared on Dec 9, 2026, kept here as received. Its claims were checked against this repo in [03_audit_claims_checked.md](03_audit_claims_checked.md); read that file before relying on any number below. Superscript-style citation markers (for example "1", "2") are artifacts of the original document. Some equations were lost when the text was copied.

Technical Audit, RL Diagnosis, and ML-for-Science Roadmap for Bubbleformer Departure-Timing Research
Your Bubbleformer departure-timing project already delivers a rigorous, publishable empirical finding—at Twall 97–117 °C, Bubbleformer-S and Bubbleformer-L lose 37% to 83% of rising bubbles in long rollouts while standard heat-flux histograms flag 0 of 8 Bubbleformer-S rollouts at 97 °C—yet four concrete algorithmic, physical, and statistical defects actively suppressed learning in your reinforcement learning (RL) pipeline and confounded the locked Fork RL test1. Most critically, your DiffusionNFT implementation in posttrain_v2.py reuses the coupled ODE initial noise z0 from rollouts instead of sampling fresh independent forward noise, which in a linear-Gaussian flow diagnostic matching your residual scales (s = 1.0 and s = 0.3) shrinks the gradient-driving velocity variance by 66% to 72%1; raising β from 0.1 to 0.5 inadvertently shrank the optimal policy step by 5× rather than strengthening it1; predicting residuals on a 128 × 128 grid with bilinear upsampling to 512 × 512 attenuates thin 2-pixel half-width bubble necks by 81% in a 1D signed-distance cross-section test while degrading the Eikonal gradient1; and the locked Fork RL test evaluated an action space (band-limited near-wall noise) for which a seed-0 preflight had already shown no tested level raised 30-frame rise probability F(30), alongside a 24-percentage-point differential jump in tracker identity uncertainty across arms1.
Because the physical bottleneck sits specifically in small- and medium-bubble detachment—where all locked-test arms reach only 19% to 47% of the simulation's F(30), compared to 72% to 81% for large bubbles (74% to 76% for Static)1—RL can still become a decisive positive contribution if you move beyond undirected global noise and KL-tilted whole-rollout heads. Grounded in recent ML-for-Science literature, the highest-leverage path combines four upgrades: (1) replacing isotropic noise with a mass-conserving neck-pinch and local buoyancy actuator operating at native 512 × 512 resolution near the wall, (2) escaping the KL support barrier via Wasserstein-Tilted Flow Maps (WTF?!), GARDO, or differentiable surrogate fine-tuning (DRaFT / Adjoint Matching), (3) exploiting pool boiling's 15 to 35 parallel wall nucleation sites via translation-invariant Multi-Agent RL (MARL), and (4) probing latent trajectory support with zero-training Feynman-Kac (FK) diffusion steering, complemented by backbone exposure-bias fixes (pushforward unrolling, DySLIM, PRIME, and NUCLEUS-MoE)1.
1. Comprehensive Audit of Bugs and Methodological Flaws
A systematic audit of the code excerpts, mathematical objectives, and experimental tables in your v4 and v3 reports surfaces 13 distinct bugs spanning RL optimization, multiphase representation, experimental design, measurement, and reproducibility1.

Severity
Component / File
Bug or Flaw
Quantified Impact
Direct Fix
Critical
posttrain_v2.py (DiffusionNFT loss)
Reuses coupled ODE initial noise z0 from rollout instead of fresh independent forward noise1.
In a linear-Gaussian flow diagnostic, cuts gradient-driving error variance by 66.1% (0.477 vs 1.408 at s = 1.0) and 71.9% (0.106 vs 0.376 at s = 0.3)2.
Discard saved rollout noise during updates; sample fresh x0 = torch.randn_like(z1) per step3.
Critical
posttrain_v2.py (Hyperparameters)
Raised β from 0.1 to 0.5 assuming it produced a "stronger update"1.
Analytically shrinks the optimal policy shift by 5× and strengthens the anchor toward v_old by 5×2.
Keep β in 0.05–0.15 (matching ReAl's 0.1) to permit meaningful policy updates3.
Critical
Locked Fork RL Action Space
Tested band-limited near-wall noise after one seed-0 preflight (241 bubbles) showed no level raised F(30) and level 2.0 lowered it (-0.091)1.
Optimal action in the tested set is zero noise; adding noise on 65% of decisions leaves RL slightly worse than Static (secondary, unadjusted contrast -0.00497, p = 0.037)1.
Enforce a positive directional controllability gate (ΔF(30) ≥ +0.05) on a neck/velocity actuator before RL training.
Critical
flow_matching_head.py (Grid & Upsampling)
Predicts residuals on 128 × 128 (4 × 4 block avg) and bilinearly upsamples to 512 × 512 without SDF reinitialization1.
In a 1D SDF cross-section check, cuts 2-px half-width neck peak from 2.00 to 0.38 (-81%) and lowers mean interface gradient magnitude to 0.7812.
Operate at native 512 × 512 inside a bottom near-wall strip (64–96 rows) and enforce Eikonal reinitialization.
High
posttrain_v2.py (Advantage Norm)
Divides advantages by group standard deviation A = (R - mean) / (std + 1e-8) at group size G = 81.
With Spearman-Brown full-rollout reliability r_full = 0.413 (58.7% noise), std-norm fixes E[A²] = 1 on pure noise and boosts low-spread noise 1.14×–1.28×2.
Remove std-normalization (GARDO) and expand effective group size toward G ≥ 24 via off-policy replay1.
High
posttrain_common.py (TERM_CAP = 10.0)
Hard reward cap clips all 8 rollouts identically in poor groups1.
Zeroes out all advantages in 3, 11, and 2 of 48 Exp 5 iterations (up to 23% wasted updates)1.
Use smooth concave shaping (e.g., log(1 + d/s)) or pairwise preference losses (Pref-GRPO)16.
High
Locked Fork RL Tracker & Confounding
Tracker failed its 20% uncertainty gate (30% dev; 28% Static → 45% RL → 52% Sham test); Static varies 0.0423–0.0784 across seeds1.
Static seed spread (0.0361) exceeds 3× the pass bar (0.0119) and correlates at r = 0.941–0.984 with RL, Contextual, and Sham; noise confounds tracking with absorption2.
Replace overlap heuristic with site-anchored Hungarian + velocity-extrapolated tracking; use parent-state cluster-robust SEs.
High
flow_matching_head.py (8-Step Euler + L2)
First-order 8-step Euler ODE integration + unweighted 4-field MSE1.
Even exact Bayes velocity shrinks sample std to 0.72–0.85 at 8 Euler steps; L2 collapses unpredictable dfun variance to 3%–10%1.
Switch to 16–20 step Heun/midpoint integration, field-balanced loss weights, and interface-concentrated sampling.
Medium
detect_departures.py (Debounce & Coords)
Unstated MIN_AREA = 200 and 10-frame debounce; wall-bounces >10 frames double-count; logs old wall-blob x1.
Failed Exp 1 validation; allowed tuned noise to match frozen count (0.91–1.00) via wall jitter while rising count stayed 0.55–0.761.
Adopt one physics-grounded definition (detached + upward rise ≥ H without re-contact) and re-validate blindly.
Medium
summarize_exp5_v2.py & eval_seeds_v2.py
Mixes rollout SD (S, noise) with training-seed SD (heads) in max(s, sb); Exp 5 S row uses 1 unperturbed rollout1.
Incomparable baseline spreads; single chaotic S rollout varies 2× across GPUs or 1e-4 perturbations1.
Use the 16-rollout perturbed S ensemble in all tables and align variance units via hierarchical bootstrap.
Medium
Table 8 RVV Discrepancy
Observed RVV 0.05–0.38 (signed -0.14 to -0.21) vs paper 2.66 and 2.32; S vs L ranking inverted1.
Leaves checkpoint provenance or metric scaling unresolved until reconciled1.
Confirm checkpoint identity ("live" model zoo caveat)17 and exact RVV scaling18 with HPCForge authors.
Medium
Reproducibility & Data Hygiene
Unpinned BubbleML 2.0 HF revision; no per-file SHA-256 manifest; fork_results.tar and reference_eval.npz off-repo1.
Blocks independent third-party re-scoring and exact replication1.
Pin HF commit SHA, publish hash manifest, and archive evaluation .npz files on Zenodo/HF.
Low
Manuscript & Script Polish
make_label_clips_v2.py kept out-of-crop/frame-0 events in key; reward_sanity_v2.py perturbed lists not masks; v4 text drops minus signs (static RL, 6 = 0.0119) and mislabels Appendix B as (v2)1.
Minor precision loss in Exp 1 and reader confusion in locked-test tables1.
Filter key to visible crop/frames; add mask-jitter sanity checks; fix v4 typography before submission.

1.1 Critical DiffusionNFT Implementation Bugs in posttrain_v2.py
Two algebraic defects inside the RL post-training loop directly explain why Experiments 5 through 7 failed to raise even their own training reward (on its own training data, the Rise arm changed its rising ratio by −0.04 ± 0.081).
First, coupled ODE noise reuse breaks DiffusionNFT's forward-process objective. In posttrain_v2.py, run_rollout stores the (noise, sample, condition) triple (z0, z1, c) from each kept rollout step, and the update computes z_tau = (1 - tau) * z0 + tau * z1 with velocity target u = z1 - z01. By contrast, DiffusionNFT explicitly defines its loss on the forward noising process using clean generated samples  paired with fresh independent Gaussian noise , preserving forward consistency with the Fokker-Planck equation and eliminating the need to store sampling noise3. To see why reusing the coupled ODE noise  suppresses learning, expand your exact loss_align algebraically with  and 1:

Setting  yields the exact per-sample target velocity2:

Because  was integrated forward along  from that exact , the secant  already closely tracks  along the ODE path. In a controlled linear-Gaussian flow diagnostic matching both your normalized residual scale (s = 1.0) and your quiet dfun residual scale (s = 0.3), reusing coupled ODE noise reduces the gradient-driving variance  from 1.408 to 0.477 (−66.1%) at s = 1.0, and from 0.376 to 0.106 (−71.9%) at s = 0.32. For a perfectly straight rectified flow,  identically, driving the RL update to zero regardless of reward magnitude.
Second, increasing β from 0.1 to 0.5 weakened the policy step by 5×. Your report describes changing the November 22 settings (β = 0.1) to the Experiment 5–7 defaults (β = 0.5) as moving to a "stronger update"1. Yet the closed-form solution above—matching Equation (3) of DiffusionNFT3—shows that β acts as an inverse guidance strength: increasing β from 0.1 to 0.5 multiplies the quadratic trust-region penalty  by 5× and shrinks the equilibrium policy step  to one-fifth of its former size2. Even though a higher learning rate (3e-4 vs 5e-5) and lower supervised weight (λ_sup = 0.02 vs 0.1) increased the first gradient step, the 4 inner gradient passes per iteration immediately pulled v_theta back toward v_old.
Third, small group size, standard-deviation normalization, and reward capping drowned the remaining signal. Your measured half-rollout rising-count correlation of 0.261 implies a Spearman-Brown full-rollout reliability of 0.413, meaning 58.7% of full-rollout reward variance is pure stochastic noise2. Standardizing advantages by rewards.std() inside groups of 8 forces unit mean-square advantage (1.000) even when the true signal is zero and amplifies noise gradients by 1.14× to 1.28× in low-spread groups2—consistent with Flow-GRPO finding groups of 6 and 12 unstable compared to 241 and GARDO dropping standard-deviation normalization14. Simultaneously, TERM_CAP = 10.0 clipped all 8 rollouts in a group to identical R3d scores in 3, 11, and 2 of the 48 Experiment 5 iterations across seeds (up to 23% of updates), yielding zero advantages1.

1.2 Experimental and Statistical Confounding in the Locked Fork RL Test
While the locked Fork RL test followed a disciplined pre-registration protocol, three structural flaws sharply restrict what it implies about RL in general.
First, the tested action space lacked positive controllability prior to training. In one seed-0 preflight of 241 training bubbles, the planned bounded residual gain altered 17% to 47% of bubble fates without a detectable shift in F(30), whereas the fallback—band-limited near-wall noise—showed no tested level raising F(30) and significantly reduced rises at noise level 2.0 (−0.091, 95% CI −0.136 to −0.047)1. Training an RL policy over an action set whose best available choice is zero noise forces the agent to spend updates suppressing exploration; because your RL policy still selected non-zero noise in 65% of decisions, it ended up slightly worse than Static in a secondary, unadjusted contrast (static - RL = -0.00497, 95% CI -0.00947 to -0.00046, unadjusted paired p = 0.037; rounded to -0.0049 in v4)1.
Second, base-head seed variance dwarfs the locked pass bar, while test units are heavily clustered. Across seeds 0 through 5, the untrained Static arm's primary error spans 0.0423 (seed 3) to 0.0784 (seed 1)—a range of 0.0361 (SD = 0.01266), more than 3× the locked pass bar of 0.01191. Across those 6 seeds, Static tracks Sequential RL at r = 0.941, Delayed Contextual at r = 0.984, and Sham at r = 0.9692. Paired contrasts successfully cancel this shared base-head offset (giving an 80%-power minimum detectable effect of 0.00807 for ctx - RL, tighter than the report's sampling-only MDE of 0.01051), but the 2,400 test bubbles per arm and seed come from only 866 to 917 unique bubbles in 239 to 240 parent states sharing the same 80 start windows1. Treating correlated trajectories across shared parent states as independent understates within-seed uncertainty.
Third, tracker failure is differentially confounded with the intervention. The heuristic tracker failed its pre-registered 20% uncertainty gate before the test (30% uncertain identities on dev)1. On test rollouts, injecting near-wall noise fragmented interfaces and inflated uncertain identities from 28% (Static) to 38% (Contextual), 45% (RL), and 52% (Sham), while shifting bubble fates from "still on wall" (46.7% to 29.8%) into "absorbed" (25.3% to 41.3%)1. Because uncertain bubbles remain in the primary score F(t) while the whole-field rising-rate guard simultaneously improved (2.031 to 1.409 per 100 frames1), any action that perturbs near-wall vapor interfaces is penalized by tracking breakdown even when bulk rising activity increases.
1.3 Physics Representation, Under-Dispersion, and Reproducibility Gaps
Two numerical defects inside the flow-matching head explain both its severe under-dispersion (0.17 to 0.32 of true dfun residual RMS, or 3% to 10% of variance1) and its inability to detach wall bubbles.
First, coarse 128 × 128 residual prediction with bilinear upsampling blurs thin bubble necks and breaks the SDF Eikonal property. The head predicts residuals on 4 × 4 block-averaged 128 × 128 grids and bilinearly upsamples them to 512 × 512 before adding them to dfun1. In a 1D cross-sectional SDF test with exact unit gradient (), 4 × 4 block averaging followed by bilinear upsampling reduces peak vapor SDF from 2.00 to 0.38 (−81%) for a 2-pixel half-width neck and from 3.00 to 1.38 (−54%) for a 3-pixel half-width neck, while lowering mean  near the interface to 0.7812. Because neck pinch-off happens at the 2–6 pixel scale, a coarse bilinearly upsampled residual head lacks the spatial bandwidth to sever a bubble neck cleanly.
Second, 8-step forward Euler integration and unweighted 4-field L2 training compound variance collapse. Even when integrating an exact Bayes-optimal flow-matching velocity field, 8-step forward Euler contracts generated sample standard deviation to 0.85 of target (~28% variance loss) at target scale s = 1.0, and down to 0.72 (~48% variance loss) when the unpredictable residual scale is s = 0.22. On top of Euler shrinkage, training with an unweighted L2 loss across all four fields lets smooth, predictable bulk fields (temperature, velx, vely, RMS ratios 0.40–0.801) push total validation MSE down to 0.59 while the spatially sparse, chaotic dfun interface residual regresses toward its conditional mean2.
Third, the Table 8 RVV gap and reproducibility omissions require closure before publication. Your Relative Vapor Volume (RVV) error for Bubbleformer-S (0.05–0.38, signed -0.14 to -0.21) sits an order of magnitude below Bubbleformer's Table 8 (2.66 and 2.32), and your S-vs-L ranking is reversed1. The NeurIPS 2025 Bubbleformer paper defines RVV as the temporal average of per-frame vapor-indicator count discrepancies across the rollout window18, while the UCI HPCForge repository explicitly cautions that its Hugging Face model zoo serves "live" checkpoints whose "metrics will not necessarily match the paper"17. Reconciling checkpoint provenance and RVV scaling with the UCI authors—alongside pinning the BubbleML 2.0 Hugging Face revision, generating a per-file SHA-256 manifest, archiving reference_eval.npz, starts_eval.npz, and fork_results.tar, and fixing minor v4 typesetting drops (static RL, 6 = 0.0119, and Appendix B's (v2) header1)—will close the remaining reproducibility gaps.
2. Diagnosing the Physical Bottleneck: What the Data Reveals About Bubbleformer
Normalizing your stratum-level first-passage probabilities F(30) (v4 Appendix A) against the Flash-X simulation exposes a sharp, size-dependent failure signature1.
Stratum (Twall, Size Tercile)
Simulation F(30)
Static F(30) (% of Sim)
Contextual F(30) (% of Sim)
Sequential RL F(30) (% of Sim)
Deficit Magnitude (Static)
97 °C, Small
0.118
0.031 (26.3%)
0.032 (27.1%)
0.028 (23.7%)
-73.7%
97 °C, Medium
0.211
0.075 (35.5%)
0.074 (35.1%)
0.062 (29.4%)
-64.5%
97 °C, Large
0.446
0.339 (76.0%)
0.362 (81.2%)
0.342 (76.7%)
-24.0%
107 °C, Small
0.155
0.041 (26.5%)
0.040 (25.8%)
0.030 (19.4%)
-73.5%
107 °C, Medium
0.219
0.103 (47.0%)
0.099 (45.2%)
0.100 (45.7%)
-53.0%
107 °C, Large
0.629
0.466 (74.1%)
0.450 (71.5%)
0.452 (71.9%)
-25.9%

Small bubbles experience a 73% to 81% detachment deficit and medium bubbles a 53% to 71% deficit across all locked-test arms, whereas large bubbles already reach 72% to 81% of the simulation's 30-frame rise probability1. Taken together with your long-rollout audit—where emulated bubbles have nearly double the median area (85 cells vs 44 cells), wait nearly 4× longer between rises (55 frames vs 15 frames at 97 °C), yet retain a rate-rescaled waiting-time shape close to the simulation (KS distance 0.14–0.18 vs 0.13–0.18)1—these numbers pinpoint the underlying physical mechanism.
Bubbleformer does not simply under-produce vapor globally; it suppresses the finite-time topological pinch-off instability needed to release small and medium wall bubbles. Trained purely with deterministic one-step teacher forcing and MSE loss1, the axial transformer regresses toward the conditional mean of chaotic interface evolution, smoothing away sharp neck curvature. Small bubbles consequently remain stuck on the wall, overgrow, and coalesce laterally into oversized vapor pockets until bulk buoyancy finally breaks wall adhesion. Because fewer, oversized wall-bound bubbles keep single-frame vapor volume and near-wall thermal gradients near nominal levels, snapshot metrics invert model rankings: across your 9 pre-locked-test methods, Kendall τ between rising-bubble rank and heat-flux W1 rank is −0.20 (97 °C) and −0.06 (107 °C), and against vapor-fraction rank is −0.65 and −0.391.

Two secondary behaviors reinforce this diagnosis. First, Bubbleformer-L (~115M parameters) underperforms Bubbleformer-S (28.9M) at every tested boiling temperature (rising-bubble ratios 0.25, 0.17, and 0.25 vs S's 0.30, 0.54, and 0.59 at 97, 107, and 117 °C)1. Larger teacher-forced deterministic transformers fit one-step ground-truth correlations more tightly, which can heighten sensitivity to closed-loop exposure bias once trajectories drift off-manifold. Second, every post-training head over-boiled by 2× to 3× at Twall 85 °C (where the simulation barely boils)1, indicating that the heads elevated activity indiscriminately rather than learning temperature-dependent nucleation thresholds—consistent with the "ghost bifurcations" observed under dense parameter conditioning in Topological Out-of-Domain Generalization (NeurIPS 2026)1.
3. Making Reinforcement Learning Work for Boiling Emulators
Your negative RL outcomes do not establish that RL fails on physical event statistics; rather, they show that KL-tilted weight-space RL over an uncontrollable global noise action on a frozen deterministic backbone has neither usable gradient signal nor reachable rising trajectories1. Turning RL into a reliable positive engine for Bubbleformer requires redesigning five tightly linked layers of the RL stack.
Pillar 1: Replace Undirected Noise with a Physically Actionable, Controllable Action Space
Before running any policy update, every candidate RL action space should pass a strict directional controllability preflight showing it can lift F(30) well above Static (e.g., ΔF(30) ≥ +0.10) on small and medium bubbles without violating heat-flux or vapor-volume guards. Three physically aligned actuators directly target the observed failure mode.
Mass-Conserving Neck-Pinch and Buoyancy-Kick Actuator: Instead of injecting undirected near-wall noise that breaks bubbles laterally into merged blobs, parameterize a compact local actuator centered on each wall bubble's contact footprint. One component applies a neck-thinning shift to dfun in rows 1–6 above the heater while transferring an equal compensating vapor volume to the upper bubble cap (strictly conserving mass); a coupled component applies a localized upward vertical velocity impulse () with liquid quenching inflow beneath the neck. This directly tests whether the frozen backbone can advect small and medium bubbles once released1.
Native 512 × 512 Near-Wall Band Residual Policy: Move the stochastic/RL residual head from a coarse full-domain 128 × 128 grid to a full-resolution 512 × 512 bottom strip (e.g., the bottom 64 to 96 pixel rows covering nucleation, growth, and pinch-off) paired with Eikonal reinitialization. A 64 × 512 strip uses only 2× the pixels of 128 × 128 (and 96 × 512 uses 3×), keeping single-GPU memory tractable while eliminating the 81% sub-grid neck attenuation found in our 1D SDF diagnostic2.
Low-Rank Adaptation (LoRA) Inside the Backbone: Following Flow-GRPO21 and DRaFT22, attach rank-8 or rank-16 LoRA adapters directly inside Bubbleformer-S's axial space-time attention and FiLM conditioning layers rather than freezing the backbone completely. Unfreezing a low-rank subspace lets RL modify internal interface dynamics and wall-temperature scaling (addressing Twall 85 °C over-boiling) without overfitting or exhausting GPU memory.
Pillar 2: Escape the KL Support Trap via Wasserstein Transport and Differentiable Surrogates
Your support check showed that 0 of 12 pretrained-head rollouts fell within 20% of the simulation's rate at 97 °C or 107 °C1. Because KL-regularized RL (including DiffusionNFT and Flow-GRPO) solves for the tilted density , it can only reweight modes where the base distribution already places mass1. Two recent optimal-control and gradient-based RL frameworks break out of this support trap.
Wasserstein-Tilted Flow Maps (WTF?!, NeurIPS 2026 Spotlight, arXiv:2609.27033) replaces KL divergence with an optimal-transport cost  induced by the pretrained flow drift 8:

Geometrically, Wasserstein tilting transports individual samples locally outside the base support toward higher-reward endpoints via deterministic optimal control on a flow map8. Because a frozen reference flow map jumps directly from  to  in two network evaluations without numerical trajectory simulation or a learned critic, the WTF?! authors report reaching peak rewards on image-generation benchmarks with up to 280× less compute than Flow-GRPO and 47× less than Adjoint Matching8.
Direct Differentiable Reward Fine-Tuning (DRaFT / DRaFT-LV, ICLR 2024, arXiv:2309.17400) and Adjoint Matching (arXiv:2409.08861) eliminate the 9% to 16% Poisson shot noise and zero-gradient plateaus of discrete integer counts by replacing—or warm-starting—discrete rewards with continuous differentiable surrogates1. Three physics-grounded differentiable surrogates fit Bubbleformer naturally: (a) soft upward vapor mass flux across height , defined as , which directly rewards genuine rising bubbles without detector rules; (b) soft wall-adhesion plus Eikonal regularization, penalizing persistent oversized wall-contact area while enforcing ; and (c) a learned process-aware differentiable reward model (analogous in concept to GenRM-Flow27), trained on 10-to-30-frame Flash-X vs Bubbleformer clips to predict instantaneous bubble departure hazard. Using gradient checkpointing and LoRA, DRaFT-K backpropagates through the final  sampling steps, DRaFT-LV reduces gradient variance by averaging over multiple noise samples22, and Adjoint Matching formulates the same task via memoryless stochastic optimal control4.
Pillar 3: Harden the Online RL Optimizer (GARDO, Off-Policy GRPO, and Batch MMD Credit)
When optimizing non-differentiable physical event rewards—similar to WeatherCraft (arXiv:2611.25570), which uses GRPO with non-differentiable Critical Success Index event rewards on weather models1—four algorithmic upgrades fix every remaining failure mode in your Experiments 5–7 stack.
Wrap DiffusionNFT or Flow-GRPO in GARDO (NeurIPS 2026, arXiv:2512.24138): GARDO integrates directly with both DiffusionNFT and Flow-GRPO9 and resolves four exact pain points in your pipeline: it removes standard-deviation normalization of advantages to stop noise amplification in low-spread groups14; it applies uncertainty-gated KL regularization only to samples whose proxy reward disagrees with an ensemble of auxiliary evaluators (directly preventing wall-jitter reward hacking by gating KL whenever the frozen detector diverges from the strict detector, rising count, or heat-flux guard)1; it dynamically updates the reference model  so the quiet pretrained head does not permanently stall optimization14; and it uses multiplicative diversity-aware advantage reshaping on positive samples to prevent mode collapse into clock-like periodic departures (, as studied in DRIFT, NeurIPS 2026)1.
Patch DiffusionNFT and Scale Group Size with Off-Policy / Preference GRPO: Fix posttrain_v2.py to draw fresh independent forward noise , restore , and replace hard TERM_CAP = 10.0 with smooth log-scaling. To approach Flow-GRPO's stable group size (G = 241) without tripling single-GPU rollout cost, off-policy flow-matching GRPO (OP-GRPO, arXiv:2604.0414215) enables trajectory reuse across updates, while Pref-GRPO replaces noisy scalar score maximization with pairwise preference fitting16.
Use Unbiased Batch-Level Distributional Credit (kCGM, NeurIPS 2026): Scoring  or  on individual rollouts suffers from high finite-sample variance; kCGM derives unbiased leave-one-out credit for MMD-type distributional objectives computed across a batch of rollouts1, allowing an ensemble to jointly match simulation waiting times and first-passage curves.
Adopt Control-Focused Formulations (CADA and DiffPhyCon): Rather than reshaping the generative residual distribution directly, CADA (NeurIPS 2026) attaches a lightweight KL-regularized control policy to a frozen autoregressive diffusion model1, while DiffPhyCon (NeurIPS 2024) jointly diffuses physical trajectories and control sequences for closed-loop PDE control30.
Pillar 4: Exploit Heater Geometry with Scientific Multi-Agent RL (MARL)
Whole-rollout scalar RL discards the spatial symmetry of pool boiling: a heated wall at 97–117 °C hosts 15 to 35 parallel nucleation sites governed by identical local physics1. Three established Scientific ML MARL frameworks turn this symmetry into an order-of-magnitude gain in credit assignment and sample efficiency.
Translation-Invariant MARL for Buoyancy-Driven Thermal Flows (Vignon, Rabault & Vinuesa, arXiv:2304.02370; Jeon et al., Physics of Fluids, arXiv:2407.17822) demonstrated on 2D Rayleigh-Bénard convection—which shares pool boiling's exact bottom-heated geometry—that deploying local agents along the heated boundary that share a single translation-invariant policy network pools experience across pseudo-environments and dramatically accelerates convergence11. Applied to Bubbleformer, assigning one shared local agent per nucleation site (or per tracked wall bubble) multiplies effective RL samples by 15× to 35× per rollout, pairs every local action with clean delayed first-passage credit (whether that bubble rose past y = 1 within 30 frames), and improves cross-temperature transfer when combined with group-invariant positional encodings and timescale separation (Holme et al., arXiv:2604.1439832).
MARL for Subgrid Closures (Novati, Lascombes de Laroussilhe & Koumoutsakos, Nature Machine Intelligence 2021, arXiv:2005.09023) and Grid-Based Closure-RL (PMLR v280, 2025) extend this logic directly to under-resolved PDE dynamics33. Novati et al. use cooperative MARL with experience replay to discover subgrid turbulence closures matching DNS statistics across grid resolutions and Reynolds numbers33, while Grid-Based Closure-RL trains cooperative per-cell forcing agents with inherently local rewards to correct coarse discretization errors beyond the training horizon34. Framing Bubbleformer's missing neck pinch-off as an unresolved near-wall subgrid closure naturally aligns with both frameworks.
Pillar 5: Zero-Training Rare-Event Steering (Feynman-Kac SMC) and Local Solver-as-Teacher
Before spending GPU hours on new RL training, Feynman-Kac (FK) Diffusion Steering (Singhal et al., ICML 2025, arXiv:2501.068486) provides a fast, gradient-free test of whether a stochastic residual head holds latent trajectory support for missing departures. FK steering propagates  rollout trajectories (particles) in parallel over short chunks (e.g., 10–30 frames), scores them using arbitrary non-differentiable intermediate potentials  (such as small/medium bubble upward displacement or rising count minus a heat-flux penalty), and resamples high-potential particles to approximate the tilted distribution 6. On Singhal et al.'s text-diffusion rare-event benchmark, FK steering lifted a 0.3% event rate to 69.7% with  particles, and outperformed fine-tuned image models with  to  particles39. Equally important for RL, FK-steered trajectories that successfully release small and medium bubbles can be harvested as offline demonstrations to bootstrap supervised fine-tuning, offline DPO (Align-DA, NeurIPS 20251), or off-policy RL—directly bypassing the zero-support barrier.
Similarly, while Solver-as-Teacher (Wei, Li & Thuerey, NeurIPS 202640) would be prohibitively slow if Flash-X were called on 1,000-frame rollouts, your Experiment 3 showed that departure timing already degrades sharply within 10 to 20 frames (precision/recall dropping to 0.79/0.68 at 10 frames and 0.56/0.53 at 20 frames at 97 °C while vapor IoU remains 0.81 and 0.71)1. Triggering Flash-X only on short 10-to-20-frame local forks around Bubbleformer's drifting wall bubbles could supply high-value on-policy teacher targets at a manageable fraction of full-simulation cost.
4. Complete Catalog of ML-for-Science Methods and Papers to Improve Bubbleformer
The four tables below map every relevant ML-for-Science method and paper—spanning RL and optimal control, inference-time rare-event steering, backbone dynamics and multiphase architecture, and event-timing evaluation—directly to your project's findings. As noted in your v3 report's verification log, several 2026 conference papers outside directly retrieved arXiv/OpenReview PDFs were indexed from abstracts or OpenReview listings and should have exact numerical claims verified in their camera-ready PDFs prior to formal citation1.
4.1 RL, Optimal Control, and Generative Post-Training Methods

Method / Paper
Venue / ID
Core Mechanism
Specific Role in Improving Bubbleformer
WTF?! Wasserstein-Tilted Flow Maps (Mammadov et al.)
NeurIPS 2026 Spotlight (arXiv:2609.27033)8
Replaces KL penalty with optimal-transport drift cost on flow maps; simulation-free value gradient8.
Primary fix for zero base support: moves residual mass outside the quiet pretrained head toward rising bubbles with up to 280× less compute than Flow-GRPO on reported image benchmarks8.
GARDO (He et al.)
NeurIPS 2026 (arXiv:2512.24138)9
Drops advantage std-norm; uncertainty-gated KL via auxiliary evaluators; dynamic v_ref; diversity-aware advantage reshaping14.
Drop-in upgrade for DiffusionNFT / Flow-GRPO: blocks wall-jitter reward hacking whenever frozen detector diverges from strict/rising count and prevents CV → 0 collapse1.
DiffusionNFT (Zheng et al.) & MeanFlowNFT / FlowAWR / DiffusionART
ICLR 2026 Oral (arXiv:2509.16117) & 2026 follow-ups12
Forward-process likelihood-free online RL on clean samples with implicit positive/negative guidance3.
Viable once coupled-z0 and β bugs are fixed; MeanFlowNFT extends forward-process RL to average-velocity generators for faster residual sampling2.
Flow-GRPO (Liu et al.) & OP-GRPO / Pref-GRPO / V-GRPO
NeurIPS 2025 (arXiv:2505.05470) & 2026 (arXiv:2604.04142)15
Reverse-SDE policy optimization with LoRA, >4× denoising reduction, off-policy replay (OP-GRPO), and pairwise preference fitting (Pref-GRPO)15.
Helps reach stable group sizes (G ≥ 24) on constrained GPUs via off-policy reuse and avoids scalar reward-cap plateaus via pairwise preferences1.
ReAl (Xu et al.)
Preprint Oct 2026 (arXiv:2610.20369)13
Frozen surrogate + conditional flow-matching residual refiner + DiffusionNFT on 5-block rollouts with terminal MSE13.
Structural template—importantly notes that kinetic-energy and frequency rewards did not consistently improve their own target metrics1.
DRaFT / DRaFT-LV (Clark et al.) & Diffusion-DRF
ICLR 2024 (arXiv:2309.17400)5
Truncated backprop through sampling via LoRA + gradient checkpointing; lower-variance multi-noise DRaFT-LV22.
Enables low-variance gradient fine-tuning on differentiable soft upward vapor flux or learned departure-hazard critics.
Adjoint Matching (Domingo-Enrich et al.) & Weighted Adjoint Matching
Preprint (arXiv:2409.08861) & 20264
Memoryless stochastic optimal control for fine-tuning flow and diffusion generative models4.
Principled continuous-time control alternative to DRaFT for differentiable interface/departure surrogates.
ORW-CFM-W2 & DRIFT
Cited in v3 review; NeurIPS 20261
Theory showing unregularized reward-weighted flow matching collapses to a single point (ORW-CFM-W2); studies mode/diversity collapse (DRIFT)1.
Theoretical basis for keeping adaptive regularization anchors and monitoring waiting-time CV against mode collapse1.
Invariant MARL for Flow Control (Vignon, Rabault, Vinuesa et al.; Jeon et al.; Holme et al.)
arXiv:2304.02370; Phys. Fluids (arXiv:2407.17822); arXiv:2604.1439811
Shared translation-invariant MARL across heated-wall pseudo-environments (Rayleigh-Bénard convection), group-invariant encodings, timescale separation11.
Best RL paradigm for pool boiling: one shared policy across 15–35 wall nucleation sites yields 15–35× sample efficiency and clean bubble-level credit1.
MARL Turbulence Closure (Novati, Lascombes de Laroussilhe & Koumoutsakos)
Nature Machine Intelligence 2021 (arXiv:2005.09023)33
Cooperative MARL with experience replay learning subgrid closures matching DNS statistics across grids and flow conditions33.
Blueprint for learning a near-wall subgrid bubble-detachment closure that generalizes across wall temperatures35.
Grid-Based Closure-RL
PMLR v280, 202534
Per-cell cooperative MARL (PixelRL-style) applying local forcing terms trained on local rewards to correct PDE discretization errors34.
Solves credit assignment by tying local near-wall forcing rewards directly to local interface errors34.
Solver-as-Teacher (Wei, Li & Thuerey)
NeurIPS 202640
On-policy post-training of PDE foundation models guided by numerical solver calls on drifting rollout states1.
Practical for boiling if restricted to short 10–20 frame Flash-X forks around incipient bubble detachment1.
CADA (Srivastava et al.) & DiffPhyCon
NeurIPS 20261; NeurIPS 202430
Lightweight KL-regularized controller on frozen autoregressive diffusion (CADA); joint state-control trajectory diffusion (DiffPhyCon)1.
Direct architectural templates for closed-loop physical control over a frozen emulator.
WeatherCraft & Align-DA
Preprint (arXiv:2611.25570); NeurIPS 20251
GRPO with non-differentiable event-skill (CSI) rewards (WeatherCraft); offline DPO with physical rewards (Align-DA)1.
Closest non-differentiable event-reward RL precedent and offline DPO baseline for balancing event timing against heat flux1.
kCGM (Diamant & Trippe), GenRM-Flow, & Flow-Direct
NeurIPS 20261
Unbiased leave-one-out MMD credit for batch-coupled rewards (kCGM); process-aware reward models (GenRM-Flow) and non-parametric guidance (Flow-Direct)1.
Fixes noisy per-rollout distributional rewards (W1 / F(t)) and points toward dense process-level reward modeling.

4.2 Inference-Time Scaling, Steering, and Rare-Event Methods

Method / Paper
Venue / ID
Core Mechanism
Specific Role in Improving Bubbleformer
Feynman-Kac (FK) Diffusion Steering / SMC (Singhal et al.)
ICML 2025 (PMLR 267, arXiv:2501.06848)6
Interacting particle system resampling  trajectories via arbitrary non-differentiable intermediate potentials  to sample 6.
Highest-leverage immediate test: steers frozen Bubbleformer + stochastic head over 20–30 frame chunks without training to test latent departure support and harvest offline RL demonstrations6.
Mechanism-Aware Ensemble Conditioning (Thiel, Bello-Rivas, Kevrekidis & Sapsis)
NeurIPS 2026 Oral1
Conditions ensembles on finite-time instabilities governing extreme/discrete events rather than bulk dynamics1.
Directly mirrors bubble neck pinch-off physics; guides instability-aware conditioning and exceedance-rate evaluation1.
Flow Map Reward Guidance (FMRG)
Cited in WTF?! (2026)24
Few-step inference-time alignment via deterministic optimal control on flow maps without reward tilting24.
Lightweight test-time alignment alternative once a flow-map residual head is trained24.

4.3 Backbone Retraining, Architecture, and Multiphase Physics Fixes
Because four independent lines of evidence implicate Bubbleformer's own interface dynamics as the root cause1, lasting improvement requires addressing the backbone alongside RL.

Method / Paper
Venue / ID
Core Mechanism
Specific Role in Improving Bubbleformer
Pushforward Trick & Unrolled Training (Brandstetter et al.)
ICLR 202253
Rolls the neural PDE solver forward 1–2 steps with stop-gradient before loss evaluation, aligning training and rollout input distributions53.
Directly counters Bubbleformer's pure teacher-forcing exposure bias while avoiding chaotic BPTT gradient explosion (Mikhaeil et al., 2022)1.
DySLIM (Schiff et al.)
ICML 2024 (arXiv:2402.04467)10
Scalable  multi-scale kernel MMD / Sinkhorn invariant-measure regularization added to short-term trajectory loss10.
Anchors long Bubbleformer rollouts to the true attractor (demonstrated up to Kolmogorov flow Re = 5000)57.
PRIME: Poincaré Return Induced Measure
NeurIPS 20261
Explicitly matches return-time statistics across Poincaré sections, showing invariant-measure matching alone scrambles return timing1.
Exact theoretical counterpart to your audit: treats height y = 1 (or wall detachment) as a Poincaré crossing section to directly regularize inter-event timing1.
NUCLEUS-MoE (Feeney, Zou, Hassan et al.)
KDD 2026 (arXiv:2605.27722)7
Combines Mixture-of-Experts (MoE) layers and local neighborhood attention to unify saturated and subcooled pool boiling across fluids7.
Explains dense Bubbleformer-L's failure and provides a drop-in architectural upgrade: local neighborhood attention preserves sharp bubble necks while MoE routing reduces cross-regime interference1.
HB-ARFM (Zou, Hassan, Feeney et al.)
ICML 2026 (arXiv:2606.00349)61
History-bootstrapped autoregressive flow matching reconstructing velocity and temperature fields from interface geometry and motion61.
Demonstrates native generative flow-matching coupling between sharp interface geometry and velocity/temperature fields on BubbleML61.
PDE-Refiner (Lippe et al.)
arXiv:2308.057321
Multi-step diffusion-style refinement inside each rollout step to suppress spectral bias and retain high-frequency modes1.
Recovers near-zero nucleation precursors and thin neck curvature lost under one-step MSE1.
ACDM (Kohl, Chen & Thuerey) & Training Noise Injection (Stachenfeld et al.)
arXiv:2309.017451
Autoregressive conditional diffusion and training-noise injection preventing collapse into smooth mean flows1.
Replaces deterministic MSE backbone prediction with stochastic dynamics capable of sustaining phase-change instabilities1.
DNS-Calibrated Local Stochastic Transition Closure (Lin et al.)
NeurIPS 20261
Calibrates local stochastic transition closures to DNS so rare burst/transition rates stay faithful alongside sharp snapshots1.
Directly addresses sharp-snapshot, drifting-event-rate rollouts1.
Lost in Latent Space (Rozet et al.) & Latent Generative Solvers
NeurIPS 2025 & NeurIPS 20261
Generative dynamics modeling in compact learned latent spaces instead of deterministic pixel-space MSE1.
Mitigates one-step benchmark distortion and under-dispersion in long rollouts1.
Topological OOD Generalization
NeurIPS 20261
Shows dense scalar parameter conditioning induces "ghost" bifurcations under extrapolation1.
Explains Twall 85 °C over-boiling and motivates non-dimensional regime gating (e.g., superheat/Jakob threshold gating)1.
Eikonal Reinitialization + Hybrid Flash-X Nucleation Re-Seeding
Multiphase CFD / Bubbleformer1
Enforces $
\nabla \phi

4.4 Event Detection, Tracking, and Statistical Evaluation Upgrades

Method / Paper
Venue / ID
Specific Improvement Over Current Pipeline
BubbleID & IR Footprint / Site-Anchored Tracking (Zhang, Seong & Bucci)
Boiling imaging literature1
Replaces heuristic overlap tracking (28%–52% uncertain identities) with learned segmentation/tracking and Flash-X Halton nucleation-site anchoring to get below the 20% uncertainty gate1.
SigTPP (Cariou-Kotlarek & Lampos)
NeurIPS 20261
Establishes energy distance and W1 on counting paths as proper point-process metrics and shows MAE unfairly rewards deterministic baselines1.
Time-Rescaling Theorem (Brown et al.) & Proper Count Scoring (Czado, Gneiting & Held)
Neural Computation 2002; count statistics1
Adds finite-sample KS bands (), ensemble count CRPS/PIT diagnostics, and Kaplan-Meier censoring corrections for truncated quiet periods1.
EventFlow (Chang et al.) & PDE Dynamical Audits (Li et al.; Winkler & Stoll)
Droplet 2026 (arXiv:2511.05467); arXiv:2610.06952; arXiv:2607.236671
Neuromorphic boiling-regime event classification (UCI) plus initial-state event probability and phase-shift/latency diagnostics1.

5. Prioritized Action Plan: Hardening the Current Study and Building the RL Follow-Up
To maximize both immediate academic rigor and follow-up impact (e.g., targeting an ICLR/ICML workshop or NeurIPS main / Evaluations & Datasets track1), execute the next steps in three tightly gated phases.
Phase 0: Immediate Paper Hardening (Zero New GPU Training)
Close all reproducibility and statistical gaps: Pin the exact Hugging Face commit SHA for hpcforge/BubbleML_2, publish a per-file SHA-256 hash manifest, archive reference_eval.npz, starts_eval.npz, and fork_results.tar on Zenodo or Hugging Face, and update Experiment 5's S baseline row from one rollout to the 16-rollout perturbed ensemble1.
Document the DiffusionNFT and Fork RL audit transparently: Add a concise diagnostic subsection noting (a) the coupled-z0 reuse and β = 0.5 trust-region scaling in Experiments 5–7, (b) the 0.0361 Static seed spread (r = 0.941–0.984) and parent-state clustering in the locked test, and (c) the differential jump in tracker uncertainty from 28% to 52%1. Correct the v4 manuscript typography (static - RL, δ = 0.0119, and Appendix B's version header)1.
Reconcile Table 8 with the UCI HPCForge lab: Because Bubbleformer comes from the same institution (UC Irvine), verify with the authors whether Table 8's RVV (2.66 and 2.32) stems from a different checkpoint release (per the model zoo caveat17) or a scaling convention in the RVV formula18.
Strengthen the second-system benchmark: Your Re 40 Kolmogorov flow audit was too mild to expose intermittent burst deficits1. Re-run the second-system check on Re 1000–5000 Kolmogorov flow (matching DySLIM57) or audit NUCLEUS-MoE across BubbleML 2.0 fluids (FC-72, R-515B, and LN₂) and saturated boiling20 to establish whether the event-timing deficit generalizes across architectures and turbulent regimes.
Phase 1: Fast Diagnostic Experiments (1–2 Single-GPU Days)
DiffusionNFT Bug-Fix Sanity Check (Replacing Planned Exp 8A): Patch posttrain_v2.py to sample fresh independent forward noise x0 = torch.randn_like(z1), set β = 0.1, remove advantage std-normalization (GARDO), upgrade 8-step Euler to 16-step Heun/midpoint integration, and run a 3-seed check on a clean, high-SNR target (residual amplitude or soft upward vapor flux) against a shuffled control. This verifies the fixed optimizer in under 12 GPU-hours.
Zero-Training Feynman-Kac Steering Support Probe: Run FK Diffusion Steering6 with k = 4 and k = 8 particles over 30-frame chunks using frozen Bubbleformer-S plus the tuned head, scoring particles every 5 frames on small/medium bubble upward displacement minus a heat-flux W1 penalty. If FK steering lifts F(30) toward simulation, you immediately demonstrate latent trajectory support and obtain rising demonstrations to bootstrap offline RL; if even k = 8 steering fails to detach small bubbles, you gain strong evidence that the backbone itself must be unfrozen or actuated at the neck.
Neck-Pinch Controllability Preflight: Evaluate a mass-conserving neck-thinning plus upward velocity impulse actuator at native 512 × 512 resolution on the 241 seed-0 training bubbles. Require a strictly positive shift (ΔF(30) ≥ +0.10, 95% CI above zero, heat-flux guards intact) before launching any RL training.
Phase 2: Flagship RL-for-Science Architecture (Positive Contribution)
Once Phase 1 validates controllability and an upgraded tracker (site-anchored Hungarian + velocity-extrapolated matching) brings identity uncertainty strictly below 15%1, integrate the strongest complementary ML-for-Science mechanisms into a unified architecture.
Backbone Stabilization: Fine-tune Bubbleformer-S (or adopt NUCLEUS-MoE7) with rank-16 LoRA adapters using 2-step pushforward unrolling54, an Eikonal loss ()65, and PRIME / DySLIM crossing-time and invariant-measure regularization1.
Translation-Invariant Site-Level MARL: Deploy a single shared local policy network across all 15–35 heater nucleation sites (following Vignon & Rabault11 and Novati & Koumoutsakos33), acting inside a native 512 × 512 near-wall strip via the validated mass-conserving neck/velocity actuator and receiving local 30-frame first-passage credit shaped by differentiable soft upward vapor flux.
Support-Breaking, Anti-Hacking Policy Optimization: Train the local policy or residual flow map with WTF?!8 (or DRaFT-LV23 on the differentiable upward-flux / learned departure-hazard critic) paired with GARDO uncertainty-gated KL regularization14 against an auxiliary guard ensemble (strict detector, detector-free rising count at heights 1–2, heat-flux W1, and vapor fraction), and lock the final evaluation on a multi-fluid BubbleML 2.0 test suite (FC-72, R-515B, and LN₂) with cluster-robust statistics over genuinely independent start states.
Works cited
final bl ml .pdf
unknown_url
DiffusionNFT: Online Diffusion Reinforcement with Forward Process, https://arxiv.org/html/2509.16117v2
Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models, https://arxiv.org/abs/2409.08861
Directly Fine-Tuning Diffusion Models on Differentiable Rewards, https://arxiv.org/abs/2309.17400
A General Framework for Inference-time Scaling and Steering of, https://icml.cc/virtual/2025/poster/45673
[Literature Review] NUCLEUS-MoE: Unified Model of Pool Boiling, https://www.themoonlight.io/en/review/nucleus-moe-unified-model-of-pool-boiling-for-liquid-cooling
wasserstein-tilted-flow-maps/WTF at explainx - GitHub, https://github.com/wasserstein-tilted-flow-maps/WTF?ref=explainx
Official codes for the paper "GARDO: Reinforcing Diffusion Models, https://github.com/tinnerhrhe/GARDO
Dynamics Stable Learning by Invariant Measure for Chaotic Systems, https://raw.githubusercontent.com/mlresearch/v235/main/assets/schiff24b/schiff24b.pdf
Inductive biased-deep reinforcement learning methods for flow control, https://pubs.aip.org/aip/pof/article-pdf/doi/10.1063/5.0276738/20620007/077189_1_5.0276738.pdf
DiffusionNFT: Online Diffusion Reinforcement with Forward Process, https://www.alphaxiv.org/abs/2509.16117
ReAl: Refine neural operators via aligning dynamical flow - arXiv, https://arxiv.org/html/2610.20369v1
GARDO: Reinforcing Diffusion Models without Reward Hacking, https://openreview.net/pdf/5f122c83c8b15452748734c594095e84934faf3f.pdf
OP-GRPO: Efficient Off-Policy GRPO for Flow-Matching Models, https://www.alphaxiv.org/abs/2604.04142
GARDO: Reinforcing Diffusion Models without Reward Hacking, https://www.semanticscholar.org/paper/GARDO%3A-Reinforcing-Diffusion-Models-without-Reward-He-Ye/19c853e8ce575e76514e7d55513986cb3a48c886
GitHub - HPCForge/BubbleML: A multiphase multiphysics dataset, https://github.com/HPCForge/BubbleML
Bubbleformer: Forecasting Boiling with Transformers - NIPS, https://papers.neurips.cc/paper_files/paper/2025/file/18d2e6c115da385ff6a7ac53655ae95e-Paper-Datasets_and_Benchmarks_Track.pdf
hpcforge/Bubbleformer - Hugging Face, https://huggingface.co/hpcforge/Bubbleformer
Bubbleformer: Forecasting Boiling with Transformers - GitHub, https://github.com/HPCForge/Bubbleformer
Flow-GRPO: RL for Text-to-Image Models - Emergent Mind, https://www.emergentmind.com/papers/2505.05470
Directly Fine-Tuning Diffusion Models on Differentiable Rewards, https://openreview.net/forum?id=1vmSEVL19f
Directly Fine-Tuning Diffusion Models on Differentiable Rewards, https://www.paulvicol.com/pdfs/DirectRewardFinetuning_ICLR_2024_Poster.pdf
WTF?! Simulation-Free Reinforcement Learning with Wasserstein, https://openreview.net/pdf/f0d1c75254a128369df342d968f2fed0cab727a1.pdf
Carnegie Mellon at NeurIPS 2026 – Machine Learning Blog, https://blog.ml.cmu.edu/2026/12/06/carnegie-mellon-at-neurips-2026/
WTF Flow Maps: RL Fine-Tuning With 280x Less Compute, https://explainx.ai/blog/wtf-wasserstein-tilted-flow-maps-simulation-free-rl-280x-less-compute-neurips-2026
What is NeurIPS 2026 asking? | Bibby, https://trybibby.com/questions/neurips_2026/questions/flow-matching-4
Yuxuan Fan · Lean 4 Verified Papers - Qedum, https://qedum.org/author/Yuxuan%20Fan
GARDO: Reinforcing Diffusion Models without Reward Hacking, https://tinnerhrhe.github.io/gardo_project/
[ICML 2025] SafeDiffCon is a diffusion model for safe PDE Control., https://github.com/AI4Science-WestlakeU/safediffcon
DiffPhyCon: A Generative Approach to Control Complex Physical, https://www.researchgate.net/publication/397200245_DiffPhyCon_A_Generative_Approach_to_Control_Complex_Physical_Systems
Jean Rabault - dblp, https://dblp.org/pid/186/8604
Automating Turbulence Modeling by Multi-Agent Reinforcement, https://arxiv.org/abs/2005.09023
Closure Discovery for Coarse-Grained Partial Differential Equations, https://raw.githubusercontent.com/mlresearch/v280/main/assets/bassewitz25a/bassewitz25a.pdf
Automating Turbulence Modeling by Multi-Agent Reinforcement, https://arxiv.org/html/2005.09023
[2501.06848] A General Framework for Inference-time Scaling and, https://arxiv.org/abs/2501.06848
A General Framework for Inference-time Scaling and Steering of, https://proceedings.mlr.press/v267/singhal25b.html
A General Framework for Inference-Time Scaling and Steering of, https://raw.githubusercontent.com/mlresearch/v267/main/assets/singhal25b/singhal25b.pdf
A General Framework for Inference-time Scaling and Steering of, https://arxiv.org/html/2501.06848v1
Solver-Guided On-Policy Post-Training Framework for PDE, https://neurips.cc/virtual/2026/poster/151443
Solver-Guided On-Policy Post-Training Framework for PDE, https://www.scholar-inbox.com/paper/Wei2026NeurIPS_Solver_as_Teacher_Solver
WTF?! Simulation-Free Reinforcement Learning with Wasserstein, https://arxiv.org/abs/2609.27033
NeurIPS 2026 Wednesday 12/9, https://neurips.cc/virtual/2026/loc/sydney/day/12/9
GARDO: Reinforcing Diffusion Models without Reward Hacking, https://neurips.cc/virtual/2026/poster/150985
GARDO: Reinforcing Diffusion Models without Reward Hacking - arXiv, https://arxiv.org/abs/2512.24138
DiffusionNFT: Online Diffusion Reinforcement with Forward Process, https://arxiv.org/abs/2509.16117
DiffusionNFT: Online Diffusion Reinforcement with Forward Process, https://tldr.takara.ai/p/2509.16117
ReAl: Refine neural operators via aligning dynamical flow - arXiv, https://arxiv.org/abs/2610.20369
ReAl: Refine neural operators via aligning dynamical flow - arXiv, https://arxiv.org/pdf/2610.20369
Directly Fine-Tuning Diffusion Models on Differentiable Rewards, https://www.scholar-inbox.com/paper/Clark2024ICLR_Directly_Fine_Tuning_Diffusion.pdf
Computer Science - arXiv, https://www.arxiv.org/list/cs/pastweek?skip=885&show=1000
Research Group Nils Thuerey - MCML, https://mcml.ai/research/groups/thuerey/
Dynamics Stable Learning by Invariant Measure for Chaotic Systems, https://arxiv.org/html/2402.04467v2
MAgNet: Mesh Agnostic Neural PDE Solver - Proceedings.com, https://www.proceedings.com/content/068/068431-2317open.pdf
Vectorized Conditional Neural Fields: A Framework for Solving Time, https://raw.githubusercontent.com/mlresearch/v235/main/assets/hagnberger24a/hagnberger24a.pdf
Dynamics Stable Learning by Invariant Measure for Chaotic Systems, https://arxiv.org/abs/2402.04467
Learning latent dynamics for partially observed chaotic systems, https://digital.csic.es/handle/10261/225829
NUCLEUS-MoE: Unified Model of Pool Boiling for Liquid Cooling, https://arxiv.org/abs/2605.27722
Aparna Chandramowlishwaran - DBLP, https://dblp.org/pid/42/5990
NUCLEUS-MoE: Unified Model of Pool Boiling for Liquid Cooling, https://arxiv.org/html/2605.27722v1
(HB-ARFM) History-Bootstrapped Flow Matching for Inverse Boiling, https://arxiv.org/abs/2606.00349
(HB-ARFM) History-Bootstrapped Flow Matching for Inverse Boiling, https://dblp.org/rec/journals/corr/abs-2606-00349
Aparna Chandramowlishwaran - ORCID, https://orcid.org/0000-0003-0840-4192
Achieving Accurate Long Rollouts with Neural PDE Solvers - arXiv, https://arxiv.org/abs/2308.05732
Bubbleformer: Forecasting Boiling with Transformers - arXiv, https://arxiv.org/html/2507.21244
BubbleID: A deep learning framework for bubble interface dynamics, https://par.nsf.gov/biblio/10712576