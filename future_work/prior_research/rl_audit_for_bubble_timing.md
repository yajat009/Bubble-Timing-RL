# Weight-space RL will not fix timing by Dec 11: run the revised Exp 8 as calibration, publish the audit

Audit memo for Yajat. Written Dec 8, 2026, about 11 AM Pacific. Final paper due Dec 11, 2026, 11:59 PM Pacific.

Tags used throughout. **[Measured]** means a number from the repo (results files, scripts). **[Literature]** means a cited paper. **[Estimate]** means my own calculation or judgment. Several cited papers are late-2026 arXiv preprints (IDs 2608.xxxxx to 2611.xxxxx). They were read through alphaXiv, they are recent, and most are not yet peer reviewed.

Terms, defined once. *Rising ratio* is the emulator's rising-bubble count divided by the simulation's count (1.0 is correct). *Frozen ratio* is the same ratio for the frozen departure detector. *Heat-flux W1* is the Wasserstein-1 distance between emulator and simulation wall heat-flux distributions. *Reliability* is how much of a reward's spread is repeatable rather than luck. *MDE* (minimum detectable effect) is the smallest true effect a test finds 80% of the time. *CEM* is the cross-entropy method, a simple population search over a few numbers. *SMC* is sequential Monte Carlo: run several rollouts, score them at checkpoints, copy the good ones and drop the bad ones. *Twall* is wall temperature. *GPU-h* is GPU-hours.

## 1. Verdict

RL in weight space will not fix rising-bubble timing before Dec 11. The reward is mostly luck (half-split reliability 0.26-0.31), the budget is 384 reward calls, and published successes use 10 to 10,000 times more on far cleaner rewards. [Measured; Literature]

The Exp 7 verdict is sound if worded as "no reward beat a shuffled-reward control over 6 seeds, at an MDE of about 0.2 in ratio units". It is not evidence that rewards can never work. [Estimate]

The revised Exp 8 plan is worth running with four changes: add a noisy-amplitude arm to Step 1, fix the random-number bug in Step 2, add a frozen-detector gate, and compare Step 2 to a plain grid search. Drop Step 3. [Measured; Estimate]

The deficit lives in the backbone's bubble physics (fewer, larger, merged bubbles), not in timing. So the best method bets are no-training fixes: region-wise noise, Sussman reinitialization, and chunk SMC. [Measured; Literature]

The paper's backbone should be bets 4 and 1: a validated rising-count metric, released labeled clips, and the finding that snapshot metrics rank emulators opposite to event counts. These cost CPU and human time, not GPU. [Estimate]

## 2. Audit of the Exp 7 verdict

### What Exp 7 measured

Exp 7 post-trained a residual flow-matching head (3.9M parameters, 128x128, 8-step ODE sampler) on a frozen Bubbleformer-S. The update is a DiffusionNFT-style weighted loss in `scripts/posttrain_v2.py`. Each run used groups of 8 rollouts from one start, 500-frame rollouts (100 bundles), 32 kept steps, 48 iterations, beta 0.5, EMA 0.5, lambda_sup 0.02, and lambda_ref 0.01. That is 384 reward evaluations per run. [Measured]

Averaged over Twall 97 and 107 and 6 seeds, the change in rising ratio versus tuned noise was as follows. [Measured]

| Arm | Strict detector | Height 2 | Notes |
|---|---|---|---|
| Shuffled reward | +0.087 (bootstrap +0.007 to +0.174) | +0.076 | positive mean comes from 2 of 6 seeds |
| Rise reward | -0.014 | -0.027 | heat-flux W1 3.99x baseline |
| Rise-local reward | +0.029 | +0.045 | |
| R3d reward | +0.026 | +0.019 | |

The most telling number is on training data. The rise arm changed its own training rising ratio by -0.04 +- 0.08. The shuffled arm changed it by +0.04 +- 0.02. The reward did not move the quantity it rewarded. [Measured]

### Why the null is expected

Within a group, the correlation between the two halves of a rollout is 0.26 for rising and 0.31 for frozen (`results/diagnostics/rl_signal.md`). By the Spearman-Brown formula, full-rollout reliability is at most about 0.41-0.47. Between-rollout std/mean is 0.12. So most of the reward spread inside a group is chaotic luck. [Measured; Estimate]

Group-normalized advantages turn that luck into unit-size weights. "Luck Is Not Skill" shows this exactly: with std-normalized advantages, noise-only variation receives full-scale advantages, and in a G=8 example one flipped grade gives that rollout -2.47 and every sibling +0.35 "entirely due to grading noise" ([Luck Is Not Skill, arXiv 2609.24144](https://arxiv.org/abs/2609.24144)). [Literature]

Power is also low at the rollout level. The chance of detecting a 10% deficit from one 500-frame rollout is 0.35-0.41. With 1000 frames it is 0.62-0.80. [Measured]

### Three problems with the statistics

**(a) The bootstrap intervals are too narrow.** A percentile bootstrap over 6 seeds, even by exact enumeration, is anti-conservative. Colas et al. measured a false-positive rate near 10% (nominal 5%) for the bootstrap at small n and advise against it below about 20 samples ([Colas et al. 2018, arXiv 1806.08295](https://arxiv.org/abs/1806.08295)). Henderson et al. showed that two 5-seed splits of one algorithm can look like different algorithms ([Henderson et al., arXiv 1709.06560](https://arxiv.org/abs/1709.06560)). [Literature]

Use a paired t-test on per-seed differences against the same-seed shuffled run, plus a sign test. Note that a two-sided sign test with n=6 reaches p<0.05 only at 6 of 6 seeds (p=0.031). [Estimate]

**The MDE is about 0.2.** The seed-to-seed sd of the paired change is about 0.14. For a paired t-test at 80% power, alpha 0.05, n=6: MDE = (2.571 + 0.920) x 0.14 / sqrt(6), which is about 0.20 in ratio units. The current deficit at Twall 97 is about 0.45 (tuned noise 0.55). So Exp 7 could have caught an effect that closes about half the gap. It could not catch a 0.05-0.10 effect. [Estimate]

**(b) Shuffled is not a true zero.** The shuffled arm still applies the update. It injects noise and drifts the head. So shuffled-minus-baseline need not be zero, and its +0.087 came from 2 of 6 seeds. The true zero is a no-update arm, which is the tuned-noise baseline evaluated with the same evaluation seeds. Report each reward arm against both. If the tuned-noise baseline was not evaluated on the same evaluation seeds, run it (about 6 GPU-h). [Measured; Estimate]

**(c) The "held-out" metrics are not independent.** Kendall tau between the rising and strict detectors is 0.99 at Twall 97 and 0.89 at 107. Strict and height-2 are almost the training reward itself. The frozen detector (tau 0.37-0.44 with rising) and heat flux are the only independent checks. [Measured]

### What to keep

The wording "over 6 seeds, no reward beat a random-reward control" is safe. Add the MDE and the paired test. Add a Holm correction across the 3 rewards. Do not call the shuffled +0.087 a finding. Under a paired t-test it is likely not significant, and it is drift from the update, not a reward effect. [Estimate]

The CPU reanalysis takes about 30 minutes. Do it today.

## 3. Audit of the revised Exp 8 plan

### Step 1: positive control (Exp 8A)

**Plan.** Reward residual amplitude and vapor fraction, with a shuffled control, 3 seeds each, about 1.5 GPU-h per run (9 runs, about 13.5 GPU-h). [Measured]

**Assessment.** This is the right idea. Positive controls are standard: reward something the update should be able to move, with the same code path, and change only the reward ([Luck Is Not Skill](https://arxiv.org/abs/2609.24144); [ReAl, arXiv 2610.20369](https://arxiv.org/abs/2610.20369)). But amplitude is almost noiseless. If it passes, you learn the pipeline works. You do not learn that low reward reliability caused the Exp 7 null. [Literature; Estimate]

**Change 1: add a noisy-amplitude arm.** Use the amplitude reward plus Gaussian noise sized so its reliability matches the rising reward (about 0.3-0.46). For a target reliability rho, add noise with sd = sd_between x sqrt((1 - rho) / rho). For rho = 0.4 that is about 1.22 times the between-rollout sd of the clean amplitude reward. Measure sd_between from the first iteration's group. Cost: 3 runs, about 4.5 GPU-h. [Estimate]

This gives a dose-response test. Expected order of success: amplitude (high reliability) > vapor (medium) > noisy amplitude (rising-like).

**Change 2: fix the pass rule today.** Pass means the arm beats its same-seed shuffled run on its own training reward in 3 of 3 seeds, and the mean paired gain exceeds twice the shuffled arm's seed sd. [Estimate]

**Reading the result.** If clean passes and noisy fails, low reliability explains Exp 7. Then larger groups cannot fix it before Dec 11, because published methods need 10^3 to 10^4 or more reward calls even with clean rewards (Section 4). If clean fails too, the update or its hyperparameters are broken. Then Exp 7 says nothing about rewards, and the paper should say so. Either way, stop weight-space RL for this paper.

### Step 2: 4-parameter CEM noise search (Exp 8B)

**Plan.** `scripts/scale_search_v2.py` runs CEM with 12 candidates, 6 training Twall (90, 94, 98, 102, 106, 110; 97 and 107 held out), one 1000-frame rollout each, 8 generations, elite 4. Score = -(|rising ratio - 1| + 0.25 x heat-flux W1 / std), capped. The comparison is against a shuffled-score CEM. Budget about 54 GPU-h. [Measured]

**Issue (i): the common-random-numbers claim is false.** The code comment says candidates share random numbers. But `torch.manual_seed` is set once per batch of 8 jobs, and a batch mixes candidates and Twalls. So candidates see different noise, and selection is noisier than intended. [Measured]

Fix: seed per (generation, Twall), and run every candidate at that Twall with the same seed. Common random numbers remove the shared-noise term from candidate differences ([Luck Is Not Skill](https://arxiv.org/abs/2609.24144)). The flow is chaotic, so trajectories will decorrelate after some frames and the gain will be partial. Measure it: compare the variance of candidate differences with paired and unpaired seeds in generation 1. [Literature; Estimate]

**Issue (ii): no frozen-detector gate.** The search can raise amplitude toward the "rescaled" setting. That setting reaches rising 0.66 but frozen ratio 1.44, an overshoot. It would still score well. [Measured]

Fix: make the score -infinity (or a large penalty) unless frozen ratio is within 0.8-1.25 and heat-flux W1 is at most 1.5x tuned noise. [Estimate]

**Issue (iii): the shuffled CEM is a weak baseline.** Shuffled CEM is a random walk. If rising responds to amplitude at all, real CEM beats it almost by construction. The informative baseline is a cheap deterministic grid over the same numbers, scored on rising with the same gate. That baseline is not RL. So frame 8B honestly as *reward-driven calibration*, not RL. [Estimate]

Lean version: drop the shuffled CEM. Run real CEM with 6 generations (about 27 GPU-h). Run a grid over amplitude a and Twall slope b with the other two parameters fixed, 4 x 3 configs x 6 training Twall x 1 rollout (about 9 GPU-h). [Estimate]

**Issue (iv): the Twall slope b is the interesting part.** At Twall 85 every noisy method overshoots rising 2-3x (tuned noise 2.95). A slope can lower noise at low Twall and raise it at high Twall. That might cut the overshoot. Report Twall 85 and 117 as secondary held-out checks. [Measured; Estimate]

**Winner's curse.** CEM picks the best of many noisy scores. Re-evaluate the final elite mean on fresh seeds before comparing. Never use 97 or 107 for selection. [Estimate]

### Step 3: bigger-batch RL (groups of 24)

**Plan.** Groups of 24, about 3x cost per run, about 4.5 GPU-h each, many runs. [Measured]

**Recommendation: drop before Dec 11.** G=24 matches Flow-GRPO's stable size, where G=6 and G=12 collapsed ([Flow-GRPO, arXiv 2505.05470](https://arxiv.org/abs/2505.05470)). But tripling the group raises the reward budget from 384 to about 1,150 calls. That is still 1-2 orders below DDPO (20k-50k queries) ([DDPO, arXiv 2305.13301](https://arxiv.org/abs/2305.13301)). It does nothing for reliability, which is a property of the reward. [Literature; Estimate]

List it as future work, combined with the fixes in Section 4.

## 4. Can RL help here at all?

### The mechanism says not with this reward

Three conditions must hold for reward post-training to work.

**First, the reward must be a repeatable function of the sample.** In every published success it is. Image rewards are deterministic given the image. ReAl, the closest precedent, uses the same DiffusionNFT update on a PDE surrogate, but its reward is negative MSE against ground truth over 5 blocks of 10 frames, and it ran 10,000 steps ([ReAl](https://arxiv.org/abs/2610.20369)). Here the reward is a count over 500 chaotic frames with reliability about 0.4. [Literature; Measured]

**Second, the budget must be large.** [Literature]

| Method | Reward calls or samples | Group size |
|---|---|---|
| This project, Exp 7 | 384 per run | 8 |
| DDPO | 20k-50k queries ([DDPO](https://arxiv.org/abs/2305.13301)) | 256 per iteration |
| DiffusionNFT | about 1,152 per iteration, 150-1,600 iterations ([DiffusionNFT, arXiv 2509.16117](https://arxiv.org/abs/2509.16117)) | 24 |
| Flow-GRPO | more than 5k steps ([Flow-GRPO](https://arxiv.org/abs/2505.05470)) | 24 |
| WeatherCraft | 3,200 trajectories for a +0.0055 CSI gain ([WeatherCraft, arXiv 2611.25570](https://arxiv.org/abs/2611.25570)) | 8 |
| ReAl | 10,000 steps x 4 trajectories ([ReAl](https://arxiv.org/abs/2610.20369)) | 4 |

Even WeatherCraft, with many more trajectories and a ground-truth-anchored reward, got a tiny gain that needed 128 test starts and paired block-bootstrap intervals to show. [Literature]

**Third, the policy's own randomness must explore the direction the reward wants.** A KL-type tilt only reweights outcomes the base model already produces ([WTF?! Wasserstein-Tilted Flow Maps, NeurIPS 2026, OpenReview](https://openreview.net/forum?id=hvPxti2lt3)). The ES-versus-policy-gradient analysis adds that there is "no reward gradient" when the base model almost never produces the target behavior ([Dimension Is Free, Horizon Is Not, arXiv 2611.29795](https://arxiv.org/abs/2611.29795)). [Literature]

Here the head's randomness is i.i.d. residual noise. The coverage data say that noise does not explore the needed direction. [Measured]

### The coverage data locate the deficit in the backbone

Rising ratio at Twall 97 (height 1) is 0.36 for the head alone, 0.55 for tuned noise, and 0.66 for the full-size "rescaled" residual. But "rescaled" has frozen ratio 1.44, an overshoot. The L ensemble gives 0.25 and S gives 0.29-0.30. The best of any method is about 0.65. At Twall 85 every noisy method overshoots rising 2-3x (tuned 2.95). [Measured]

So a global amplitude knob trades frozen overshoot and Twall-85 overshoot for rising. It cannot reach rising near 1 at Twall 97 without breaking other counts. [Measured]

Bubble shape tells the same story. Rising wait time is 15 frames in the simulation, 55 for S, and 28 for tuned noise. Median bubble area is 44 cells in the simulation, 85 for S, and 63 for tuned noise. The emulator makes fewer, larger, merged bubbles. The problem is interface dynamics, not the timing of a correct bubble population. [Measured]

The literature fits. Bubbleformer's authors describe attention acting as a low-pass filter on sharp interfaces ([Bubbleformer, arXiv 2507.21244](https://www.alphaxiv.org/abs/2507.21244)). NUCLEUS-MoE found that signed-distance-function drift corrupts regions away from interfaces, and fixed it with a few Sussman reinitialization steps after every inference step ([NUCLEUS-MoE, arXiv 2605.27722](https://www.alphaxiv.org/abs/2605.27722)). The Kolmogorov audit in the separate repo found no rate deficit, so the deficit is specific to boiling. [Literature; Measured]

### Where reward-driven methods can still help

Low-dimensional search fits this regime. The ES analysis says policy gradients pay for effective horizon while evolution strategies pay for effective dimension. With a horizon of hundreds of chaotic frames and only a few knobs, search over the knobs is favored ([arXiv 2611.29795](https://arxiv.org/abs/2611.29795)). That is Exp 8B. It is calibration, but it is the right tool. [Literature; Estimate]

If weight-space RL is retried after Dec 11, use these fixes. Drop std-normalization and use leave-one-out baselines ([Luck Is Not Skill](https://arxiv.org/abs/2609.24144); [GARDO, NeurIPS 2026, OpenReview](https://openreview.net/forum?id=dmPzzDSb7m)). Branch rollouts from a shared mid-rollout state and reward only the window after the branch ([WeatherCraft](https://arxiv.org/abs/2611.25570)). Shorten the reward window toward the horizon you evaluate on ([ReAl](https://arxiv.org/abs/2610.20369)). If a solver can restart from emulator states, dense on-policy supervision gives far more signal per rollout than a scalar count ([Solver-as-Teacher, arXiv 2611.37497](https://arxiv.org/abs/2611.37497)). [Literature]

## 5. The four breakthrough bets

Ranking: bets 4 and 1 first (paper backbone, cheap, high certainty), then bet 2 (most likely to raise rising without overshoot), then bet 3 (SMC as an upper bound), with RL last. [Estimate]

Cost unit: E = one evaluation of a fixed head configuration = 4 rollouts x 2 Twall, about 1 GPU-h on HPC3 free-gpu. One 1000-frame rollout is therefore about 0.125 GPU-h. [Measured; Estimate]

### Bet 4: release labeled clips and the rising-count metric as a benchmark

**What it is.** Release the 40 labeled clips, both label sets, the frozen detector, and a script for the detector-free rising count. Frame the contribution as an event-rate check for boiling emulators.

**Evidence for.** No benchmark checked reports event rates or waiting times. BubbleML 2.0 and Bubbleformer use heat-flux distributions, Eikonal error, and vapor volume ([Bubbleformer](https://arxiv.org/html/2507.21244v1)). The Well uses VRMSE ([The Well, arXiv 2412.00568](https://arxiv.org/html/2412.00568v2)). APEBench uses nRMSE variants ([APEBench, arXiv 2411.00180](https://arxiv.org/html/2411.00180v1)). Weather benchmarks like ExtremePhysBench score events but not emulator event frequency ([ExtremePhysBench, arXiv 2611.35005](https://arxiv.org/pdf/2611.35005)). In the repo, snapshot metrics rank emulators opposite to events: Kendall tau of rising versus heat-flux W1 is -0.20 / -0.06, and versus vapor fraction -0.65 / -0.39. [Literature; Measured]

**Evidence against.** The rising count itself is not validated against labels. Exp 1's label gate did not pass: rollout precision was 0.50-0.70. The two human label sets agree only at F1 0.73 (simulation) and 0.60 (rollout). The detector versus set 2 scores 0.75 / 0.76. So the detector is at human-agreement level, and the labels are noisy. A novelty claim also needs a targeted search ("bubble departure frequency neural operator", "nucleation frequency surrogate"). [Measured; Literature]

**Cheapest gating test.** Yajat labels rising events on the 40 clips (1-2 h human). Score rising count against labels with one-to-one matching within a tolerance of tau frames. Report F1 as a curve over tau = 0, 1, 2, 4, 8, as onset-detection work does ([mir_eval onset](https://mir-eval.readthedocs.io/latest/api/onset.html); [DCASE metrics, arXiv 2010.13648](https://arxiv.org/pdf/2010.13648)). Also report count-level agreement per clip (Bland-Altman or ICC), because counts can agree when exact times do not. [Literature; Estimate]

**Compute.** 0 GPU-h. CPU about 1 h. Human 2-3 h (labeling plus a 30-minute novelty search).

**Pass / kill.** Pass if rising-count F1 at tau = 4 is within the human band (0.60-0.73 or better) and per-clip counts correlate at r >= 0.8 with labels. Kill the "validated" wording, not the release, if it fails: release the clips and state the agreement numbers as a limitation. [Estimate]

Caveat: Yajat labeling his own metric is a bias risk. Label blind to which method made each clip.

### Bet 1: rewards tied to validated heat-carrying events, with heat-flux and vapor gates

**What it is.** Count a rising event only if it is accompanied by a wall heat-flux pulse and a vapor-volume change in a window around it. Use the gated count as a reward.

**Evidence for.** The rise reward made heat flux 3.99x worse, so an ungated count invites reward hacking. Reward hacking is well documented when rewards lack anchors: DDPO's counting reward produced written text instead of animals ([DDPO](https://arxiv.org/abs/2305.13301)). GARDO uses auxiliary evaluators to gate regularization ([GARDO](https://openreview.net/forum?id=dmPzzDSb7m)). NUCLEUS-MoE uses vertical-velocity tails as a continuous proxy for fast-rising bubbles ([NUCLEUS-MoE](https://www.alphaxiv.org/abs/2605.27722)). [Measured; Literature]

**Evidence against.** As a training reward it inherits the same low reliability. Gating removes events, so counts get smaller and relative noise likely grows. ReAl found physics-statistic rewards did not reliably improve their own metric ([ReAl](https://arxiv.org/abs/2610.20369)). [Literature; Estimate]

**Recommendation.** Before Dec 11, use bet 1 as a metric and as the selection gate in 8B and SMC, not as an RL reward.

**Cheapest gating test.** On existing simulation and rollout files, compute the gated count. Check three things on CPU. Its half-split reliability against the raw count. Its agreement with the new labels (does gating raise precision?). Whether it ranks the rise arm, which hurt heat flux, below tuned noise. [Estimate]

**Compute.** 0 GPU-h. CPU about 2 h of coding plus minutes of runtime.

**Pass / kill.** Pass if gated precision against labels beats raw by at least 0.05 and reliability does not fall. Kill the gate as a metric if precision does not improve. Kill it as an RL reward for this paper regardless.

### Bet 2: fix coverage first

**What it is.** Change where the noise goes and clean the interface, with no training. Two arms. (a) Region-wise noise: one scale near the heater, one in the bulk (2 parameters). (b) Sussman reinitialization of the distance field after every step, as NUCLEUS-MoE does. Both combine with tuned noise. [Literature]

**Evidence for.** A single global knob cannot hit rising and frozen targets at once (Section 4). Weather ensembles control spread with scale- and level-dependent noise, not a single scalar ([GenCast, arXiv 2312.15796](https://www.alphaxiv.org/abs/2312.15796)). NUCLEUS-MoE showed test-time reinitialization beat every Eikonal-loss weight on max error ([NUCLEUS-MoE](https://www.alphaxiv.org/abs/2605.27722)). Bigger merged bubbles point to necks that fail to pinch off, which interface cleanup could affect. [Measured; Literature; Estimate]

**Evidence against.** No paper shows either fix changes bubble event counts. Reinitialization could also smooth thin necks and make merging worse. This is a hypothesis. [Estimate]

**Cheapest gating test.** First, a CPU support diagnostic on existing tuned-noise rollouts: what fraction of 50-frame chunks have a simulation-like rising count? This tells you whether any noise-based method has the outcomes it needs. Then GPU pilots, 1 seed. Region noise: a 3 x 3 grid on 2 training Twall with 2 rollouts each (about 4.5 GPU-h), then the best config at 97/107 (1 E). Sussman: tuned noise plus reinit at 97/107 (1-2 E). [Estimate]

**Compute.** About 7.5 GPU-h free-gpu. About 3 h coding.

**Pass / kill.** Advance an arm if rising at Twall 97 rises by at least 0.1 over tuned noise with frozen ratio in 0.8-1.25 and heat-flux W1 at most 1.5x. Kill if rising does not move or frozen leaves the band.

### Bet 3: non-RL event matching with chunk SMC

**What it is.** Run N = 8 rollouts in parallel. Every chunk of 20-50 frames, weight each particle by exp(lambda x rising count in the chunk), resample when the effective sample size drops, and continue. History tensors travel with the particle. Tune lambda on training Twalls. This acts on the emulator's time steps, not inside the ODE sampler, so the deterministic sampler is not a problem. [Literature; Estimate]

**Evidence for.** Feynman-Kac steering, a form of SMC, beats best-of-N at equal particle count on rare attributes, with arbitrary non-differentiable rewards: at 8 particles, 25.0% versus 5.0% for a rare text attribute ([Singhal et al. 2025, arXiv 2501.06848](https://www.alphaxiv.org/abs/2501.06848)). Rare-event SMC on a diffusion climate emulator gave 9x to 1,413x speedups over Monte Carlo ([DireSMC, arXiv 2610.08652](https://www.alphaxiv.org/abs/2610.08652)). [Literature]

**Evidence against.** SMC tilts toward more events. It does not target the correct rate. Resampling can only move weight among outcomes the particles already produce ([Howard and Nüsken, arXiv 2608.08770](https://www.alphaxiv.org/abs/2608.08770)), so it fails if coverage is poor. It needs a target rate at the held-out Twall; interpolate it from training Twalls. Genealogy collapse and side effects on heat flux and bubble size are real. It costs about N times a rollout. [Literature; Estimate]

**Framing.** Present it as an oracle-like upper bound: how far can selecting among the emulator's own outcomes go? It is calibration with simulation data.

**Cheapest gating test.** Same support diagnostic as bet 2. Then N = 8, 3 lambda values, 2 training Twall, 1 rollout each (48 rollouts, about 6 GPU-h). Then the chosen lambda at 97/107 (about 4 GPU-h). Report effective sample size, the bubble-size histogram, and heat flux. [Estimate]

**Compute.** About 10 GPU-h free-gpu. About 3 h coding.

**Pass / kill.** Pass if held-out rising is within 0.2 of 1.0 with frozen in 0.8-1.25 and heat-flux W1 at most 1.5x. Kill if effective sample size stays below 2 for most chunks, or if rising rises only through smaller spurious blobs (median area falls below simulation's 44 cells).

### Bet summary

| Bet | Role | GPU-h | CPU / human h | Certainty of a paper result |
|---|---|---|---|---|
| 4. Metric + labeled clips | backbone | 0 | 1 CPU, 2-3 human | high |
| 1. Gated heat-carrying events | metric and gate | 0 | 2 CPU | medium-high |
| 2. Region noise + Sussman | method | about 7.5 | 3 coding | medium |
| 3. Chunk SMC | upper bound | about 10 | 3 coding | medium |
| RL (Exp 8A only) | mechanism check | about 18 | 0 | high (either outcome is informative) |

All rows are [Estimate].

## 6. Schedule to Dec 11 with gates

All times Pacific. Compute is HPC3 free-gpu only. It is preemptible, and jobs resume from `state.pt`. Lambda is not a backup for post-training (Yajat's rule). The class allocation has 17 units left. Keep it for one emergency: G3 confirmation runs if the free-gpu queue stalls. [Measured]

**Wall-clock check.** From now to G4 is about 61 hours. The plan below needs about 85-100 GPU-h. That means an average of about 2 concurrent free-gpu jobs, after preemption losses. If the queue gives only 1, cut in this order: shuffled CEM (already dropped), grid baseline, region-noise grid size, then SMC lambda values. [Estimate]

**Submission order.** 8A (12 jobs) first, then fixed 8B, then the pilots, then the grid.

| Gate | When | Inputs | Decision rule (fixed today) |
|---|---|---|---|
| G0 | Dec 8, by 2 PM | none | Launch 8A with noisy-amplitude arm. Fix 8B seeding and add the frozen gate (about 1 h), launch by 4 PM. CPU: Exp 7 paired reanalysis, support diagnostic. Evening: label 40 clips. Write the G2 selection rule into the repo before any result arrives. |
| G1 | Dec 9, 9 AM | 8A results; labels | 8A pass rule from Section 3. Choose the RL story (low reliability or broken update). Kill Step 3 either way. Run bet 4 tolerance curves and bet 1 gated metric on CPU. |
| G1b | Dec 9, 6 PM | Sussman, region-noise, SMC pilots | Advance at most 2 arms that meet the bet pass rules. |
| G2 | Dec 10, 8 AM | 8B, grid, pilots | Winner must beat tuned noise on rising at Twall 97/107 by more than the MDE (about 0.2), with frozen ratio 0.8-1.25 and heat-flux W1 at most 1.5x. Tiebreak: Twall 85 overshoot. If none qualifies, the paper reports tuned noise as best and the methods as negative results. |
| G3 | Dec 10, 6 PM | confirmation | 3 fresh seeds of the winner at 97, 107, 85, 117. Paired against tuned noise on the same seeds. |
| G4 | Dec 10, 11:59 PM | all | Freeze experiments. No new runs. |
| Submit | Dec 11 | writing | Draft by 6 PM, figures final by 8 PM, submit by 10 PM (deadline 11:59 PM). |

### Compute budget

| Item | Hardware | GPU-h | Human h | Gate |
|---|---|---|---|---|
| Exp 7 paired reanalysis, MDE, Holm | CPU | 0 | 0.5 | G0 |
| Support diagnostic (chunk rising distribution) | CPU | 0 | 0.5 | G0 |
| Tuned-noise eval on matched seeds (only if missing) | free-gpu | 0-6 | 0 | G1 |
| 8A: amplitude, vapor, shuffled, 3 seeds each | free-gpu | 13.5 | 0 | G1 |
| 8A: noisy amplitude, 3 seeds | free-gpu | 4.5 | 0.5 | G1 |
| Labeling 40 clips, tolerance F1, novelty search | CPU + human | 0 | 3 | G1 |
| Bet 1 gated metric | CPU | 0 | 2 | G1-G2 |
| Sussman pilot | free-gpu | 2 | 1.5 | G1b |
| Region-noise pilot | free-gpu | 5.5 | 1.5 | G1b |
| Chunk SMC pilot | free-gpu | 10 | 3 | G1b |
| 8B fixed CEM, 6 generations | free-gpu | 27 | 1 | G2 |
| Grid baseline over a and b | free-gpu | 9 | 0.5 | G2 |
| G3 confirmation (non-SMC winner / SMC winner) | free-gpu (class units if stalled) | 6 / 24 | 0.5 | G3 |
| **Total** | | **about 77-101** | **about 14** | |

All GPU-h and human-h figures are [Estimate], built from the measured unit costs (8A about 1.5 GPU-h per run, 8B about 54 GPU-h as originally planned, E about 1 GPU-h).

## 7. What to say in the paper

### Safe claims

Bubbleformer-S produces about 0.3 of the simulation's rising bubbles at Twall 97. Tuned noise raises this to 0.55. A global noise amplitude cannot reach 1 without overshooting the frozen detector (1.44) and Twall 85 (2-3x). [Measured]

Snapshot metrics rank emulators opposite to event counts (Kendall tau -0.20 to -0.65). Standard boiling-emulator metrics therefore do not test departure timing. [Measured; Literature: [Bubbleformer](https://arxiv.org/html/2507.21244v1)]

The emulator's bubbles are fewer and larger (median area 63-85 versus 44 cells) with longer waits (28-55 versus 15 frames). The deficit is in interface dynamics. [Measured]

Over 6 seeds, no reward beat a shuffled-reward control. The test could detect effects of about 0.2 in ratio units. [Measured; Estimate]

The rollout reward has half-split reliability 0.26-0.31, and the run used 384 reward calls. Published reward post-training uses 1-4 orders of magnitude more, with deterministic or ground-truth rewards. [Measured; Literature]

The detector agrees with human labels about as well as two humans agree with each other (0.75 / 0.76 versus 0.60-0.73). [Measured]

The deficit does not appear in Kolmogorov flow, so it is specific to boiling. [Measured]

8B, if it works, is "reward-driven calibration of 4 noise parameters".

### Claims to avoid

"RL cannot fix event timing." Exp 7 only rules out effects above about 0.2 at this budget.

"The shuffled control improved rising." That is update drift from 2 seeds, and the bootstrap interval is anti-conservative.

"Strict and height-2 detectors independently validate the result." They correlate with the training reward at tau 0.89-0.99.

"The rising count is validated", unless bet 4's gate passes.

"First event-rate metric for SciML emulators." Say "we found no benchmark that reports it", and cite the targeted search.

"SMC or 8B fixes the physics." Both are calibration with simulation data.

Any 2026 preprint number not checked in its PDF.

## 8. Risks

**Queue risk.** Free-gpu is preemptible and shared. If fewer than 2 jobs run at once, the plan slips. Mitigation: the submission order and cut order above, `state.pt` resumes, and 17 class units held for G3. [Estimate]

**Bug risk in the 8B fix.** A seeding change can silently break common random numbers again. Check generation 1: candidates at the same Twall should share their first frames. [Estimate]

**Winner's curse and multiple comparisons.** Many arms, few seeds. Fix the G2 rule today, re-evaluate elites on fresh seeds, and use Holm correction. Hold the GPU type and software stack fixed, since a cross-hardware rerun moved one result by more than its treatment effect in "Luck Is Not Skill" ([arXiv 2609.24144](https://arxiv.org/abs/2609.24144)). [Literature; Estimate]

**Metric hacking.** SMC and region noise can create small spurious blobs that count as rising. Always report bubble-size histogram, frozen ratio, and heat flux next to rising. [Estimate]

**Label bias.** Self-labeling by the method's author. Blind the clips. [Estimate]

**Positive-control ambiguity.** If clean amplitude also fails, the mechanism story is weaker. Report it plainly; it still supports dropping RL. [Estimate]

**Writing time.** The paper is the deliverable. Freezing at G4 protects Dec 11 for writing. Do not start new runs on Dec 11. [Estimate]

**Preprint risk.** Several key citations (ReAl, Luck Is Not Skill, WeatherCraft, Dimension Is Free, DireSMC, Solver-as-Teacher) are late-2026 preprints read through alphaXiv. Cite them as preprints. [Literature]

### After Dec 11

Targets: ICLR 2027 workshops (suggested paper deadline about Feb 1, 2027) ([ICLR 2027 CFW](https://iclr.cc/Conferences/2027/CallForWorkshops)). ICML 2027 (abstract Jan 14, paper Jan 22, 2027) is too soon for a mature paper ([ICML 2027 dates](https://icml.cc/Conferences/2027/Dates)). NeurIPS 2027 Evaluations and Datasets track, estimated early May 2027 from the 2026 dates; it accepts audits and negative results and requires public data, Croissant metadata, and code ([NeurIPS 2026 E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)). Data-Centric Engineering accepts data papers on a rolling basis ([DCE author instructions](https://cambridge.org/core/journals/data-centric-engineering/information/author-instructions)). License the release CC BY 4.0 to match BubbleML 2.0 ([HF dataset card](https://huggingface.co/datasets/hpcforge/BubbleML_2/blob/main/README.md)).

## Conclusion

The project's most valuable result is not a method. It is a measurement: a free-running boiling emulator can pass every standard snapshot check while making too few, too large bubbles, and reward post-training at student scale cannot see the problem through the chaos. That turns Exp 7 from a failed method into evidence for the audit, as long as it is stated with its detection limit.

The compute plan follows from one asymmetry. A GPU-hour spent on RL buys a weak null. A human hour spent on labels buys the claim that makes the paper publishable, and a GPU-hour spent on no-training coverage fixes buys a real chance of moving the number. Spend accordingly.
