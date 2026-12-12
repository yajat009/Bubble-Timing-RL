# Checks of the external audit's claims

Checked on Dec 9, 2026 against this repo at commit `8f126ab` (status update for Dec 10 at the end), the Exp 5 training logs, and the locked Fork RL results.
The audit itself is in [02_external_audit_and_roadmap.md](02_external_audit_and_roadmap.md).

Verdicts:
- **Confirmed**: the code or logs show it.
- **Confirmed, with a caveat**: the code shows it, but the audit overstates or misdescribes its effect.
- **Reproduced**: an independent recomputation gives the same number.
- **Not checked**: plausible, but not verified here.

## Bugs and flaws in the RL pipeline

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | The DiffusionNFT update reuses the rollout's own noise `z0` instead of drawing fresh noise | **Confirmed, with a caveat** | `scripts/posttrain_v2.py:212-216` builds `z_tau = (1 - tau) z0 + tau z1` with `target = z1 - z0` from the stored `(noise, sample)` pairs that `run_rollout` keeps (`scripts/posttrain_common.py:101,111`). DiffusionNFT defines its loss with fresh forward noise, so this deviates from the method. Caveat: training on the coupled pair is a "reflow"-style target, not an invalid one. That it suppressed learning is the audit's inference. Its 66–72% variance figures come from its own toy model and were not reproduced. |
| 2 | Raising beta from 0.1 to 0.5 weakened the update, though the project called it "stronger" | **Confirmed** | `results/posttrain/RESULTS.md:87` describes "a stronger update: ... beta 0.5 (was 0.1)". The update mixes `(1 - beta) v_old + beta v` (`posttrain_v2.py:221-222`) and divides the loss by beta. The first gradient step does not depend on beta, but the equilibrium shift of `v` away from `v_old` scales as 1/beta. So 0.5 allows about 5× less movement than 0.1. The higher learning rate and the 4 passes per iteration offset part of this. |
| 3 | Residuals are predicted at 128×128 and bilinearly upsampled to 512×512, with no SDF reinitialization | **Confirmed, with a caveat** | `posttrain_common.py:104-105` (`interpolate(..., scale_factor=4, mode="bilinear")`). No reinitialization or Eikonal step exists anywhere in `scripts/`. Caveat: only the **residual** is coarse, and the backbone's own `dfun` stays at 512². The audit's "necks attenuated by 81%" therefore applies to what the head can *add*, not to the emulator's interface. In our 1D recomputation, how much a neck is attenuated depends on where it sits relative to the 4-cell blocks. A 2-cell half-width peak dropped to 0–0.62 of its value, and a 3-cell one to 1.0–1.62. The point holds: the head cannot make features narrower than about 4 fine cells. |
| 4 | Advantages are standardized by the group std | **Confirmed** | `posttrain_v2.py:190` and `:205`. The group size is 8 (`--group` default, line 41), not "G = 81" as the audit's text reads; that is a typo or copy error in the audit. It is standard GRPO practice. That it amplifies noise in low-spread groups is a fair concern. The 1.14–1.28× figure was not checked. |
| 5 | `TERM_CAP = 10` makes all 8 rollouts in a group equal, wasting updates | **Confirmed** | `posttrain_common.py:193-198`. In the Exp 5 logs, R3d had zero reward spread (reward −20 = 2 terms × cap) in **3, 11 and 2 of 48** iterations for seeds 0, 1 and 2. That matches the audit exactly. R2 and R4 had none. |
| 6 | Sampling uses 8 Euler steps, which shrinks sample spread | **Confirmed and reproduced** | `flow_matching_head.py:191-204` (`steps=8`). For a Gaussian target with the exact flow-matching velocity, 8 Euler steps give a std ratio of 0.85 at s = 1, 0.78 at s = 0.3 and 0.74 at s = 0.22. The audit gives 0.85 and 0.72. |
| 7 | The flow-matching loss is an unweighted L2 loss over all fields | **Confirmed** | `flow_matching_head.py:207-215` takes the mean over all channels, after per-field normalization. That this is why the `dfun` residual is under-dispersed is the audit's interpretation, consistent with the measured 0.17–0.32 RMS ratio. |
| 8 | The locked test's action space failed preflight; RL used noise in 65% of decisions; static − RL = −0.0049 | **Confirmed** | Fork RL locked results PDF (Sections 1, 6 and the noise-use text). |
| 9 | The tracker failed its gate; uncertain identities were 28% (static) and 45% (RL); the static error spans 0.0423–0.0784 over seeds | **Confirmed** | Fork RL locked results PDF (limits section, per-seed table). The 52% sham figure and the r = 0.94–0.98 seed correlations were not recomputed. |
| 10 | F(30) by size tercile (for example, 97 °C small: simulation 0.118, static 0.031) | **Confirmed** | Fork RL locked results, Appendix A. |
| 11 | Detector `MIN_AREA = 200` and a 10-frame debounce | **Not checked** in detail; consistent with the Exp 1 notes in `results/posttrain/RESULTS_EXP5_EXP6.md`. |
| 12 | Table 8 RVV of 0.05–0.38 against the paper's 2.66 and 2.32 | **Not checked** here; see `results/v2/`. The research in `01_...` also flags the RVV sign as a first diagnostic. |
| 13 | Reproducibility gaps (unpinned HF revision, no hash manifest) | **Not checked**; easy to fix whether or not it is true. |

Factual slips in the audit: "G = 81" (the group size is 8), "Bubbleformer-S 28.9M" (the paper and the research notes give 29.5M),
and "15 to 35 nucleation sites" (not checked; the site lists are in the BubbleML 2.0 JSON files).

## Citations

All 22 arXiv IDs in the audit point to real papers on the topic the audit describes. Titles were checked through Lacuna or alphaXiv, or the papers were already known:

- Checked by title or abstract:
  - 2609.27033 (WTF?!)
  - 2512.24138 (GARDO)
  - 2604.04142 (OP-GRPO)
  - 2610.20369 (ReAl)
  - 2611.25570 (WeatherCraft)
  - 2407.17822 (Jeon et al., invariant MARL for Rayleigh–Bénard)
  - 2604.14398 (Holme et al. This is rotating-detonation-engine control, not boiling or convection. The audit cites it only for "timescale separation", which is fair, but it is not a thermal-flow result.)
  - 2605.27722 (NUCLEUS-MoE)
  - 2606.00349 (HB-ARFM inverse boiling)
  - 2607.23667 (Winkler and Stoll, flow surrogates under time-varying BCs)
  - 2511.05467 (EventFlow boiling-regime classification, in *Droplet*)
  - 2308.05732 (PDE-Refiner)
  - 2309.01745 (Kohl et al., ACDM)
  - 2402.04467 (DySLIM)
- Known, not re-fetched: 2005.09023 (Novati et al.), 2304.02370 (Vignon et al.), 2309.17400 (DRaFT), 2409.08861 (Adjoint Matching), 2501.06848 (FK steering), 2505.05470 (Flow-GRPO), 2509.16117 (DiffusionNFT), 2610.06952 (Kolmogorov event-statistics study, also used in `01_...`).

Venues and numbers that could not be confirmed:
- WTF?! appears only as an arXiv preprint (Sep 2026). We could not confirm "NeurIPS 2026 Spotlight". The "280× less compute" figure matches its abstract.
- GARDO is listed as a NeurIPS 2026 poster, which matches the audit.

Not checked (cited by name with no ID): DRIFT, kCGM, CADA, ORW-CFM-W2, Align-DA, GenRM-Flow, "Topological Out-of-Domain Generalization", Solver-as-Teacher (Wei, Li and Thuerey), PRIME, MeanFlowNFT, FlowAWR, DiffusionART, Pref-GRPO and V-GRPO. Treat their specific numbers as unverified until the PDFs are read. Most of the quantitative claims inside the cited papers (for example FK steering raising an event rate from 0.3% to 69.7%) were also not re-checked.

## How the audit fits with the next-steps research

- **Where the two agree:** the deficit is in the backbone's pinch-off of small and medium bubbles, and it shows up within 30 frames of a true state. Undirected wall noise cannot fix it. Any new action or fix must first pass a "can it raise F(30)?" preflight.
- **Where the audit adds to `01_...`:**
  - The confirmed RL bugs (1, 2, 4, 5, 6) mean Exp 5–7 were not a clean test of RL as a method. They do not change the locked result, which tested a different action.
  - A mass-conserving neck-pinch actuator is the RL-side version of `01_...`'s inference-time neck surgery. Run the surgery first: it is cheaper and tells you whether pinching helps at all.
  - LoRA inside the backbone is a lighter way to do `01_...`'s fine-tune of S.
- **Where `01_...` would be more cautious:**
  - The audit's RL-heavy roadmap (WTF?!, GARDO, MARL, DRaFT) is mostly image-generation evidence with no event-rate results on PDEs.
  - Under the under-$100 budget, fix the cheap bugs and run the diagnostics and surgery before any new RL stack.
- **Cheap fixes worth making regardless** (no new compute):
  - fresh forward noise in the NFT loss;
  - beta back to about 0.1;
  - a smooth cap instead of the hard `TERM_CAP`;
  - 16–20 Heun steps instead of 8 Euler steps;
  - `dfun`-weighted loss.
  Do them before any further post-training run, so a negative result cannot be blamed on them.

## Status in the repo (Dec 10)

- **Post-training bugs fixed behind flags** (commit `ebe65fc`, merged in `e8ff44a`). `posttrain_v2.py` now defaults to:
  - fresh NFT noise;
  - beta 0.1;
  - no std normalization of advantages;
  - a smooth reward cap;
  - 16 Heun steps.

  `--legacy` reproduces the calibration run and Exp 5–8 exactly. That covers items 1, 2, 4, 5 and 6 above. The table of the new defaults is in `scripts/posttrain_args.py`, and the tests are in `tests/test_posttrain_fixes.py`.
- **Tracker confirmation-window bug: confirmed and fixed behind a flag** (commit `2dc8ac4`). Under the default (`strict=False`), `lifecycle.follow` skipped the vanish and absorb checks during the 3 confirmation frames. So a bubble that rose and then vanished or merged still counted as "rise". The locked Fork RL score used that default and stays as it was. New evaluations should use `strict=True`.
- **Locked test start states (raised by a later outside review): confirmed.** The fork parents are rollouts of the static tuned model saved 100, 150 and 200 frames after a true start (`fork_rl_v2.py`, `farm` mode). So the locked F(t) deficit was measured from the model's own mid-rollout states, not from simulation states. Report 01 was corrected on Dec 10 and now includes a direct start-state test.

## Errata found later (Dec 12)

A second line-by-line check of 01–03 against the repo and the cited papers found three errors. None changes a conclusion.

1. **FK steering (02).** 02 says Feynman-Kac steering "lifted a 0.3% event rate to 69.7%". The paper ([arXiv 2501.06848](https://arxiv.org/abs/2501.06848)) reports 0.3% → **64.7%** with k = 8 particles. 02 is kept as received; use 64.7%.
2. **"Live checkpoints" caveat (02, citation 17).** The current Hugging Face model card (`hpcforge/Bubbleformer`) does not carry this wording; it is a checkpoint list. It was either removed or misattributed. Do not quote it; record the checkpoint revision instead.
3. **Cannon et al. (01).** 2.2 λ is the tallest *spreading* 3D bubble (2.213 λ); the tallest *pinned* one is 2.642 λ. Fixed in 01. The 3.42 λ 2D comparison and the argument stand.

The same check settled items 11–13 above as true: `detect_departures.py` has `MIN_AREA = 200` and `DEBOUNCE_TIME = 1.0` (10 frames); the RVV gap is measured in `results/diagnostics/rvv_start_sweep.md`; the reproducibility gaps are listed in `results/fork_rl/RESULTS.md` §10. It also confirmed that HPCForge's `eikonal_loss` exists but training uses `LpLoss` only.
