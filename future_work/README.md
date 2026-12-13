# Future work: fixing missing bubble rises in Bubbleformer

The locked Fork RL test (Dec 9, 2026) did not pass. Noise near the wall can only lower the rise rate, and the deficit sits in the
backbone itself: from the model's own states, 100–200 frames into a rollout, small and medium bubbles rise at only about a quarter
to a half of the simulation's rate within 30 frames. This folder collects the research on what to do next.

## Direction (Dec 10)

- **Next experiment:** a fixed correction that helps an attached bubble break away at the neck and keep rising, not another policy that adjusts random noise.
- **For Friday:** no new GPU runs. The paper leads with the finding that the emulator can look right frame by frame and still produce too few rising bubbles, and reports the tracker's uncertainty alongside that result.
- **After Friday, in order:**
  1. Validate the tracker against blind human labels, scoring with `strict=True`.
  2. Compare short forecasts from simulation states with forecasts from the model's own states. The locked test started from the model's own states, 100–200 frames into a rollout, so it cannot separate a one-step failure from errors that build up.
  3. Test the fixed neck-wall correction against the unchanged model, with the same starting states and noise. Check rise timing, bubble size and heat flux.
  4. If the correction works, keep it as the baseline. RL comes back only to test whether choosing when to apply it beats the fixed rule.

The plan stays under $100, at about $55–90 on a Lambda A100.

## Status (Dec 12)

Step 2 and the oracle tests have run: see [04_step2_results.md](04_step2_results.md). The deficit is already there one forecast from a true simulation state; pinch-off is near normal; the extra loss is mostly just-detached bubbles merging back into wall bubbles in the first predicted frame, about two-thirds of it caused by the noise head. The neck-cut correction (step 3) is deprioritized; a split-head test is running. Step 1 (tracker labels) is still open. Errata in 01–03 are listed at the end of [03_audit_claims_checked.md](03_audit_claims_checked.md).

**Update, Dec 12 evening:** no change of the noise head fixed the model's own rollouts (04, sections 5–7). The next step is a training plan, not yet approved and not run: [05_pushforward_plan.md](05_pushforward_plan.md). The clips for step 1 (tracker labels) are ready in `results/tracker_labels/`.

**For the write-up due Dec 13:** [06_summary_for_writeup.md](06_summary_for_writeup.md), one page with the findings, intervals, caveats and what was not done.

## Read in this order

1. [01_methods_to_fix_bubbleformer_rises.md](01_methods_to_fix_bubbleformer_rises.md) is the next-steps report. Read the revision box at the top and the revised plan near the end first. The rest ranks the candidate fixes by payoff against compute.
2. [02_external_audit_and_roadmap.md](02_external_audit_and_roadmap.md) is an outside audit of the RL pipeline with an RL-centred roadmap, kept as received.
3. [03_audit_claims_checked.md](03_audit_claims_checked.md) checks that audit against the repo and gives the Dec 10 status: the post-training bugs and the tracker's confirmation-window bug are fixed behind flags, and the start-state correction is confirmed.
4. [04_step2_results.md](04_step2_results.md) has the step 2 results (start-state test, oracle tests, re-contact split, head ablation) and what they change in the plan.

## Supporting material

- `research_notes/` holds the four research notes behind report 01:
  - training objectives
  - generative models and nucleation
  - physics and neck correction
  - diagnostics, other methods and compute
- `prior_research/` holds earlier reports that 01 builds on:
  - bubble departure timing methods
  - the RL audit of Dec 8
  - NeurIPS papers for bubble timing

## Caveats

- Most 2026 sources are preprints, and several were read only as abstracts.
- No published work measures bubble departures or event rates after any of the proposed fixes.
- All pass and kill thresholds are proposals.
- Links to files outside this repo (the Kolmogorov audit summary, the Lambda compute notes) point to the project's file store and are not included here.
