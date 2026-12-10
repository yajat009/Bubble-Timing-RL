# Future work: fixing missing bubble rises in Bubbleformer

The locked Fork RL test (Dec 9, 2026) did not pass. Noise near the wall can only lower the rise rate, and the deficit sits in the
backbone itself: even from true simulation states, small and medium bubbles rise at only about a quarter to a half of the
simulation's rate within 30 frames. This folder collects the research on what to do next.

## Read in this order

1. [01_methods_to_fix_bubbleformer_rises.md](01_methods_to_fix_bubbleformer_rises.md) is the main next-steps report (Dec 9, 2026). It ranks the candidate fixes by expected payoff against compute and gives the first experiments with pass and kill rules. It was revised for a budget **under $100** on a Lambda A100 40 GB:
   - Step 0: CPU diagnostics, $0.
   - Step 1: oracle tests (does the model pinch off and lift a bubble from a true state?), about $6–12.
   - Step 2: inference-time neck surgery on the SDF, about $5–10.
   - Step 3: a three-arm fine-tune of S, about $25–40, followed by confirmation seeds, about $25–30.
2. [02_external_audit_and_roadmap.md](02_external_audit_and_roadmap.md) is an outside audit of the RL pipeline with an RL-centred roadmap, kept as received.
3. [03_audit_claims_checked.md](03_audit_claims_checked.md) checks that audit against this repo:
   - **confirmed:** the noise reuse in the NFT loss, the beta direction, the 128→512 bilinear residual, the std-normalized advantages, the `TERM_CAP` dead groups (3, 11 and 2 of 48 R3d iterations) and the 8-step Euler shrinkage;
   - **flagged:** the audit's slips, and the citations that could not be verified;
   - **compared:** the audit's roadmap against the next-steps report.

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
