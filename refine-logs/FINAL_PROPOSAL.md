# Proposal: where Bubbleformer-S loses bubble rises, and a fixed neck-wall correction

Source: `future_work/01_methods_to_fix_bubbleformer_rises.md` (revised plan, Dec 10) and `future_work/README.md`. This file restates that plan in the shape ARIS skills read (`/experiment-plan`, `/experiment-bridge`, `/auto-review-loop`). Where they differ, `future_work/` wins.

## Problem anchor

Bubbleformer-S looks right frame by frame but produces too few rising bubbles. In the locked Fork RL test, from the model's own states 100–200 frames into a rollout, small and medium wall bubbles rose within 30 frames at 0.26–0.47 of the simulation's rate; large ones at about 0.75. 47% of target bubbles stayed on the wall and 25% merged into another blob. No change to the sampling noise fixed this (Exp 5–8, locked Fork RL: no pass).

## Dominant contribution (to test)

A mechanism-level account of the missing rises: does the model fail to complete pinch-off (neck), fail to lift a detached bubble, or drift over long rollouts? Then a fixed, rule-based neck-wall correction tested against the unchanged model with the same starting states and noise.

## Supporting contribution (only if the correction passes)

RL returns only to test whether choosing *when* to apply the correction beats applying it by rule.

## Anti-claims to rule out

- The "missing" rises are a tracker artifact (step 1).
- The deficit only comes from errors built up over the rollout, so a one-step fix is the wrong target (step 2).
- The correction raises the rise count by cutting bubbles that then fall back, re-attach, or by removing vapor (step 3 guards).

## Constraints

- Compute: Lambda 1x A100 40 GB, about $1.99/hour; whole plan $55–90, cap $100; each GPU run approved by Yajat.
- Locked: Twall 97 and 107 never used for calibration; locked Fork RL files and metric unchanged; v4 report not rewritten.
- One backbone (S), one fluid (FC-72); the lifecycle tracker is unsure of 28–52% of target identities.
