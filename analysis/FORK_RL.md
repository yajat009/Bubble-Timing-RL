# Fork RL: run manifest (Yajat's plan of Dec 8, 2026; replaces Exp 8)

Question: does a small sequential policy that picks a bounded residual gain near a wall bubble, trained with paired common-noise forks and delayed wall-to-rise credit, improve the held-out
first-passage distribution over a delayed contextual one-decision control? Matched sham, thermal and geometry guards. Order as in the plan; nothing paid before Yajat's go.

| Step | State |
|---|---|
| MDP, policy, paired update | `scripts/gain_policy.py`: gains 0.5, 0.75, 1, 1.5, 2; 6 decisions of 5 frames; 12,933 parameters; frozen head with the tuned output_scale |
| Tracker and first passage | `scripts/lifecycle.py`: horizon 30 frames, 3 frames of confirmation, competing fates (absorbed, collapsed) |
| Forks, arms, locked evaluation | `scripts/fork_rl_v2.py`: rl, sham, contextual, static; 6 seeds |
| CPU gates and frozen thresholds | `scripts/fork_dev_gates.py` -> `results/fork_rl/dev_gates.md`, `frozen.json` (Twall 94, 102, 110 only) |
| Score | `scripts/fork_score.py`, written and tested before any GPU run |
| Paid part | `scripts/fork_lambda.sh`: setup, preflight, train, eval, score. Waits for the go |

Frozen: delta 0.0119 (20% of the static error 0.0593; sampling MDE 0.0105). Margins against the static tuned arm: heat-flux W1 1492, vapor fraction 0.00096, rising rate 0.37 per 100 frames.

Choices the plan left open, made on development data before any GPU run:
- **Gate "the tracker can decide" fails** (limit 20% uncertain identities, set by me before the first run): 20% in the simulation, 30% in the tuned rollouts. The first version of the flag also counted small merges (44% and 51%);
  it was split into two levels after that run. The limit was not changed. Uncertain bubbles stay in the primary score; the score without them and their share are reported.
- **Forks: 4,800 per arm and seed, not 120-200.** In an optimistic toy with the real policy, credit and rule (`results/fork_rl/toy.md`), the primary rule passes in 0% of repeats with 200 forks, 21% with 1,600, 92% with 4,800 and 100% with 9,600.
  One path carries about 2 separate target bubbles, so this is about 3.0M training frames: 25 frames/s for 33 GPU-hours.
- Three changes to the update that the toy showed to be necessary are in `Learner` (gain_policy.py). 2,400 evaluation bubbles per arm and seed.
- Action gate for the preflight (240 training bubbles): some gain changes at least 15% of the fates, and its change in F(30) against gain 1 is different from 0 (98.75% interval, 4 gains).

## What was actually tested (Dec 8, 9:50 PM)

**The intervention tested is the plan's fallback, band-limited near-wall noise (`--action noise`), not the residual gain.** Preflight on the A100 (seed 0, 241 training bubbles):
- Gain (the planned action): it changed 17-47% of the fates, but not F(30); every 95% interval included 0. Action check failed.
- Band-limited noise (the plan's one pivot): passed the action check only through fewer rises: F(30) 0.203 with no noise, 0.162 at 1.5 and 0.112 at 2.0 (95% intervals below 0). No level raised it.
  So preflight showed that this intervention can reliably reduce rises, not restore the missing ones. The paper must say so.
- Speed: 61 frames/s for one pair, 66 batched; 32 needed.

The scoring rules stay as frozen. The preflight reports and logs are in `results/fork_rl/lambda/` (`preflight_gain_report_s0.json`, `preflight_noise_report_s0.json`, `preflight.log`, `preflight_noise.log`, `env.log`, and a snapshot of `train_noise.log`).
