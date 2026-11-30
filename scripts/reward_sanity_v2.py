# Experiment 2: does each reward punish the timing errors it should? (CPU, a few minutes)
# Usage (from the repo root): PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/reward_sanity_v2.py --twalls 98 106
#
# Take true 500-frame stretches of a simulation (the same length as the post-training rollouts). Change only the
# departure times, in 4 ways, and score each version with the rewards used in post-training (posttrain_common.py):
#   shift     - move every departure by the same random offset (5-50 frames, wrapping around). Rate and waiting
#               times stay the same, so a timing-statistics reward is expected NOT to see it (its known blind spot).
#   drop      - remove 20% of the departures at random.
#   duplicate - add a copy of 20% of the departures, 1-3 frames later.
#   stretch   - multiply every waiting time by 1.3 (later departures past the end are dropped).
# The heat flux is not changed, so R2 cannot see any of these changes, and the heat-flux part of R3 and R4
# (quiet periods) does not change either. Only the departure terms move.
# Penalty = reward of the true stretch - reward of the changed stretch, in noise-scale units (0 = not seen).
# Pass (fixed before running): R3d and R3 penalize drop, duplicate and stretch by more than 2 on average.
# Output: results/diagnostics/reward_sanity.md and .json
import argparse, json, os
import numpy as np
from posttrain_common import (DATA, FRAME_DT, REWARD_TERMS, compute_reward, distances_to_reference,
                              reference_statistics, rollout_statistics)
from detect_departures import find_departures

p = argparse.ArgumentParser()
p.add_argument("--twalls", type=int, nargs="+", default=[98, 106])
p.add_argument("--stretches", type=int, default=20)
p.add_argument("--frames", type=int, default=500)
p.add_argument("--data", default=DATA)
p.add_argument("--out", default="results/diagnostics")
args = p.parse_args()
rng = np.random.default_rng(0)
PERTURBATIONS = ["none", "shift", "drop", "duplicate", "stretch"]


def perturb(frames, kind, n):
    frames = np.sort(frames)
    if kind == "shift":
        return np.sort((frames + rng.integers(5, 51)) % n)
    if kind == "drop":
        return np.sort(rng.choice(frames, size=int(round(0.8 * len(frames))), replace=False)) if len(frames) else frames
    if kind == "duplicate":
        extra = rng.choice(frames, size=int(round(0.2 * len(frames))), replace=False) + rng.integers(1, 4)
        return np.sort(np.concatenate([frames, extra[extra < n]]))
    if kind == "stretch":
        if len(frames) == 0:
            return frames
        out = frames[0] + np.concatenate([[0], np.cumsum(np.diff(frames) * 1.3)]).round().astype(int)
        return out[out < n]
    return frames


penalties = {r: {k: [] for k in PERTURBATIONS[1:]} for r in REWARD_TERMS}
for twall in args.twalls:
    ref = reference_statistics(twall, args.frames, args.data)
    heat_flux, vapor = ref["heat_flux"], ref["vapor_128"]
    for _ in range(args.stretches):
        start = int(rng.integers(0, len(heat_flux) - args.frames))
        stats = rollout_statistics(heat_flux[start:start + args.frames], vapor[start:start + args.frames], ref["quiet_threshold"])
        events, _ = find_departures(vapor[start:start + args.frames], FRAME_DT, cell=4)
        departures = np.array([t for t, _ in events], dtype=int)
        for kind in PERTURBATIONS:
            changed = dict(stats)
            frames = perturb(departures, kind, args.frames)
            changed["departure_rate"] = 100 * len(frames) / args.frames
            changed["waiting_times"] = np.diff(frames)
            distances = distances_to_reference(changed, ref["statistics"])
            for reward in REWARD_TERMS:
                value = compute_reward(reward, distances, ref["noise_scales"])
                if kind == "none":
                    base = penalties.setdefault("_base", {}); base[reward] = value
                else:
                    penalties[reward][kind].append(base[reward] - value)
    print(f"Twall {twall} done", flush=True)
penalties.pop("_base")

lines = ["# Experiment 2: reward penalties for changed departure times", "",
         f"Mean penalty (reward of true - reward of changed), in noise-scale units, over {args.stretches} stretches of "
         f"{args.frames} frames at Twall {', '.join(map(str, args.twalls))}. 0 = the reward does not see the change. "
         "Each reward term is capped at 10.", "",
         "| Reward | " + " | ".join(PERTURBATIONS[1:]) + " | Pass (drop, duplicate, stretch > 2) |", "|---" * (len(PERTURBATIONS) + 1) + "|"]
for reward, by_kind in penalties.items():
    means = {k: float(np.mean(v)) for k, v in by_kind.items()}
    passed = all(means[k] > 2 for k in ("drop", "duplicate", "stretch"))
    lines.append(f"| {reward} | " + " | ".join(f"{means[k]:.2f}" for k in PERTURBATIONS[1:]) +
                 f" | {'yes' if passed else 'no'}{' (expected no: R2 has no timing term)' if reward == 'R2' else ''} |")
table = "\n".join(lines)
print(table)
os.makedirs(args.out, exist_ok=True)
open(f"{args.out}/reward_sanity.md", "w").write(table + "\n")
json.dump(penalties, open(f"{args.out}/reward_sanity.json", "w"), indent=1)
