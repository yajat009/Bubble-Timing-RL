# Experiment 3: are departures right in short rollouts, when the fields still look accurate? (one GPU, about 1 hour)
# Usage (from the repo root):
#   PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/short_horizon_events_v2.py \
#       --ckpt <S ckpt> --twalls 97 107 --starts 40 [--head <head.pt or noise> --head-seeds 3]
#
# From many true start states, roll the model forward 50 frames (10 steps of 5). In the same 50 frames of the
# simulation and of the rollout, find departures with the frozen full-resolution detector. Match them one to one:
# a rollout departure matches a simulation departure within 2 frames and 10 pixels (closest first).
# For the horizons 10, 20 and 50 frames, report:
#   - hits, misses (simulation departures with no match) and false alarms (rollout departures with no match);
#   - precision, recall, and the ratio of departure counts (rollout / simulation);
#   - field accuracy over the same frames: relative L2 of dfun and temperature (128 x 128) and vapor IoU (512 x 512).
# The paper figure: event recall falls faster than field accuracy as the horizon grows.
# The detector looks at the last true input frame and the 50 predicted (or true) frames, so a departure at the first
# predicted frame can be found.
# Output: results/diagnostics/short_horizon_events.md and .json
import argparse, json, os
import numpy as np, torch
from detect_departures import find_departures
from flow_matching_head import average_to_128, load_head
from posttrain_common import DATA, FRAME_DT, Backbone, load_metadata, run_rollout
from bubbleformer_io import fluid_params, read_frames

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--twalls", type=int, nargs="+", default=[97, 107])
p.add_argument("--starts", type=int, default=40)
p.add_argument("--head", default="none", help="none (backbone alone), noise[:sigma], or a head checkpoint")
p.add_argument("--head-seeds", type=int, default=3, help="rollouts per start when a random head is used")
p.add_argument("--scales", default="/pub/ynagaraj/bubble_posttrain/head_data/scales.json")
p.add_argument("--data", default=DATA)
p.add_argument("--tag", default="", help="suffix of the output file names")
p.add_argument("--out", default="results/diagnostics")
args = p.parse_args()

FRAMES, START, HORIZON, HORIZONS = 5, 100, 50, (10, 20, 50)
MAX_FRAMES, MAX_PX = 2, 10
device = "cuda" if torch.cuda.is_available() else "cpu"
backbone = Backbone(args.ckpt, device)
head, normalizer = load_head(args.head, device, args.scales)
n_runs = args.head_seeds if head is not None else 1


def match(sim_events, roll_events, horizon):
    """One-to-one matching, closest in time first. Returns hits, misses, false alarms."""
    sim = [e for e in sim_events if e[0] <= horizon]
    roll = [e for e in roll_events if e[0] <= horizon]
    pairs = sorted((abs(a[0] - b[0]), i, j) for i, a in enumerate(sim) for j, b in enumerate(roll)
                   if abs(a[0] - b[0]) <= MAX_FRAMES and abs(a[1] - b[1]) <= MAX_PX)
    used_s, used_r = set(), set()
    for _, i, j in pairs:
        if i not in used_s and j not in used_r:
            used_s.add(i); used_r.add(j)
    return len(used_s), len(sim) - len(used_s), len(roll) - len(used_r)


results = {}
for twall in args.twalls:
    metadata = load_metadata(twall, args.data)
    sim_vapor = np.load(f"{args.data}/Twall_{twall}_vapor.npy", mmap_mode="r")
    sim_fields = np.load(f"{args.data}/Twall_{twall}_fields128.npy", mmap_mode="r")
    full_path = f"{args.data}/Twall_{twall}_fields512.npy"
    full = np.load(full_path, mmap_mode="r") if os.path.exists(full_path) else None
    starts = np.linspace(START, len(sim_vapor) - FRAMES - HORIZON - 1, args.starts).astype(int)
    counts = {h: np.zeros(3, int) for h in HORIZONS}
    field_error = {h: [] for h in HORIZONS}
    for s in starts:
        frames = (torch.from_numpy(full[s:s + FRAMES].astype(np.float32)) if full is not None
                  else read_frames(args.data, f"Twall_{twall}", s, s + FRAMES))[None].to(device)
        frames = frames.expand(n_runs, -1, -1, -1, -1).contiguous()
        first = s + FRAMES                                                            # first predicted frame
        truth_vapor = np.asarray(sim_vapor[first - 1:first + HORIZON])               # last input frame + 50 frames
        truth_fields = np.asarray(sim_fields[first:first + HORIZON]).astype(np.float32)
        sim_events = [(t, x) for t, x in find_departures(truth_vapor, FRAME_DT)[0]]
        rollout = run_rollout(backbone, head, normalizer, frames, fluid_params(metadata).to(device).expand(n_runs, -1),
                              torch.full((n_runs,), float(twall), device=device), metadata, HORIZON // FRAMES,
                              save_full_vapor=True)
        for r in range(n_runs):
            roll_vapor = np.concatenate([truth_vapor[:1], rollout["vapor_512"][r]])
            roll_events = [(t, x) for t, x in find_departures(roll_vapor, FRAME_DT)[0]]
            fields = rollout["fields_128"][r].astype(np.float32)
            for h in HORIZONS:
                counts[h] += match(sim_events, roll_events, h)
                sl = slice(0, h)
                rel = lambda k: float(np.mean(np.linalg.norm((fields[sl, k] - truth_fields[sl, k]).reshape(h, -1), axis=1)
                                              / np.linalg.norm(truth_fields[sl, k].reshape(h, -1), axis=1)))
                a, b = roll_vapor[1:h + 1], truth_vapor[1:h + 1]
                iou = float(np.mean((a & b).sum(axis=(1, 2)) / np.maximum((a | b).sum(axis=(1, 2)), 1)))
                field_error[h].append((rel(0), rel(1), iou))
        print(f"Twall {twall}, start {s}: {len(sim_events)} simulation departures in {HORIZON} frames", flush=True)
    results[twall] = {}
    for h in HORIZONS:
        hits, misses, false_alarms = counts[h]
        errors = np.mean(field_error[h], axis=0)
        results[twall][h] = {"hits": int(hits), "misses": int(misses), "false alarms": int(false_alarms),
                             "precision": hits / max(hits + false_alarms, 1), "recall": hits / max(hits + misses, 1),
                             "count ratio": (hits + false_alarms) / max(hits + misses, 1),
                             "rel L2 dfun": errors[0], "rel L2 temperature": errors[1], "vapor IoU": errors[2]}

cols = list(next(iter(next(iter(results.values())).values())))
lines = [f"# Experiment 3: departures and field accuracy in short rollouts (head: {args.head})", "",
         f"{args.starts} start states per Twall, {n_runs} rollout(s) per start. Departures match within {MAX_FRAMES} frames "
         f"and {MAX_PX} px. Field errors are means over the frames up to the horizon.", "",
         "| Twall | Horizon (frames) | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
for twall, by_h in results.items():
    for h, row in by_h.items():
        lines.append(f"| {twall} | {h} | " + " | ".join(f"{row[c]:.3g}" if isinstance(row[c], float) else str(row[c]) for c in cols) + " |")
table = "\n".join(lines)
print(table)
os.makedirs(args.out, exist_ok=True)
out = f"{args.out}/short_horizon_events{args.tag}"
open(f"{out}.md", "w").write(table + "\n")
json.dump({str(t): {str(h): v for h, v in r.items()} for t, r in results.items()}, open(f"{out}.json", "w"), indent=1)
