# Experiment 1, step 1: make blind clips for checking the departure detector by eye (CPU only).
# Usage (from the repo root):
#   python scripts/make_label_clips_v2.py --rollouts 97:"" 97:_head 97:_R3s0 107:_S 107:_head 107:_R3s0
# Each rollout is <Twall>:<tag> (tag "" = the first S rollout at Twall 97).
#
# Makes 40 clips of 30 frames: 20 from the simulations (10 at Twall 97, 10 at Twall 107) and 20 from the rollouts
# (spread over the rollouts given). Each clip is one PNG: 30 panels of the bottom of the domain over the heater
# (vapor black), with the frame number in each panel. The clip IDs are shuffled, and the PNGs show no detector
# output and no source, so the labeling is blind.
#
# Writes to results/exp1_labels/:
#   clip_XX.png            - the clips to label
#   labels.csv             - the file to fill in by hand (see the rule below)
#   answer_key.json        - source of each clip and the detector's events; do not open it before labeling
#
# Labeling rule (from analysis/TEST_PLAN.md, T1): a departure is the first frame where a bubble's main vapor body
# has no pixel in the bottom 2 rows. Remnants smaller than about 30% of the bubble are ignored.
# For each departure, write one row in labels.csv: clip, frame (as printed on the panel), x (pixel column, read
# from the panel axis), and a category: departure, or unsure. Also write one row per special case you see, with the
# category passing_bubble (a detached bubble passes close to a wall bubble), coalesced_liftoff (one of two merged
# wall bubbles lifts off), or condensing (a wall bubble shrinks and vanishes). Special-case rows are not counted as
# departures; they show where the detector's known gaps occur.
import argparse, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from detect_departures import find_departures

p = argparse.ArgumentParser()
p.add_argument("--rollouts", nargs="+", required=True, help="<Twall>:<tag> pairs")
p.add_argument("--data", default="/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D")
p.add_argument("--out", default="results/exp1_labels")
p.add_argument("--clip-frames", type=int, default=30)
p.add_argument("--keep-hidden-events", action="store_true", help="put detector events at frame 0 or outside the heater crop into detector_events, "
               "as the clip sets made before Dec 10 did; by default they go to hidden_events, because a labeler cannot see them")
p.add_argument("--rows", type=int, default=48, help="pixel rows shown above the wall (48 = 1.5 length units)")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

FIRST, FRAME_DT = 105, 0.1
rng = np.random.default_rng(args.seed)
os.makedirs(args.out, exist_ok=True)


def heater_columns(twall):
    meta = json.load(open(f"{args.data}/Twall_{twall}.json"))
    x = meta["x_min"] + (np.arange(512) + 0.5) * (meta["x_max"] - meta["x_min"]) / 512
    cols = np.flatnonzero((x >= meta["heater"]["xMin"]) & (x <= meta["heater"]["xMax"]))
    return cols[0], cols[-1] + 1


def sources():
    """(kind, twall, tag, vapor) for every source. Simulation frames start at FIRST, like the rollouts."""
    out = []
    for twall in (97, 107):
        sim = np.load(f"{args.data}/Twall_{twall}_vapor.npy", mmap_mode="r")
        out.append(("simulation", twall, None, sim[FIRST:]))
    for spec in args.rollouts:
        twall, tag = spec.split(":", 1)
        out.append(("rollout", int(twall), tag, np.load(f"{args.data}/Twall_{twall}_rollout{tag}_vapor.npy", mmap_mode="r")))
    return out


all_sources = sources()
sim_sources = [s for s in all_sources if s[0] == "simulation"]
roll_sources = [s for s in all_sources if s[0] == "rollout"]
plan = [s for s in sim_sources for _ in range(10)] + [roll_sources[i % len(roll_sources)] for i in range(20)]
order = rng.permutation(len(plan))
key, events_cache = {}, {}
for clip_id, i in enumerate(order):
    kind, twall, tag, vapor = plan[i]
    source_name = f"{kind} Twall {twall}" + (f" rollout{tag or '_S'}" if kind == "rollout" else "")
    if source_name not in events_cache:          # run the detector once on the whole series, so the debounce sees context
        print(f"detector on {source_name} ...", flush=True)
        events_cache[source_name] = find_departures(np.asarray(vapor), FRAME_DT)[0]
    start = int(rng.integers(1, len(vapor) - args.clip_frames))
    stop = start + args.clip_frames
    x0, x1 = heater_columns(twall)
    clip = np.asarray(vapor[start:stop, :args.rows, x0:x1])
    fig, axes = plt.subplots(6, 5, figsize=(5 * 4.2, 6 * 1.7))
    for k, ax in enumerate(axes.flat):
        ax.imshow(clip[k], origin="lower", cmap="gray_r", aspect="auto", extent=[x0, x1, 0, args.rows])
        ax.set_title(f"frame {k}", fontsize=8, pad=2)
        ax.tick_params(labelsize=6)
        ax.axhline(2, color="r", lw=0.4)             # top of the 2 wall rows
    fig.suptitle(f"clip {clip_id:02d}: bottom {args.rows} rows over the heater (x = pixel column)", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{args.out}/clip_{clip_id:02d}.png", dpi=130); plt.close(fig)
    detected = [(t - start, x) for t, x in events_cache[source_name] if start <= t < stop]
    visible = lambda e: e[0] >= 1 and x0 <= e[1] < x1      # frame 0 has no frame before it, and the PNG shows only columns x0 ... x1 - 1
    hidden = [] if args.keep_hidden_events else [e for e in detected if not visible(e)]
    key[f"{clip_id:02d}"] = {"source": source_name, "kind": kind, "twall": twall, "first_frame": start,
                             "detector_events": [e for e in detected if e not in hidden], "hidden_events": hidden}
json.dump(key, open(f"{args.out}/answer_key.json", "w"), indent=1)
if not os.path.exists(f"{args.out}/labels.csv"):
    open(f"{args.out}/labels.csv", "w").write("clip,frame,x,category\n")
print(f"wrote {len(key)} clips to {args.out}. Fill in labels.csv, then run scripts/score_labels_v2.py")
