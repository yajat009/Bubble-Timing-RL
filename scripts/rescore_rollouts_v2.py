# Score the saved evaluation rollouts with three definitions of a departure (CPU only). It does not replace hand labels.
# Usage (from the repo root): PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/rescore_rollouts_v2.py --workers 16
# Reads the 128 x 128 vapor masks that eval_seeds_v2.py saved. Detectors, all on the 128 x 128 grid:
#   frozen - the detector of the rewards and the Exp 5 tables;
#   strict - the second detector of detector_checks_v2.py: the bubble must still be off the wall and higher 5 frames later.
#   loose  - the frozen detector, but bubbles from 64 pixels (not 200) and repeats merged within 2 frames (not 10). Added after
#            the first Experiment 1 labels, which counted small bubbles and quick repeats. Not tuned to match the labels.
# If a method is closer to the simulation than another with one detector and not with the other, the ranking depends on the
# definition of a departure, and only the hand labels can decide.
# Output: results/posttrain/rescored.md and .json. Mean +- std over training seeds (each the mean of its evaluation rollouts).
import argparse, glob, json, os, re, sys
from multiprocessing import Pool
import numpy as np
p = argparse.ArgumentParser()
p.add_argument("--rollouts", default="/pub/ynagaraj/bubble_posttrain/eval_rollouts")
p.add_argument("--workers", type=int, default=8)
p.add_argument("--seeds", type=int, nargs="+", default=None,
               help="training seeds to include, for example 3 4 5 for the Exp 6 confirmation alone. Default: all seeds pooled, as in the committed tables "
                    "(seeds 0-2 are exploratory and 3-5 the pre-registered confirmation; a pooled row mixes them)")
p.add_argument("--out", default="results/posttrain")
args = p.parse_args()
sys.argv = sys.argv[:1]                     # detector_checks_v2 reads its own arguments
import detect_departures as dd
from detector_checks_v2 import second_detector, to_coarse
from posttrain_common import DATA, FIRST_PREDICTED, FRAME_DT, wasserstein_distance


def both(vapor):
    frozen = sorted(t for t, _ in dd.find_departures(vapor, FRAME_DT, cell=4)[0])
    saved = dd.WALL_ROWS, dd.MIN_AREA
    dd.WALL_ROWS, dd.MIN_AREA = 1, saved[1] / 16          # the same scaling to the coarse grid as find_departures(cell=4)
    strict = sorted(t for t, _ in second_detector(vapor))
    dd.WALL_ROWS, dd.MIN_AREA = saved
    dd.MIN_AREA, debounce, dd.DEBOUNCE_TIME = 64, dd.DEBOUNCE_TIME, 0.2
    loose = sorted(t for t, _ in dd.find_departures(vapor, FRAME_DT, cell=4)[0])
    dd.MIN_AREA, dd.DEBOUNCE_TIME = saved[1], debounce
    return {"frozen": frozen, "strict": strict, "loose": loose}, len(vapor)


def run(path):
    if path.startswith("sim"):
        return path, both(to_coarse(np.load(f"{DATA}/Twall_{path[3:]}_vapor.npy", mmap_mode="r")[FIRST_PREDICTED:]))
    z = np.load(path)
    return path, both(np.unpackbits(z["vapor_bits"])[:np.prod(z["shape"])].reshape(z["shape"]).astype(bool))


if __name__ == "__main__":
    paths = [f for f in glob.glob(f"{args.rollouts}/*/Twall_*.npz") if "/alpha_" not in f]
    if args.seeds is not None:                 # the same seed rule as the table below; a rollout with no _s<d> is seed 0
        def seed_of(f):
            name = re.match(r"Twall_\d+_(.+)_eval\d+\.npz", os.path.basename(f))[1]
            found = re.search(r"_s(\d)$", name) or re.search(r"_s(\d)$", os.path.basename(os.path.dirname(f)))
            return int(found[1]) if found else 0
        paths = [f for f in paths if seed_of(f) in args.seeds]
    walls = sorted({int(re.search(r"Twall_(\d+)_", os.path.basename(f))[1]) for f in paths})
    with Pool(args.workers) as pool:
        found = dict(pool.imap_unordered(run, [f"sim{t}" for t in walls] + paths))
    table = {}                              # (twall, method) -> training seed -> list of (rate ratio, W1) per detector
    for f in paths:
        twall, name, _ = re.match(r"Twall_(\d+)_(.+)_eval(\d+)\.npz", os.path.basename(f)).groups()
        seed = re.search(r"_s(\d)$", name) or re.search(r"_s(\d)$", os.path.basename(os.path.dirname(f)))
        events, n = found[f]; sim, n_sim = found[f"sim{twall}"]
        row = []
        for d in ("frozen", "strict", "loose"):
            w1 = wasserstein_distance(np.diff(events[d]), np.diff(sim[d]))
            row += [(len(events[d]) / n) / (len(sim[d]) / n_sim), n if w1 is None else w1]
        table.setdefault((int(twall), re.sub(r"_s\d$", "", name)), {}).setdefault(seed[1] if seed else "0", []).append(row)
    lines = ["# Evaluation rollouts scored with three definitions of a departure", "", open("results/posttrain/GATE_STATUS.md").read().strip(), "", "Rate ratio: departures / simulation departures, same detector (1 = right)."
             " W1: waiting-time distance in frames (0 = right)."]
    for twall in walls:
        sim, n = found[f"sim{twall}"]
        lines += ["", f"## Twall {twall} (simulation per 100 frames: frozen {100 * len(sim['frozen']) / n:.2f}, strict {100 * len(sim['strict']) / n:.2f}, loose {100 * len(sim['loose']) / n:.2f})", "",
                  "| Method | Seeds | Rate ratio, frozen | strict | loose | W1, frozen | strict | loose |", "|---" * 8 + "|"]
        for (t, method), seeds in sorted(table.items()):
            if t == twall:
                m = np.array([np.mean(v, axis=0) for v in seeds.values()])
                s = m.std(axis=0, ddof=1) if len(m) > 1 else [float("nan")] * 6
                lines.append(f"| {method} | {len(m)} | " + " | ".join(f"{m[:, k].mean():.2f} +- {s[k]:.2f}" for k in (0, 2, 4, 1, 3, 5)) + " |")
    print("\n".join(lines)); open(f"{args.out}/rescored.md", "w").write("\n".join(lines) + "\n")
    json.dump({f"{t}/{m}": v for (t, m), v in table.items()}, open(f"{args.out}/rescored.json", "w"), indent=1)
