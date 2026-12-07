# X9: count bubbles that rise past a height above the wall (CPU only). Added Dec 7, after the departure definitions disagreed.
# Usage (from the repo root): PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/bubble_crossings_v2.py --workers 8
# The departure detectors differ on bubbles that hover at the wall. This count ignores the wall: a crossing is a bubble whose
# center is at or above height H at frame t, while its parent (largest overlap at t-1) had its center below H.
# Crossings of the same place (8 cells) within 10 frames count once. Bubbles of at least 4 cells (64 pixels).
# Limits: it misses bubbles that condense below H, and a center can also move past H when bubbles merge or split.
# Output: results/posttrain/crossings.md. Ratio to the simulation's count per frame; mean +- std over training seeds.
import argparse, glob, json, os, re, sys
from multiprocessing import Pool
import numpy as np
from scipy import ndimage
p = argparse.ArgumentParser()
p.add_argument("--rollouts", default="/pub/ynagaraj/bubble_posttrain/eval_rollouts")
p.add_argument("--workers", type=int, default=8)
args = p.parse_args()
DATA, HEIGHTS = "/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D", (8, 12, 16)      # coarse rows: 1, 1.5 and 2 length units


def count(vapor):
    n, seen, before = {h: 0 for h in HEIGHTS}, {h: [] for h in HEIGHTS}, None
    for t, frame in enumerate(vapor):
        labels, k = ndimage.label(frame)
        centers = np.array([(0, 0)] + ndimage.center_of_mass(frame, labels, range(1, k + 1)), dtype=float)
        sizes = np.bincount(labels.ravel(), minlength=k + 1)
        if before is not None:
            for b in np.flatnonzero(sizes >= 4):
                if b == 0: continue
                parents = before[0][labels == b]; parents = parents[parents > 0]
                if len(parents) == 0: continue
                parent = before[1][np.bincount(parents).argmax()]
                for h in HEIGHTS:
                    if parent[0] < h <= centers[b][0]:
                        if not any(t - s <= 10 and abs(x - centers[b][1]) <= 8 for s, x in seen[h]):
                            n[h] += 1
                        seen[h] = [(s, x) for s, x in seen[h] if t - s <= 10] + [(t, centers[b][1])]
        before = labels, centers
    return [100 * n[h] / len(vapor) for h in HEIGHTS]


def run(path):
    if path.startswith("sim"):
        v = np.load(f"{DATA}/Twall_{path[3:]}_vapor.npy", mmap_mode="r")[105:]
        return path, count(np.stack([f.reshape(128, 4, 128, 4).mean(axis=(1, 3)) > 0.5 for f in v]))
    z = np.load(path)
    return path, count(np.unpackbits(z["vapor_bits"])[:np.prod(z["shape"])].reshape(z["shape"]).astype(bool))


if __name__ == "__main__":
    paths = [f for f in glob.glob(f"{args.rollouts}/*/Twall_*.npz") if "/alpha_" not in f]
    walls = sorted({int(re.search(r"Twall_(\d+)_", os.path.basename(f))[1]) for f in paths})
    with Pool(args.workers) as pool:
        found = dict(pool.imap_unordered(run, [f"sim{t}" for t in walls] + paths))
    table = {}
    for f in paths:
        twall, name = re.match(r"Twall_(\d+)_(.+)_eval\d+\.npz", os.path.basename(f)).groups()
        seed = re.search(r"_s(\d)$", name) or re.search(r"_s(\d)$", os.path.basename(os.path.dirname(f)))
        table.setdefault((int(twall), re.sub(r"_s\d$", "", name)), {}).setdefault(seed[1] if seed else "0", []).append(
            np.array(found[f]) / np.maximum(found[f"sim{twall}"], 1e-9))
    json.dump({f"{t}/{m}": {s: [list(map(float, r)) for r in v] for s, v in d.items()} for (t, m), d in table.items()}, open("results/posttrain/crossings.json", "w"), indent=1)
    lines = ["# Bubbles that rise past a height, as a ratio to the simulation (1 = right)", "", "No departure detector. Heights in length units above the wall."]
    for twall in walls:
        lines += ["", f"## Twall {twall} (simulation per 100 frames: " + ", ".join(f"{v:.2f}" for v in found[f"sim{twall}"]) + ")", "",
                  "| Method | Seeds | Rollouts | height 1 | height 1.5 | height 2 |", "|---|---|---|---|---|---|"]
        for (t, m), seeds in sorted(table.items()):
            if t == twall:
                x = np.array([np.mean(v, axis=0) for v in seeds.values()]); s = x.std(axis=0, ddof=1) if len(x) > 1 else [float("nan")] * 3
                lines.append(f"| {m} | {len(x)} | {sum(map(len, seeds.values()))} | " + " | ".join(f"{a:.2f} +- {b:.2f}" for a, b in zip(x.mean(axis=0), s)) + " |")
    print("\n".join(lines)); open("results/posttrain/crossings.md", "w").write("\n".join(lines) + "\n")
