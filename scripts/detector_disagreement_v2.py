# Why does the second detector (detector_checks_v2.py) not confirm some of the frozen detector's departures? (CPU only)
# Usage (from the repo root, after detector_checks_v2.py): PYTHONPATH=scripts python scripts/detector_disagreement_v2.py
# Each departure of the frozen 512 x 512 detector gets one class, from the main body at the event frame t, followed for
# CONFIRM frames by the largest overlap:
#   rises             - off the wall for all 5 frames, and higher at the end (or condensed after it left);
#   back on the wall  - part of a wall blob again, and that blob is at most 1.5 times its size: the same bubble touched the wall;
#   merged            - part of a wall blob more than 1.5 times its size: it joined another bubble on the wall;
#   stays low         - off the wall for 5 frames, but not higher.
# A large share of "back on the wall" would mean that the frozen detector counts bubbles that hover, not departures.
# Output: results/diagnostics/detector_disagreement.md
import json
from multiprocessing import Pool
import numpy as np
from scipy import ndimage
import detect_departures as dd

DATA, FIRST, CONFIRM = "/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D", 105, 5
CLASSES = ["rises", "back on the wall", "merged", "stays low", "cut by the end"]


def classify(vapor, t, x):
    before, wall_before = dd.label_blobs(vapor[t - 1])
    centers = {b: np.nonzero(before == b)[1].mean() for b in wall_before if (before == b).sum() >= dd.MIN_AREA}
    blob = before == min(centers, key=lambda b: abs(centers[b] - x))
    labels, _ = dd.label_blobs(vapor[t])
    body = labels == np.bincount(labels[ndimage.binary_dilation(blob, iterations=dd.GROW) & (labels > 0)]).argmax()
    size, height = body.sum(), np.nonzero(body)[0].mean()
    if t + CONFIRM >= len(vapor):
        return "cut by the end"
    for k in range(1, CONFIRM + 1):
        labels, wall = dd.label_blobs(vapor[t + k])
        children = labels[body]; children = children[children > 0]
        if len(children) == 0:
            return "rises"
        child = np.bincount(children).argmax(); body = labels == child
        if child in wall:
            return "merged" if body.sum() > 1.5 * size else "back on the wall"
    return "rises" if np.nonzero(body)[0].mean() > height else "stays low"


def run(item):
    source, events = item
    twall, tag = source.split(" ")
    if tag == "simulation":
        vapor = np.load(f"{DATA}/Twall_{twall}_vapor.npy")[FIRST:]
    else:
        vapor = np.load(f"{DATA}/Twall_{twall}_rollout{'' if (twall, tag) == ('97', 'S') else '_' + tag}_vapor.npy")
    found = [classify(vapor, int(t), x) for t, x in events]
    return source, [found.count(c) for c in CLASSES]


if __name__ == "__main__":
    events = {k.split(" / ")[0]: v for k, v in json.load(open("results/diagnostics/detector_checks.json"))["events"].items() if k.endswith(" / frozen")}
    lines = ["# What happens in the 5 frames after each detected departure", "", "Share of the frozen detector's events.", "",
             "| Source | Events | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 2) + "|"]
    with Pool(8) as pool:
        for source, counts in pool.imap(run, events.items()):
            lines.append(f"| {source} | {sum(counts)} | " + " | ".join(f"{c / max(sum(counts), 1):.2f}" for c in counts) + " |")
    print("\n".join(lines)); open("results/diagnostics/detector_disagreement.md", "w").write("\n".join(lines) + "\n")
