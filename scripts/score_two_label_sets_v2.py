# Experiment 1: the 3 scores of results/exp1_second_labeler/PLAN.md for two label files (CPU, run on HPC3: it reads the vapor masks).
# Usage (from the repo root): python scripts/score_two_label_sets_v2.py <answer_key.json> <first labels.csv> <second labels.csv> <out.md>
# Main: as score_labels_v2.py. Secondary (exploratory): without detector events at frame 0 or outside x 88-424, without labels of
# bubbles under 200 pixels in the frame before lift-off, and without labels within 10 frames and 10 px of an earlier label.
import csv, json, sys
import numpy as np
from scipy import ndimage
DATA = "/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D"
key = json.load(open(sys.argv[1]))


def read(path):
    out = {c: [] for c in key}
    for r in csv.DictReader(open(path)):
        if r["category"].strip() == "departure":
            out[f"{int(r['clip']):02d}"].append((int(r["frame"]), float(r["x"])))
    return {c: sorted(v) for c, v in out.items()}


def matches(a, b):
    pairs = sorted((abs(p[0] - q[0]), abs(p[1] - q[1]), i, j) for i, p in enumerate(a) for j, q in enumerate(b) if abs(p[0] - q[0]) <= 3 and abs(p[1] - q[1]) <= 10)
    I, J = set(), set()
    for _, _, i, j in pairs:
        if i not in I and j not in J: I.add(i); J.add(j)
    return len(I)


def wall_area(info, frame, x):
    """Size of the wall bubble nearest to x in the frame before the label (full-resolution mask). None if there is none within 15 px."""
    tag = info["source"].rsplit("rollout", 1)[1] if info["kind"] == "rollout" else None
    if tag == "_S" and info["twall"] == 97: tag = ""          # the first S rollout has no tag
    path = f"{DATA}/Twall_{info['twall']}" + ("_vapor.npy" if tag is None else f"_rollout{tag.strip()}_vapor.npy")
    t = info["first_frame"] + frame - 1 + (105 if tag is None else 0)
    labels, _ = ndimage.label(np.load(path, mmap_mode="r")[t])
    best = None
    for b in set(np.unique(labels[:2])) - {0}:
        cols = np.nonzero(labels == b)[1]
        d = 0 if cols.min() <= x <= cols.max() else min(abs(cols.min() - x), abs(cols.max() - x))
        if d <= 15 and (best is None or (d, abs(cols.mean() - x)) < best[0]): best = ((d, abs(cols.mean() - x)), len(cols))
    return best and best[1]


def narrow(labels):
    out, no_bubble = {}, 0
    for c, v in labels.items():
        out[c] = []
        for k, (f, x) in enumerate(v):
            area = wall_area(key[c], f, x) if f > 0 else None
            no_bubble += area is None
            repeat = any(0 <= f - g <= 10 and abs(x - y) <= 10 for g, y in v[:k])
            if area is not None and area >= 200 and not repeat: out[c].append((f, x))
    return out, no_bubble


def rows(name, labels, detected):
    out = []
    for kind in ("simulation", "rollout"):
        C = [c for c in key if key[c]["kind"] == kind]
        m, d, l = sum(matches(detected[c], labels[c]) for c in C), sum(len(detected[c]) for c in C), sum(len(labels[c]) for c in C)
        out.append(f"| {name} | {kind} | {l} | {d} | {m / max(d, 1):.2f} | {m / max(l, 1):.2f} | {'yes' if m >= .85 * d and m >= .85 * l else 'no'} |")
    return out


first, second = read(sys.argv[2]), read(sys.argv[3])
detected = {c: [tuple(e) for e in v["detector_events"]] for c, v in key.items()}
visible = {c: [(f, x) for f, x in v if f > 0 and 88 <= x <= 424] for c, v in detected.items()}
head = ["| Labels | Clips | Labeled | Detected | Precision | Recall | Pass (0.85) |", "|---" * 7 + "|"]
(n1, b1), (n2, b2) = narrow(first), narrow(second)
lines = ["# Experiment 1: two label sets", "", "## Main score (original rule)", "", *head, *rows("first", first, detected), *rows("second", second, detected), "",
         "## Secondary score (exploratory: bubbles of 200 pixels or more, repeats merged, visible events)", "", *head, *rows("first", n1, visible), *rows("second", n2, visible), "",
         f"Labels with no wall bubble found in the frame before (dropped in the secondary score): first {b1}, second {b2}.", "",
         "## Agreement between the two label sets (same matching)", ""]
for kind in ("simulation", "rollout"):
    C = [c for c in key if key[c]["kind"] == kind]
    m, a, b = sum(matches(first[c], second[c]) for c in C), sum(len(first[c]) for c in C), sum(len(second[c]) for c in C)
    lines.append(f"- {kind}: {m} shared; {m / a:.2f} of the first set's {a}, {m / b:.2f} of the second set's {b}.")
print("\n".join(lines)); open(sys.argv[4], "w").write("\n".join(lines) + "\n")
