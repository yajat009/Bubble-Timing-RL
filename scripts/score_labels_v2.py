# Experiment 1, step 2: score the departure detector against the hand labels (CPU, seconds).
# Usage (from the repo root): python scripts/score_labels_v2.py [results/exp1_labels]
# Matches each labeled departure to at most one detector event in the same clip, within 3 frames and 10 pixels
# (closest in time first; ties by the closer x since Dec 10, before that by list order). Pass (fixed before labeling): precision >= 0.85 and recall >= 0.85, separately for the
# simulation clips and the rollout clips.
# Output: <folder>/score.md
import csv, json, sys
import numpy as np

folder = sys.argv[1] if len(sys.argv) > 1 else "results/exp1_labels"
MAX_FRAMES, MAX_PX, PASS = 3, 10, 0.85
key = json.load(open(f"{folder}/answer_key.json"))
labels, special = {c: [] for c in key}, []
for row in csv.DictReader(open(f"{folder}/labels.csv")):
    clip = f"{int(row['clip']):02d}"
    if row["category"].strip() == "departure":
        labels[clip].append((int(row["frame"]), float(row["x"])))
    else:
        special.append((clip, row["category"].strip()))

totals = {"simulation": np.zeros(3, int), "rollout": np.zeros(3, int)}   # true positives, false positives, false negatives
timing = {"simulation": [], "rollout": []}
for clip, info in key.items():
    detected, labeled = list(info["detector_events"]), list(labels[clip])
    pairs = sorted((abs(d[0] - l[0]), abs(d[1] - l[1]), i, j) for i, d in enumerate(detected) for j, l in enumerate(labeled)
                   if abs(d[0] - l[0]) <= MAX_FRAMES and abs(d[1] - l[1]) <= MAX_PX)
    used_d, used_l = set(), set()
    for dt, dx, i, j in pairs:
        if i not in used_d and j not in used_l:
            used_d.add(i); used_l.add(j); timing[info["kind"]].append(detected[i][0] - labeled[j][0])
    totals[info["kind"]] += [len(used_d), len(detected) - len(used_d), len(labeled) - len(used_l)]

lines = ["# Experiment 1: detector against hand labels", "",
         f"Match within {MAX_FRAMES} frames and {MAX_PX} px. Pass: precision and recall >= {PASS} for each kind.", "",
         "| Clips | Labeled departures | Detected | Precision | Recall | Mean timing error (frames) | Pass |", "|---|---|---|---|---|---|---|"]
for kind, (tp, fp, fn) in totals.items():
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    err = np.mean(np.abs(timing[kind])) if timing[kind] else float("nan")
    lines.append(f"| {kind} | {tp + fn} | {tp + fp} | {precision:.2f} | {recall:.2f} | {err:.2f} | "
                 f"{'yes' if precision >= PASS and recall >= PASS else 'no'} |")
lines += ["", "Special cases marked: " + (", ".join(f"clip {c} {k}" for c, k in special) or "none")]
table = "\n".join(lines)
print(table)
open(f"{folder}/score.md", "w").write(table + "\n")
