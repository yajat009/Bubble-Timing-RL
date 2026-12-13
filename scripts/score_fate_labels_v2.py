# Step 1: scores the lifecycle tracker against the human labels of label_fates_v2.py. Run only when all clips are labeled. CPU, seconds.
#   python scripts/score_fate_labels_v2.py [folder]         -> <folder>/score.md
# A tracker "rise" is right if the human also says "rises" within 3 frames. Precision = share of tracker rises that are right. Recall = share of human rises that the tracker got right, with each clip weighted by how many
# bubbles its stratum stands for (clips were drawn half from tracker rises). "cannot_tell" clips are left out, and counted as wrong in the second line. PASS (fixed before labeling, Block 1): strict tracker, model clips,
# precision and recall at least 0.85. Intervals: 95% bootstrap over clips within strata.
import csv, hashlib, json, sys
import numpy as np
folder = sys.argv[1] if len(sys.argv) > 1 else "results/tracker_labels"; text = open(f"{folder}/answer_key.json").read(); assert hashlib.sha256(text.encode()).hexdigest() == open(f"{folder}/answer_key.sha256").read().split()[0], "the answer key changed"
key = json.loads(text); H = {r["clip"].zfill(2): (r["fate"], int(r["frame"]) if r["frame"] else None) for r in csv.DictReader(open(f"{folder}/labels.csv"))}; missing = sorted(set(key["clips"]) - set(H))
if missing: raise SystemExit(f"not scored: {len(missing)} clips have no label yet")
rng = np.random.default_rng(0); lines = ["# Tracker against human labels", "", "| Clips | Tracker | Cannot tell | Precision [95%] | Recall [95%] | Mean timing error (frames) | Pass |", "|---|---|---|---|---|---|---|"]


def rates(rows):
    """rows: (tracker rise, human rise, right, weight)."""
    a = np.array(rows, float); tr, hu, ok, w = a.T; return (ok * w).sum() / max((tr * w).sum(), 1e-9), (ok * w).sum() / max((hu * w).sum(), 1e-9)


for kind in ("model", "simulation"):
    for rule in ("strict", "loose"):
        for unsure in ("left out", "counted wrong"):
            groups, timing, lost = {}, [], 0
            for c, k in key["clips"].items():
                if k["kind"] != kind: continue
                fate, frame = H[c]; tr = k[rule][0] == "rise"; hu = fate == "rises"; lost += fate == "cannot_tell"
                if fate == "cannot_tell" and unsure == "left out": continue
                ok = tr and hu and abs(k[rule][1] - frame) <= 3
                if tr and hu: timing.append(abs(k[rule][1] - frame))
                groups.setdefault(k["stratum"], []).append((tr, hu or (fate == "cannot_tell" and not tr), ok, key["strata"][k["stratum"]]))
            for g in groups.values(): g[:] = [(a, b, c, w / len(g)) for a, b, c, w in g]
            p, r = rates(sum(groups.values(), [])); boot = np.array([rates([g[i] for g in groups.values() for i in rng.integers(len(g), size=len(g))]) for _ in range(2000)]); lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            main = kind == "model" and rule == "strict" and unsure == "left out"; verdict = ("PASS" if p >= .85 and r >= .85 else "NO PASS") if main else ""
            lines.append(f"| {kind} | {rule} | {lost}, {unsure} | {p:.2f} [{lo[0]:.2f}, {hi[0]:.2f}] | {r:.2f} [{lo[1]:.2f}, {hi[1]:.2f}] | {np.mean(timing) if timing else float('nan'):.1f} | {verdict} |")
names = {"rise": "rises", "absorbed": "merges", "collapsed": "shrinks", "wall": "stays"}; agree = {k: np.mean([names[v["strict"][0]] == H[c][0] for c, v in key["clips"].items() if v["kind"] == k]) for k in ("model", "simulation")}
lines += ["", f"Same fate named by human and strict tracker (unweighted): model {agree['model']:.2f}, simulation {agree['simulation']:.2f}."]; open(f"{folder}/score.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
