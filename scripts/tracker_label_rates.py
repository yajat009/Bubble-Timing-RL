# Exploratory, written after the labels were scored: does the rise deficit survive when the human labels replace the tracker? CPU, seconds.
#   python scripts/tracker_label_rates.py      -> results/tracker_labels/rates.md
# The 96 clips were drawn from known strata (tracker says rise / other), so the human rise rate of the whole population is the stratum-weighted mean of the labels. Beta(0.5, 0.5) posterior per stratum, 95% intervals.
# Population: own rollouts of the full head (head seeds 0-2) and the simulation, six training Twall.
import csv, json
import numpy as np
key = json.load(open("results/tracker_labels/answer_key.json")); H = {r["clip"].zfill(2): r["fate"] for r in csv.DictReader(open("results/tracker_labels/labels.csv"))}; rng = np.random.default_rng(0); out = {}; L = ["| | Tracker F(30) | Human-label F(30) [95%] |", "|---|---|---|"]
for kind in ("simulation", "model"):
    N = {s: key["strata"][f"{kind}/{s}"] for s in ("rise", "other")}; n = {s: [H[c] == "rises" for c, k in key["clips"].items() if k["stratum"] == f"{kind}/{s}"] for s in N}; total = sum(N.values())
    point = sum(N[s] * np.mean(n[s]) for s in N) / total; draws = sum(N[s] * rng.beta(sum(n[s]) + .5, len(n[s]) - sum(n[s]) + .5, 20000) for s in N) / total; out[kind] = N["rise"] / total, point, draws
    L.append(f"| {kind} | {N['rise'] / total:.3f} ({N['rise']} of {total}) | {point:.3f} [{np.percentile(draws, 2.5):.3f}, {np.percentile(draws, 97.5):.3f}]; rises: {sum(n['rise'])} of {len(n['rise'])} tracker rises, {sum(n['other'])} of {len(n['other'])} others |")
d = out["model"][2] - out["simulation"][2]; L += ["", f"Model minus simulation: tracker {out['model'][0] - out['simulation'][0]:+.3f}; human labels {out['model'][1] - out['simulation'][1]:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}], share of draws below 0: {(d < 0).mean():.2f}"]
open("results/tracker_labels/rates.md", "w").write("# Rise rates from the human labels (exploratory)\n\n" + "\n".join(L) + "\n"); print("\n".join(L))
