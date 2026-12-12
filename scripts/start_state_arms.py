# Start-state test, head arms compared: does removing the head fix F(30) for ALL wall bubbles, and does it overshoot? CPU.
#   python scripts/start_state_arms.py results/start_state/arms     reads raw_backbone_s0.pt, raw_zero_s0.pt, raw_s0.pt there and the Lambda noise runs results/start_state/start_state/raw_s*.pt
#                                                                    -> <folder>/summary.json, text table on stdout
# "true" = forks from the simulation's own frames (every arm starts from the same bubbles), "model" = forks from each arm's own 100-200 frame rollout (each arm has its own bubbles there).
# F30 = share of wall bubbles that rise within 30 frames (strict rule). Differences: 95% bootstrap over starts, the same resampled starts in both terms. Only (start, snapshot) pairs present in every arm.
import glob, json, sys
import numpy as np, torch
from scipy import ndimage
folder = sys.argv[1]; LAMBDA = sorted(glob.glob("results/start_state/start_state/raw_s*.pt")); rng = np.random.default_rng(0)
FILES = {"noise": LAMBDA, "noise_hpc3": [f"{folder}/raw_s0.pt"], "zero": [f"{folder}/raw_zero_s0.pt"], "backbone": [f"{folder}/raw_backbone_s0.pt"]}
EDGES = np.array(json.load(open("results/fork_rl/frozen.json"))["size_edges"]); CLASSES = ("small", "medium", "large", "all")
size_class = lambda size: CLASSES[int(np.searchsorted(EDGES, size, side="right"))]


def describe(r):
    """Per fork: rises and wall bubbles per class, and over forecast frames 5, 10, ..., 35: median size of blobs of at least 13 cells, vapor share; mean heat flux of frames 1-35."""
    v = np.unpackbits(r["vapor"])[:36 * 128 * 128].reshape(36, 128, 128); sizes = []
    for f in range(5, 36, 5): s = np.bincount(ndimage.label(v[f])[0].ravel())[1:]; sizes.append(s[s >= 13])
    sizes = np.concatenate(sizes); out = {"sizes": sizes, "vapor": v[5:].mean(), "flux": float(np.mean(r["flux"][1:])) if "flux" in r else np.nan}
    for c in CLASSES:
        g = [b["strict"][0] == "rise" for b in r["bubbles"] if c == "all" or size_class(b["size"]) == c]; out["rise_" + c], out["n_" + c] = sum(g), len(g)
    return out


data = {}                                                # (arm, source) -> {(start, snapshot): [fork description per seed]}, twall per start
wall = {}
for arm, files in FILES.items():
    for k, f in enumerate(files):
        run = torch.load(f, weights_only=False); print(arm, f, "rows", len(run["rows"]), "failed starts", run.get("failed", []))
        for r in run["rows"]:
            wall[r["start"]] = r["twall"]
            if r["source"] != "sim" or (arm == "noise_hpc3"): data.setdefault((("sim", "sim") if r["source"] == "sim" else (arm, r["source"])), {}).setdefault((r["start"], r["snapshot"]), []).append(describe(r))
pairs = set.intersection(*[set(d) for d in data.values()]); summary = {}


def pooled(d, t, num, den):
    """Per start (one row per start of wall t): sums of numerator and denominator over snapshots and seeds, each seed weighing 1 / seeds."""
    starts = sorted(s for s in wall if wall[s] == t); out = np.zeros((len(starts), 2))
    for i, s in enumerate(starts):
        for q in pairs:
            if q[0] == s: out[i] += np.mean([[num(x), den(x)] for x in d[q]], 0)
    return out


def compare(name, t, num, den, sources=("true", "model")):
    sim = pooled(data["sim", "sim"], t, num, den); ix = rng.integers(len(sim), size=(4000, len(sim))); ratio = lambda a: a.sum(-2)[..., 0] / np.maximum(a.sum(-2)[..., 1], 1e-9)
    for source in sources:
        col = {"sim": sim, **{a: pooled(data[a, source], t, num, den) for a in FILES}}; q = {a: float(ratio(v)) for a, v in col.items()}; q["n"] = {a: float(v[:, 1].sum()) for a, v in col.items()}; text = ""
        for a, b in (("noise", "sim"), ("zero", "sim"), ("backbone", "sim"), ("backbone", "noise")):
            d = ratio(col[a][ix]) - ratio(col[b][ix]); lo, hi = np.nanpercentile(d, [2.5, 97.5]); q[f"{a}-{b}"] = [q[a] - q[b], float(lo), float(hi)]; text += f"  {a}-{b} {q[a] - q[b]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        summary[f"{name}/{t}/{source}"] = q; print(f"{name:14s} {t} {source:5s}  " + " ".join(f"{a} {q[a]:.3f}" for a in col) + text + f"  n sim {q['n']['sim']:.0f} backbone {q['n']['backbone']:.0f}")


print("pairs:", len(pairs))
for t in (97, 107):
    for c in CLASSES: compare("F30/" + c, t, lambda x: x["rise_" + c], lambda x: x["n_" + c])
    compare("rises per fork", t, lambda x: x["rise_all"], lambda x: 1.0)                  # overshoot: the number of rising bubbles, not only their share
    compare("wall bubbles", t, lambda x: x["n_all"], lambda x: 1.0); compare("vapor share", t, lambda x: x["vapor"], lambda x: 1.0)
    for source in ("sim", "true", "model"):
        for a in (("sim",) if source == "sim" else tuple(FILES)):
            g = [x for q, v in data[a, source].items() if q in pairs and wall[q[0]] == t for x in v]; z = np.concatenate([x["sizes"] for x in g]); fl = [x["flux"] for x in g if np.isfinite(x["flux"])]
            summary[f"state/{t}/{source}/{a}"] = {"median_size": float(np.median(z)), "flux": float(np.mean(fl)) if fl else None}
            print(f"state          {t} {source:5s} {a:10s} median blob {np.median(z):.0f} cells  heat flux {np.mean(fl) if fl else float('nan'):.0f}")
json.dump(summary, open(f"{folder}/summary.json", "w"), indent=1)
