# Step 2 (any machine, seconds): all tables and figures from ../events.json and the label files. Run from the repo root.
import csv, itertools, json, re
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
O, WALLS, B = "results/course_analyses", (97, 107), 10000
NAMES = {"S": "S alone", "head": "Pretrained head", "R2": "R2", "R3d": "R3d", "R4": "R4", "event": "Departure-weighted head",
         "rescaledtuned": "Tuned noise", "tuned+R3d": "Tuned + R3d (Exp 6)", "tuned+R4": "Tuned + R4 (Exp 6)"}
COUNTS = ["frozen", "strict", "loose", "rising"]
METRICS = COUNTS + ["heat flux W1", "vapor fraction"]
GATE = ("Experiment 1 gate: NOT passed. Frozen, strict and loose counts come from detectors that failed the hand-label check and are provisional. "
        "Rising counts, heat flux and vapor fraction do not use a departure detector.")


def w1(a, b, q=100):                                        # wasserstein_distance of posttrain_common.py
    if len(a) < 2 or len(b) < 2: return None
    p = (np.arange(q) + 0.5) / q
    return float(np.mean(np.abs(np.quantile(a, p) - np.quantile(b, p))))


def save(name, lines): open(f"{O}/{name}", "w").write("\n".join(lines) + "\n"); print("\n".join(lines), "\n")
def table(head, rows): return ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


# ------------------------------------------------------------------ load, drop exact copies, check against the existing tables
sim, data, hashes, copies = {}, {}, {}, []
for r in sorted(json.load(open(f"{O}/events.json")), key=lambda r: (r["path"] or "").startswith("audit")):
    if r["path"] is None: sim[r["twall"]] = r; continue
    if r["sha1"] in hashes: copies.append((r["path"], hashes[r["sha1"]])); continue
    hashes[r["sha1"]] = r["path"]
    folder, name = r["path"].split("/"); raw = re.match(r"Twall_\d+_(.+)_eval\d+", name)[1]
    seed = re.search(r"_s(\d)$", raw) or re.search(r"_s(\d)$", folder)
    m = re.sub(r"_s\d$", "", raw); r["raw"] = m
    data.setdefault((r["twall"], "S" if m.startswith(("Schaos", "ensS")) else m), {}).setdefault(int(seed[1]) if seed else 0, []).append(r)
for r in (x for d in data.values() for v in d.values() for x in v):
    s = sim[r["twall"]]
    for c in COUNTS: r["ratio " + c] = (len(r[c]) / r["n"]) / (len(s[c]) / s["n"])
    r["vf error"] = abs(r["vapor_fraction"] - s["vapor_fraction"])
# A training seed is used only if all 4 rollouts exist at both temperatures.
dropped = []
for m in NAMES:
    if m == "S": continue
    for s in sorted(set(data[97, m]) | set(data[107, m])):
        if any(len(data[t, m].get(s, [])) != 4 for t in WALLS):
            dropped.append(f"{m} seed {s} ({', '.join(f'{len(data[t, m].pop(s, []))} of 4 rollouts at {t}' for t in WALLS)})")
checks = 0
for f, cols in (("rescored", {"frozen": (0,), "strict": (2,), "loose": (4,)}), ("crossings", {"rising": ()})):
    old = json.load(open(f"results/posttrain/{f}.json"))
    for (t, m), d in data.items():
        if m == "S": continue
        for s, v in d.items():
            if str(s) not in old[f"{t}/{m}"]: continue
            for c, k in cols.items():
                a = sorted(x[0][0] if isinstance(x[0], list) else x[0] for x in old[f"{t}/{m}"][str(s)]) if f == "crossings" else sorted(np.ravel(x[k[0]])[0] for x in old[f"{t}/{m}"][str(s)])
                assert np.allclose(a, sorted(r["ratio " + c] for r in v)), (f, t, m, s, c, a); checks += len(a)
print("checked", checks, "counts against rescored.json and crossings.json; copies dropped", len(copies), "; seeds dropped", dropped)
MATCHED = (0, 1, 2)
seedmean = lambda t, m, key, seeds=None: np.array([np.mean([r[key] for r in v]) for s, v in sorted(data[t, m].items()) if seeds is None or s in seeds])
used = lambda m: ", ".join(map(str, sorted(data[97, m])))
DATA_NOTE = [f"- S alone: 16 rollouts per temperature (8 on V100, 8 on A30). The 8 audit_S rollouts are bit-identical copies of the V100 ones ({len(copies)} files), so they are counted once. S is one checkpoint: it has no training seeds.",
             "- Other methods: 4 rollouts of 1,895 frames per training seed and temperature. One simulation per temperature."] + [f"- Left out, evaluation not complete: {d}." for d in dropped]

# ------------------------------------------------------------------ 1. ranking
def errors(t, seeds, of_mean=False):
    """Error per method and metric: mean over seeds of |ratio - 1| (the rate_error rule of summarize_exp5_v2.py), or |mean ratio - 1|."""
    E = []
    for m in NAMES:
        row = []
        for c in COUNTS:
            x = seedmean(t, m, "ratio " + c, seeds); row.append(abs(x.mean() - 1) if of_mean else np.abs(x - 1).mean())
        E.append(row + [seedmean(t, m, "heat_flux_w1", seeds).mean(), seedmean(t, m, "vf error", seeds).mean()])
    return np.array(E)
def taus(E): return np.array([[stats.kendalltau(E[:, i], E[:, j])[0] for j in range(6)] for i in range(6)])
rng = np.random.default_rng(0)
L = ["# 1. Does the ranking of methods depend on the metric?", "", GATE, "", "## Method", "",
     "- Error of a count: |count ratio to simulation - 1|, per training seed (mean of its rollouts), then averaged over seeds (the `rate_error` rule of `summarize_exp5_v2.py`). Heat flux W1 and vapor fraction: distance per rollout, then the same averaging. Rank 1 = smallest error.",
     "- Main table: training seeds 0-2 for every trained method (the same 3 pretrained heads).", *DATA_NOTE,
     "- Kendall tau: 1 = same order, 0 = unrelated, -1 = reversed. With 9 methods, |tau| must be at least 0.56 for p < 0.05, without correction for 15 pairs. The methods share backbones and heads, so they are not independent.",
     "- Rank range: 2.5-97.5% of the rank when the 3 seeds are resampled (the same seeds for all methods). For S, its 16 rollouts are resampled.", ""]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True); R1 = {}; T1 = {}
for ax, t in zip(axes, WALLS):
    E = errors(t, MATCHED); R = stats.rankdata(E, axis=0, method="min").astype(int); tau = taus(E); R1[t], T1[t] = R, tau
    keys = ["ratio " + c for c in COUNTS] + ["heat_flux_w1", "vf error"]
    V = {m: np.array([[np.mean([r[k] for r in data[t, m][s]]) for k in keys] for s in MATCHED]) for m in NAMES if m != "S"}
    VS = np.array([[r[k] for k in keys] for r in data[t, "S"][0]]); boot = []
    for _ in range(2000):
        pick = rng.integers(0, 3, 3); e = []
        for m in NAMES:
            x = VS[rng.integers(0, len(VS), len(VS))].mean(0)[None] if m == "S" else V[m][pick]
            e.append(np.r_[np.abs(x[:, :4] - 1).mean(0), x[:, 4:].mean(0)])
        boot.append(stats.rankdata(e, axis=0, method="min"))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    L += [f"## Twall {t}: rank (error) [rank range]", ""] + table(["Method"] + METRICS, [[NAMES[m]] + [f"{R[i, k]} ({E[i, k]:.3g}) [{lo[i, k]:.0f}-{hi[i, k]:.0f}]" for k in range(6)] for i, m in enumerate(NAMES)])
    L += ["", f"Kendall tau, Twall {t} (measured)", ""] + table([""] + METRICS, [[METRICS[i]] + [f"{tau[i, j]:.2f}" for j in range(6)] for i in range(6)])
    Ea, Em = errors(t, None), errors(t, MATCHED, True)
    L += ["", "Sensitivity, tau of rising against frozen / strict / loose / heat flux / vapor fraction:", ""] + [f"- {n}: " + " / ".join(f"{taus(x)[3, j]:.2f}" for j in (0, 1, 2, 4, 5)) for n, x in
          (("main (seeds 0-2, mean of seed errors)", E), ("all complete seeds", Ea), ("error of the mean ratio, seeds 0-2", Em))] + [""]
    ax.imshow(R, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#1c5cab", "#86b6ef", "#eef4fc"]), vmin=1, vmax=9, aspect="auto")
    for i, k in itertools.product(range(9), range(6)): ax.text(k, i, R[i, k], ha="center", va="center", color="white" if R[i, k] <= 3 else "#222", fontsize=11)
    ax.set_xticks(range(6), ["frozen", "strict", "loose", "rising", "heat flux\nW1", "vapor\nfraction"]); ax.set_yticks(range(9), NAMES.values())
    ax.set_xticks(np.arange(-.5, 6), minor=True); ax.set_yticks(np.arange(-.5, 9), minor=True); ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0); ax.spines[:].set_visible(False); ax.set_title(f"Twall {t}", loc="left", fontsize=11)
fig.suptitle("Rank of each method by metric (1, dark = closest to the simulation; training seeds 0-2)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig(f"{O}/ranking.png", dpi=200); plt.close(fig)
RANK = L

# ------------------------------------------------------------------ 2. bootstrap
def ci(x): return np.percentile(x[rng.integers(0, len(x), (B, len(x)))].mean(1), [2.5, 97.5])
def tci(x): return x.mean() + np.array([-1, 1]) * stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
BOOT = ["# 2. Uncertainty over training seeds", "", GATE, "", "## Method", "",
        f"- {B:,} bootstrap resamples of the training seeds with replacement. Each seed is the mean of its 4 rollouts. Rollouts are not resampled (changed from the first plan on request).",
        "- The simulation count is held fixed. There is one simulation per temperature, so its own sampling error is not in these intervals.",
        "- **With 3 seeds there are only 10 different resamples, and the interval can never be wider than the smallest and largest seed. It is too narrow.** The t interval (assumes normal seed means) is given next to it; use it when the two disagree.",
        "- S alone is one checkpoint, so a seed interval does not exist. Its interval resamples its 16 rollouts and shows chaos of the rollout only. Do not compare its width with the others.", *DATA_NOTE, ""]
S2 = {}
for t in WALLS:
    rows = []
    for m in NAMES:
        for c in ("rising", "frozen"):
            x = np.array([r["ratio " + c] for r in data[t, "S"][0]]) if m == "S" else seedmean(t, m, "ratio " + c)
            a, b = ci(x), tci(x); S2[t, m, c] = x.mean(), a, b
            rows.append([NAMES[m], c, "16 rollouts" if m == "S" else used(m), f"{x.mean():.2f}", f"[{a[0]:.2f}, {a[1]:.2f}]", f"[{b[0]:.2f}, {b[1]:.2f}]"])
    BOOT += [f"## Twall {t}: ratio to simulation (measured)", ""] + table(["Method", "Count", "Seeds", "Mean", "95% bootstrap", "95% t"], rows) + [""]
common = sorted(set(data[97, "tuned+R3d"]) & set(data[97, "rescaledtuned"]))
P = {(t, c): np.array([np.mean([r["ratio " + c] for r in data[t, "tuned+R3d"][s]]) - np.mean([r["ratio " + c] for r in data[t, "rescaledtuned"][s]]) for s in common]) for t in WALLS for c in ("rising", "frozen")}
P["both", "rising"] = (P[97, "rising"] + P[107, "rising"]) / 2
BOOT += ["## Paired difference in rising ratio: (tuned + R3d) - (tuned noise), same seed (measured)", ""] + table(["Twall"] + [f"seed {s}" for s in common], [[("mean of 97 and 107" if t == "both" else t)] + [f"{v:+.3f}" for v in P[t, "rising"]] for t in (97, 107, "both")]) + [""]
rows = []; groups = {"0-2 (exploratory, found the claim)": [s for s in common if s < 3], "new seeds only": [s for s in common if s > 2], "all complete": common}; PD = {}
for t in (97, 107, "both"):
    for g, ss in groups.items():
        x = P[t, "rising"][[common.index(s) for s in ss]]
        if len(x) < 2: rows.append(["both" if t == "both" else t, g, len(x), f"{x.mean():+.3f}" if len(x) else "-", "-", "-"]); continue
        a, b = ci(x), tci(x); PD[t, g] = x.mean(), a, b, len(x)
        rows.append([t, f"{g}: {', '.join(map(str, ss))}", len(x), f"{x.mean():+.3f}", f"[{a[0]:+.3f}, {a[1]:+.3f}]", f"[{b[0]:+.3f}, {b[1]:+.3f}]"])
BOOT += table(["Twall", "Seeds", "n", "Mean", "95% bootstrap", "95% t"], rows) + [""]

# ------------------------------------------------------------------ 3. agreement (matching copied from score_two_label_sets_v2.py, same rule as score_labels_v2.py)
key = json.load(open("results/exp1_labels/answer_key.json"))
def read(path):
    out = {c: [] for c in key}
    for r in csv.DictReader(open(path)):
        if r["category"].strip() == "departure": out[f"{int(r['clip']):02d}"].append((int(r["frame"]), float(r["x"])))
    return {c: sorted(v) for c, v in out.items()}
def matches(a, b):
    I, J = set(), set()
    for _, i, j in sorted((abs(p[0] - q[0]), i, j) for i, p in enumerate(a) for j, q in enumerate(b) if abs(p[0] - q[0]) <= 3 and abs(p[1] - q[1]) <= 10):
        if i not in I and j not in J: I.add(i); J.add(j)
    return len(I)
sets = {"set 1": read("results/exp1_labels/labels.csv"), "set 2": read("results/exp1_second_labeler/labels_40of40.csv"), "detector": {c: [tuple(e) for e in v["detector_events"]] for c, v in key.items()}}
rows, F1 = [], {}
PAIRS = (("set 1", "set 2"), ("detector", "set 1"), ("detector", "set 2"))
for kind in ("simulation", "rollout"):
    C = [c for c in key if key[c]["kind"] == kind]; pick = rng.integers(0, len(C), (B, len(C))); dist = {}
    for a, b in PAIRS:
        N = np.array([(matches(sets[a][c], sets[b][c]), len(sets[a][c]), len(sets[b][c])) for c in C]); m, n, k = N.sum(0)
        z = N[pick].sum(1); dist[a, b] = 2 * z[:, 0] / np.maximum(z[:, 1] + z[:, 2], 1); lo, hi = np.percentile(dist[a, b], [2.5, 97.5]); F1[kind, a, b] = 2 * m / (n + k), lo, hi
        rows.append([kind, f"{a} vs {b}", len(C), n, k, m, f"{m / n:.2f}", f"{m / k:.2f}", f"**{2 * m / (n + k):.2f}**", f"[{lo:.2f}, {hi:.2f}]"])
    for b in ("set 1", "set 2"): F1[kind, "diff", b] = np.percentile(dist["detector", b] - dist["set 1", "set 2"], [2.5, 97.5])
AGREE = ["# 3. Detector against people, and people against people", "", "## Method", "",
         "- Exp 1 clips. Match within 3 frames and 10 px, closest first, one to one (the rule of `score_labels_v2.py`). Only rows marked `departure` count. F1 = 2 x matched / (events in A + events in B).",
         "- 95% interval: bootstrap over clips. Detector: the frozen 512 x 512 detector, events from `answer_key.json`.",
         "- The matched counts agree with `two_label_sets.md` (it gives precision and recall, not F1).",
         "- Set 1: Yajat, a quick pass. Set 2: a person clicked through the clips, as reported by Yajat; it is not confirmed that they worked without seeing set 1 or the results.", "",
         *table(["Clips", "A vs B", "Clips (n)", "Events A", "Events B", "Matched", "Matched / A", "Matched / B", "F1", "95% (clips)"], rows), ""]

# ------------------------------------------------------------------ 4. timing without a detector
WIN = 100
def windows(ev, n): return np.histogram(ev, bins=np.arange(0, n // WIN * WIN + 1, WIN) - .5)[0]
def fano(ev, n): c = windows(ev, n); return c.mean(), c.var(ddof=1) / c.mean() if c.mean() else np.nan
def ks(w): return stats.kstest(w, "expon", method="asymp")[0] if len(w) > 1 else np.nan
TIME = ["# 4. Timing of rising bubbles, without a departure detector", "", "## Method", "",
        "- Event: a bubble center passes 1 length unit (`crossing_frames`, height 8 rows). Waiting time: frames between one crossing and the next anywhere on the heater (0 if two in one frame).",
        "- W1 to the simulation: `wasserstein_distance` of `posttrain_common.py`, in frames. Fano factor: variance / mean of the count in separate 100-frame windows (18 per rollout); 1 = Poisson, below 1 = more regular, above 1 = bursts.",
        "- Time rescaling: waiting time x the simulation's crossing rate, then the Kolmogorov-Smirnov (KS) distance to Exp(1). 0 = a Poisson process with the simulation's rate. **The simulation is not exactly Poisson, so the target is the simulation's own KS value, not 0.**",
        "- KS, own rate: the same with each rollout's own rate. It removes the rate error and leaves only the shape. (Added; it was not in the request.)",
        "- Values: per rollout, mean over rollouts, then mean +- std over training seeds (S: over 16 rollouts). Seeds: all complete ones. No p-values: waiting times are whole frames and not independent.",
        "- Noise floor: first half of the simulation against its second half.", *DATA_NOTE, ""]
T4 = {}; fig, axes = plt.subplots(2, 10, figsize=(19, 4.8), sharex=True, sharey=True)
for ti, t in enumerate(WALLS):
    s = sim[t]; ws = np.diff(s["rising"]); lam = len(s["rising"]) / s["n"]; f = fano(s["rising"], s["n"])
    h = s["n"] // 2; ev = np.array(s["rising"]); floor = w1(np.diff(ev[ev < h]), np.diff(ev[ev >= h])); halves = [fano(ev[ev < h], h)[1], fano(ev[ev >= h] - h, s["n"] - h)[1]]
    T4[t, "sim"] = dict(w=ws.mean(), fano=f[1], ks=ks(ws * lam), own=ks(ws / ws.mean()), floor=floor)
    rows = [["**Simulation**", "1 run", len(ws) + 1, f"{ws.mean():.1f} / {np.median(ws):.0f}", f"(halves: {floor:.1f})", f"{f[0]:.2f}", f"{f[1]:.2f} (halves {halves[0]:.2f}, {halves[1]:.2f})", f"{ks(ws * lam):.2f}", f"{ks(ws / ws.mean()):.2f}"]]
    pits = {"Simulation": 1 - np.exp(-ws * lam)}
    for m in NAMES:
        per = {sd: np.array([(np.diff(r["rising"]).mean(), np.median(np.diff(r["rising"])), w1(np.diff(r["rising"]), ws), *fano(r["rising"], r["n"]), ks(np.diff(r["rising"]) * lam), ks(np.diff(r["rising"]) / np.diff(r["rising"]).mean())) for r in v]) for sd, v in data[t, m].items()}
        x = per[0] if m == "S" else np.array([v.mean(0) for v in per.values()]); a, b = x.mean(0), x.std(0, ddof=1); T4[t, m] = dict(w=a[0], w1=a[2], fano=a[4], ks=a[5], own=a[6], sd=b)
        pits[NAMES[m]] = np.concatenate([1 - np.exp(-np.diff(r["rising"]) * lam) for v in data[t, m].values() for r in v])
        rows.append([NAMES[m], "16 rollouts" if m == "S" else used(m), sum(len(r["rising"]) for v in data[t, m].values() for r in v), f"{a[0]:.1f} / {a[1]:.0f}"] + [f"{a[k]:.2f} +- {b[k]:.2f}" for k in (2, 3, 4, 5, 6)])
    TIME += [f"## Twall {t} (simulation: {100 * lam:.2f} crossings per 100 frames; measured)", ""] + table(["Method", "Seeds", "Crossings", "Waiting time mean / median", "W1 to simulation", "Count per 100 frames", "Fano factor", "KS, simulation rate", "KS, own rate"], rows) + [""]
    for ax, (n, u) in zip(axes[ti], pits.items()):
        ax.hist(u, bins=np.linspace(0, 1, 11), density=True, color="#52514e" if n == "Simulation" else "#2a78d6", edgecolor="white", lw=1); ax.axhline(1, color="#222", lw=1, ls="--")
        ax.set_title(n.replace(" (Exp 6)", "").replace("Departure-weighted", "Dep.-weighted"), fontsize=9, loc="left"); ax.spines[["top", "right"]].set_visible(False); ax.set_xticks([0, .5, 1])
    axes[ti, 0].set_ylabel(f"Twall {t}\ndensity")
fig.supxlabel("PIT value 1 - exp(-waiting time x simulation rate)", fontsize=10)
fig.suptitle("Rising-bubble waiting times after time rescaling (dashed: Poisson at the simulation's rate; mass on the right: waits too long)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig(f"{O}/timing_pit.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------------ 5. structure
STR = ["# 5. Bubble size at 1 length unit, and time attached to the wall", "", "## Method", "",
       "- Area: cells of the 128 x 128 mask (1 cell = 16 full-resolution pixels) in the frame in which the bubble is counted by `crossing_frames` (height 1 length unit). Bubbles under 4 cells are never counted.",
       "- Attached time: for each departure of the **frozen detector (gate not passed, so provisional)**, the number of frames in a row, ending at the last attached frame, in which the bubble touches the bottom row. It is followed back by largest overlap. The chain ends at no parent, a parent off the wall, or a parent that itself departed (a new bubble on its stub).",
       "- The detector event is the repo's. The backward chain is new, because the repo had no attached-time measure. When bubbles merge, the chain follows the parent with the largest overlap. Bubbles that collapse on the wall are not included. Chains that reach the first frame are dropped.",
       "- Pooled over all rollouts and complete seeds. W1 in cells or frames. 'Seed medians': range of the per-seed median (S: V100 and A30 groups). Noise floor: first half of the simulation against its second half.", *DATA_NOTE, ""]
T5 = {}
for t in WALLS:
    for lab, get in (("Area at crossing (cells)", lambda r: [(f, a) for f, a in zip(r["rising"], r["crossing_area"])]), ("Attached time before lift-off (frames)", lambda r: [tuple(x) for x in r["attached"]])):
        vals = lambda r: [a for _, a in get(r) if a is not None]
        s = sim[t]; ref = np.array(vals(s)); h = s["n"] // 2; fl = w1([a for f, a in get(s) if f < h and a is not None], [a for f, a in get(s) if f >= h and a is not None])
        q = lambda x: "{1:.0f} ({0:.0f}-{2:.0f})".format(*np.percentile(x, [25, 50, 75]))
        rows = [["**Simulation**", "1 run", len(ref), q(ref), f"{ref.mean():.1f}", f"(halves: {fl:.1f})", "", sum(a is None for _, a in get(s))]]; T5[t, lab[:4], "sim"] = np.median(ref), fl
        for m in ("S", "head", "rescaledtuned", "R3d"):
            x = np.concatenate([vals(r) for v in data[t, m].values() for r in v])
            g = {k: np.concatenate([vals(r) for r in data[t, "S"][0] if r["raw"] == k]) for k in {r["raw"] for r in data[t, "S"][0]}} if m == "S" else {k: np.concatenate([vals(r) for r in v]) for k, v in data[t, m].items()}
            md = [np.median(v) for v in g.values()]; T5[t, lab[:4], m] = np.median(x), w1(x, ref)
            rows.append([NAMES[m], "16 rollouts" if m == "S" else used(m), len(x), q(x), f"{x.mean():.1f}", f"{w1(x, ref):.1f}", f"{min(md):.0f}-{max(md):.0f}", sum(a is None for v in data[t, m].values() for r in v for _, a in get(r))])
        STR += [f"## Twall {t}: {lab} (measured)", ""] + table(["Source", "Seeds", "Bubbles", "Median (IQR)", "Mean", "W1 to simulation", "Seed medians", "Dropped (start unknown)"], rows) + [""]

if __name__ == "__main__":
    try: notes = json.load(open(f"{O}/code/notes.json"))     # findings text, written after reading the numbers
    except FileNotFoundError: notes = {}
    for f, x in (("ranking.md", RANK), ("bootstrap.md", BOOT), ("agreement.md", AGREE), ("timing_detectorfree.md", TIME), ("structure.md", STR)):
        save(f, x + (["## What it shows", ""] + notes[f] if f in notes else []))
