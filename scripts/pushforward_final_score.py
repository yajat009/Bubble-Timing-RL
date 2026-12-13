# Scores the full pushforward run with the pass rules of Block 3P (future_work/plans/EXPERIMENT_PLAN.md; written before any trained model was scored at these Twall). CPU.
#   python scripts/pushforward_final_score.py [folder] [seeds]     default results/pushforward/full 10,11,12,13,14 (only finished pairs are used; fewer than 5 = "partial")
# --note=... is added to the verdict (for example: exploratory, the pilot said stop).
# Reads <folder>/<A0|A1>_s<k>/eval.pt and unseen.pt, <folder>/S/unseen.pt, <folder>/static/unseen_s<1-3>.pt, and for 97 / 107 the existing S (results/start_state/arms/raw_backbone_s0.pt) and static arm
# (results/tv_seeds/raw_s1-5.pt, full head). Own rollouts unless stated. -> <folder>/summary.json, text table on stdout.
# F(30): strict rule, rises / wall bubbles. F(t) error: the locked formula (loose rule; at 85 / 117, which have no locked reference, the reference is the simulation's continuation of the same windows).
# Two intervals for every difference: paired t over training seeds, and 95% bootstrap over starts within Twall (seeds fixed). A rule with an interval needs both to exclude 0.
import json, os, sys
import numpy as np, torch
from scipy import ndimage, stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NOTE = next((a[7:] for a in sys.argv if a.startswith("--note=")), ""); sys.argv = [a for a in sys.argv if not a.startswith("--note=")]
folder = sys.argv[1] if len(sys.argv) > 1 else "results/pushforward/full"; SEEDS = [int(k) for k in (sys.argv[2] if len(sys.argv) > 2 else "10,11,12,13,14").split(",")]
EDGES = np.array(json.load(open("results/fork_rl/frozen.json"))["size_edges"]); ref = np.load("results/pushforward/reference_eval.npz"); rng, S, H, B = np.random.default_rng(0), {}, 30, 4000
load = lambda p: torch.load(p, weights_only=False); have = lambda k, part: all(os.path.exists(f"{folder}/{a}_s{k}/{part}.pt") for a in ("A0", "A1"))


def describe(r):
    v = np.unpackbits(r["vapor"])[:36 * 128 * 128].reshape(36, 128, 128); sizes = np.concatenate([(lambda s: s[s >= 13])(np.bincount(ndimage.label(v[f])[0].ravel())[1:]) for f in range(5, 36, 5)])
    basic = np.array([sum(b["strict"][0] == "rise" for b in r["bubbles"]), len(r["bubbles"]), v[5:].mean(), float(np.mean(r["flux"][1:])) if "flux" in r else np.nan, 1.0]); when = np.zeros((3, H + 1))       # per size class: rises at frame 1 ... 30, and all bubbles
    for b in r["bubbles"]:
        c = int(np.searchsorted(EDGES, b["size"], side="right")); when[c, H] += 1
        if b["loose"][0] == "rise": when[c, b["loose"][1] - 1] += 1
    return basic, sizes, when


def group(files, walls):
    """models: name -> file. Returns X[name, source][(start, snapshot)], Twall per start, pairs."""
    X, wall = {}, {}
    for name, f in files.items():
        run = load(f); assert not run["failed"], (name, run["failed"])
        for r in run["rows"]: wall[r["start"]] = r["twall"]; X.setdefault((name, r["source"]), {})[r["start"], r["snapshot"]] = describe(r)
    assert set(wall.values()) == set(walls); pairs = sorted(set.intersection(*[set(d) for d in X.values()])); assert all(len(d) == len(pairs) for d in X.values()), {k: len(d) for k, d in X.items()}
    first = next(iter(files)); assert all(np.array_equal(X[n, "sim"][q][0][:3], X[first, "sim"][q][0][:3]) for n in files for q in pairs), "the simulation windows differ between models"; return X, wall, pairs


def analyse(label, files, walls, seeds, locked):
    X, wall, pairs = group(files, walls); starts = sorted({q[0] for q in pairs}); at = {s: i for i, s in enumerate(starts)}; by = {t: np.array([at[s] for s in starts if wall[s] == t]) for t in walls}; out = {}; print(f"\n=== {label}: Twall {walls}, {len(pairs)} pairs, training seeds {seeds}")
    draw = {t: rng.choice(i, size=(B, len(i))) for t, i in by.items()}; arms = {"sim": None, "S": ["S"], "static": [n for n in files if n.startswith("static")], "A0": [f"A0_s{k}" for k in seeds], "A1": [f"A1_s{k}" for k in seeds]}
    def stack(name, source):
        b, w = np.zeros((len(starts), 5)), np.zeros((len(starts), 3, H + 1)); d = X[("S", "sim") if name == "sim" else (name, source)]
        for q in pairs: b[at[q[0]]] += d[q][0]; w[at[q[0]]] += d[q][2]
        return b, w
    for source in ("model", "true"):
        M = {n: stack(n, source) for n in ["sim"] + sum([v for v in arms.values() if v], [])}
        def f30(n, t, i=None): b = M[n][0][by[t] if i is None else i]; b = b.sum(-2); return b[..., 0] / np.maximum(b[..., 1], 1)
        def ft(n, boot=False):
            e, weight = 0.0, 0.0
            for t in walls:
                w = M[n][1][draw[t] if boot else by[t]].sum(-3); sim = M["sim"][1][by[t]].sum(0)                                            # (..., 3, H + 1)
                for c in range(3):
                    target, size = (ref[f"F_{t}_{c}"], float(ref[f"n_{t}_{c}"])) if locked else (np.cumsum(sim[c, :H]) / max(sim[c, H], 1), sim[c, H])
                    e = e + size * np.abs(np.cumsum(w[..., c, :H], -1) / np.maximum(w[..., c, H:], 1) - target).mean(-1); weight += size
            return e / weight
        measures = {**{f"F30 {t}": (lambda n, boot=False, t=t: f30(n, t, draw[t] if boot else None)) for t in walls}, "F(t) error": ft}
        for m, fn in measures.items():
            point = {a: ([float(fn("sim"))] if a == "sim" else [float(fn(n)) for n in names]) for a, names in arms.items()}; boots = {a: np.mean([fn(n, True) for n in (["sim"] if a == "sim" else names)], 0) for a, names in arms.items() if a == "sim" or names}
            q = {a: {"mean": float(np.mean(v)), "runs": v} for a, v in point.items() if v}; text = " ".join(f"{a} {v['mean']:.4f}" for a, v in q.items())
            for a, b in (("A1", "A0"), ("A1", "S"), ("A1", "static"), ("A0", "S"), ("A1", "sim")):
                if b not in q: continue
                d = np.array(point[a]) - (np.array(point[b]) if b == "A0" else q[b]["mean"]); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5 if len(d) > 1 else np.inf; lo, hi = np.percentile(boots[a] - boots[b], [2.5, 97.5])
                if b == "static" and min(len(point[a]), len(point[b])) > 1:                                          # two independent groups of seeds: Welch interval
                    va, vb = np.var(point[a], ddof=1) / len(point[a]), np.var(point[b], ddof=1) / len(point[b]); df = (va + vb) ** 2 / max(va ** 2 / (len(point[a]) - 1) + vb ** 2 / (len(point[b]) - 1), 1e-30); h = stats.t.ppf(.975, df) * (va + vb) ** .5
                q[f"{a}-{b}"] = {"diff": float(d.mean()), "t": [float(d.mean() - h), float(d.mean() + h)], "boot": [float(lo), float(hi)], "seeds": d.tolist()}; text += f"\n      {a}-{b} {d.mean():+.4f}  t [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}]  starts [{lo:+.4f}, {hi:+.4f}]  seeds " + " ".join(f"{x:+.3f}" for x in d)
            out[f"{source} {m}"] = q; print(f"{'own rollouts' if source == 'model' else 'true states '}  {m:11s} {text}")
        for t in walls:
            for a, names in arms.items():
                names = ["sim"] if a == "sim" else names
                if not names: continue
                b = sum(M[n][0][by[t]].sum(0) for n in names); size = np.median(np.concatenate([X[("S", "sim") if n == "sim" else (n, source)][q][1] for n in names for q in pairs if wall[q[0]] == t] or [np.zeros(1)]))
                out[f"{source} state {t} {a}"] = {"size": float(size), "vapor": float(b[2] / b[4]), "flux": float(b[3] / b[4])}
            print(f"  {source} state {t}: " + "; ".join(f"{a} blob {v['size']:.0f} vapor {v['vapor']:.4f} flux {v['flux']:.0f}" for a in arms for v in [out.get(f'{source} state {t} {a}')] if v))
    return out


seeds = [k for k in SEEDS if have(k, "eval")]; assert seeds, "no finished pair"; files = {"S": "results/start_state/arms/raw_backbone_s0.pt", **{f"static{k}": f"results/tv_seeds/raw_s{k}.pt" for k in range(1, 6)}, **{f"{a}_s{k}": f"{folder}/{a}_s{k}/eval.pt" for k in seeds for a in ("A0", "A1")}}
S["explored"] = E = analyse("explored", files, (97, 107), seeds, True)
unseen = [k for k in SEEDS if have(k, "unseen")]; U = None
if unseen and os.path.exists(f"{folder}/S/unseen.pt"):
    files = {"S": f"{folder}/S/unseen.pt", **{f"static{k}": f"{folder}/static/unseen_s{k}.pt" for k in (1, 2, 3) if os.path.exists(f"{folder}/static/unseen_s{k}.pt")}, **{f"{a}_s{k}": f"{folder}/{a}_s{k}/unseen.pt" for k in unseen for a in ("A0", "A1")}}; S["unseen"] = U = analyse("unseen", files, (85, 117), unseen, False)
below = lambda q: q["t"][1] < 0 and q["boot"][1] < 0; above = lambda q: q["t"][0] > 0 and q["boot"][0] > 0
def state_ok(out, t): v = {a: out[f"model state {t} {a}"] for a in ("sim", "S", "A1")}; return {k: bool(abs(v["A1"][k] - v["sim"][k]) <= max(.1 * v["sim"][k], abs(v["S"][k] - v["sim"][k]))) for k in ("size", "vapor", "flux")}
e = E["model F(t) error"]; r1 = {"at most 0.036": e["A1"]["mean"] <= .036, **{f"better than {b}": below(e[f"A1-{b}"]) for b in ("A0", "S", "static")}}; r2 = {t: above(E[f"model F30 {t}"]["A1-A0"]) for t in (97, 107)}
r3 = {t: {**state_ok(E, t), "no overshoot": E[f"model F30 {t}"]["A1"]["mean"] <= E[f"model F30 {t}"]["sim"]["mean"] + .05} for t in (97, 107)}; r4 = {t: {"A1 above A0": U[f"model F30 {t}"]["A1-A0"]["diff"] > 0, "no overshoot": U[f"model F30 {t}"]["A1"]["mean"] <= U[f"model F30 {t}"]["sim"]["mean"] + .05} for t in (85, 117)} if U else None
ok = [all(r1.values()), all(r2.values()), all(all(v.values()) for v in r3.values()), bool(r4) and all(all(v.values()) for v in r4.values())]
verdict = "PASS" if all(ok) else "PASS on the explored Twall only, not confirmed (no unseen Twall)" if all(ok[:3]) and not r4 else "NOT CONFIRMED: rules 1-3 hold, the unseen Twall fail" if all(ok[:3]) else "PARTIAL IMPROVEMENT, not a pass (rules 2 and 3 hold, rule 1 fails)" if ok[1] and ok[2] else "NO PASS"
if len(seeds) < 5 or (U and len(unseen) < 5): verdict += f"; PARTIAL DATA: {len(seeds)} of 5 pairs at 97 / 107, {len(unseen)} of 5 at 85 / 117"
verdict += "; the tracker missed its preset rule against human labels (recall 0.81)" + (f"; {NOTE}" if NOTE else "")
S["rules"] = {"1": r1, "2": r2, "3": r3, "4": r4, "verdict": verdict}; print(f"\nRule 1 {r1}\nRule 2 {r2}\nRule 3 {r3}\nRule 4 {r4}\nVERDICT: {verdict}"); json.dump(S, open(f"{folder}/summary.json", "w"), indent=1, default=float)
