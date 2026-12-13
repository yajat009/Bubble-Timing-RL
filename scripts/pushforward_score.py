# Scores the pushforward pilot with the conditions and the ordered decision table of Block 3P (future_work/plans/EXPERIMENT_PLAN.md, written before the run). Development Twall only. CPU.
#   python scripts/pushforward_score.py [folder] [reference_train.npz] [--extended]       default results/pushforward/pilot; reads <folder>/<S, A0_s0, A0_s1, A1_s0, A1_s1>/raw_backbone_s0.pt and onestep.json
#                                                                         -> <folder>/summary.json, text table on stdout. --extended: the 8,000-step run, where anything but a go is a stop.
# F(30): rises / wall bubbles, strict rule, pooled over Twall, snapshots, starts and training seeds. F(t) error: the locked formula (loose rule, Twall x size strata weighted by the simulation's counts), mean over seeds.
# The decision uses point estimates. The printed 95% intervals resample starts within Twall, for fixed training seeds.
import json, os, sys
import numpy as np, torch
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lifecycle as lc
argv = [a for a in sys.argv[1:] if a != "--extended"]; extended = "--extended" in sys.argv; folder = argv[0] if argv else "results/pushforward/pilot"; ref = np.load(argv[1] if len(argv) > 1 else "results/pushforward/reference_train.npz")
DEV, MODELS = (94, 102, 110), {"S": ["S"], "A0": ["A0_s0", "A0_s1"], "A1": ["A1_s0", "A1_s1"]}; EDGES = np.array(json.load(open("results/fork_rl/frozen.json"))["size_edges"]); rng, S = np.random.default_rng(0), {}
COLS = ("rise", "bubbles", "vapor", "flux", "forks")


def describe(r):
    v = np.unpackbits(r["vapor"])[:36 * 128 * 128].reshape(36, 128, 128); sizes = [np.bincount(ndimage.label(v[f])[0].ravel())[1:] for f in range(5, 36, 5)]
    return np.array([sum(b["strict"][0] == "rise" for b in r["bubbles"]), len(r["bubbles"]), v[5:].mean(), float(np.mean(r["flux"][1:])), 1.0]), np.concatenate([s[s >= 13] for s in sizes]), [(b["size"], *b["loose"][:2]) for b in r["bubbles"]]


X, wall, sim = {}, {}, None
for name in sum(MODELS.values(), []):
    run = torch.load(f"{folder}/{name}/raw_backbone_s0.pt", weights_only=False); assert not run["failed"] and len(run["done"]) == 72, (name, run["failed"], len(run["done"]))
    for r in run["rows"]: wall[r["start"]] = r["twall"]; X.setdefault((name, r["source"]), {})[r["start"], r["snapshot"]] = describe(r)
    masks = {(r["start"], r["snapshot"]): r["vapor"] for r in run["rows"] if r["source"] == "sim"}; sim = sim or masks; assert masks.keys() == sim.keys() and all(np.array_equal(masks[q], sim[q]) for q in sim), "the simulation windows differ between models"
assert set(wall.values()) == set(DEV), "development Twall only"; pairs = sorted(sim); starts = sorted({q[0] for q in pairs}); at = {s: i for i, s in enumerate(starts)}; print("start / time pairs:", len(pairs))
draw = np.concatenate([rng.choice([at[s] for s in starts if wall[s] == t], size=(4000, sum(wall[s] == t for s in starts))) for t in DEV], 1)


def rows(model, source): return [X["S", "sim"]] if model == "sim" else [X[n, source] for n in MODELS[model]]


def table(model, source, walls=DEV, snapshots=(20, 30, 40)):
    m, sizes = np.zeros((len(starts), 5)), []
    for d in rows(model, source):
        for q in pairs:
            if wall[q[0]] in walls and q[1] in snapshots: m[at[q[0]]] += d[q][0]; sizes.append(d[q][1])
    t = dict(zip(COLS, m.sum(0))); return {"F30": t["rise"] / max(t["bubbles"], 1), "vapor": t["vapor"] / t["forks"], "flux": t["flux"] / t["forks"], "size": float(np.median(np.concatenate(sizes))) if sum(map(len, sizes)) else 0.0, "bubbles": t["bubbles"] / len(rows(model, source))}, m


def ft_error(d):
    strata = [(t, k) for t in DEV for k in range(3)]; w = np.array([float(ref[f"n_{t}_{k}"]) for t, k in strata]); e = []
    for t, k in strata: part = [f[1:] for q in pairs if wall[q[0]] == t for f in d[q][2] if np.searchsorted(EDGES, f[0], side="right") == k]; e.append(np.abs((lc.incidence(part) if part else 0.0) - ref[f"F_{t}_{k}"]).mean())           # no bubbles left in a stratum: nothing rises
    return float(np.dot(w / w.sum(), e))


for source in ("true", "model"):
    for label, walls, snaps in [("all", DEV, (20, 30, 40))] + [(f"Twall {t}", (t,), (20, 30, 40)) for t in DEV] + [(f"after {5 * k} frames", DEV, (k,)) for k in (20, 30, 40)]:
        T = {a: table(a, source, walls, snaps) for a in ("sim", *MODELS)}; S[f"{source}/{label}"] = {a: v[0] for a, v in T.items()}; print(f"\n{'true states' if source == 'true' else 'own rollouts'}, {label}")
        boot = {a: (lambda b: b[:, 0] / np.maximum(b[:, 1], 1))(v[1][draw].sum(1)) for a, v in T.items()}
        for a, (v, _) in T.items(): print(f"  {a:4s} F30 {v['F30']:.3f}  median blob {v['size']:.0f}  vapor {v['vapor']:.4f}  flux {v['flux']:.0f}  bubbles {v['bubbles']:.0f}" + "".join(f"  minus {b} {v['F30'] - T[b][0]['F30']:+.3f} [%+.3f, %+.3f]" % tuple(np.percentile(boot[a] - boot[b], [2.5, 97.5])) for b in ("sim", "S", "A0") if b != a and a != "sim"))
E = {src: {n: ft_error(X[n, src]) for n in sum(MODELS.values(), [])} for src in ("true", "model")}; E_sim = ft_error(X["S", "sim"]); err = {src: {a: float(np.mean([E[src][n] for n in names])) for a, names in MODELS.items()} for src in E}
one = {n: json.load(open(f"{folder}/{n}/onestep.json"))["mean"] for n in sum(MODELS.values(), [])}; loss = {a: float(np.mean([one[n] for n in names])) for a, names in MODELS.items()}
seeds = []
for a0, a1 in zip(MODELS["A0"], MODELS["A1"]): f = [sum(X[n, "model"][q][0][0] for q in pairs) / max(sum(X[n, "model"][q][0][1] for q in pairs), 1) for n in (a0, a1)]; seeds.append(f[1] - f[0])
print(f"\nF(t) error, own rollouts: {err['model']} per run {E['model']}; true states {err['true']}; simulation itself {E_sim:.4f}\none-step loss: {loss} per run {one}\nA1 minus A0 in F30 (own rollouts) per seed: {[round(x, 3) for x in seeds]}")

M, T = S["model/all"], S["true/all"]; gap = M["sim"]["F30"] - M["S"]["F30"]; assert gap > 0, "S has no deficit on the development Twall"; gain, share = M["A1"]["F30"] - M["A0"]["F30"], {a: (M[a]["F30"] - M["S"]["F30"]) / gap for a in ("A0", "A1")}
close = lambda group, key: (lambda v: bool(abs(v["A1"][key] - v["sim"][key]) <= max(.1 * v["sim"][key], abs(v["S"][key] - v["sim"][key]))))(S[f"model/{group}"]); state = {f"{g} {k}": close(g, k) for g in ("all", "Twall 110") for k in ("size", "vapor", "flux")}
c1 = gain >= .04 and min(seeds) > 0; c2 = share["A1"] >= 1 / 3 and err["model"]["A1"] < min(err["model"]["S"], err["model"]["A0"]); c3 = all(state.values()) and M["A1"]["F30"] <= M["sim"]["F30"] + .05
c4 = T["A1"]["F30"] >= T["A0"]["F30"] - .02 and loss["A1"] <= 1.05 * loss["A0"]; under = share["A0"] >= 1 / 3 and err["model"]["A0"] < err["model"]["S"]
if not (c3 and c4): decision = "STOP: condition " + " and ".join(n for n, c in (("3", c3), ("4", c4)) if not c) + " fails"
elif under: decision = "PAUSE: A0 alone closes a third of the gap and beats S; S was under-trained, redesign"
elif c1 and c2: decision = "GO to the full run (needs Yajat's separate OK)"
elif gain < .02 or min(seeds) < 0 < max(seeds): decision = "STOP: A1 minus A0 is below 0.02 or the two seeds disagree"
else: decision = "STOP: no go after the extension" if extended else "EXTEND both arms once to 8,000 steps"
if extended and not decision.startswith(("GO", "STOP")): decision = "STOP: no go after the extension (" + decision + ")"
print(f"\n(1) A1 minus A0 {gain:+.3f}, both seeds positive {min(seeds) > 0}: {c1}\n(2) share of the gap closed A1 {share['A1']:.2f} (A0 {share['A0']:.2f}), F(t) error below S and A0: {c2}\n(3) state {state}, no overshoot {M['A1']['F30'] <= M['sim']['F30'] + .05}: {c3}\n(4) true-state F30 A1 minus A0 {T['A1']['F30'] - T['A0']['F30']:+.3f}, one-step loss ratio {loss['A1'] / loss['A0']:.3f}: {c4}\nA0 alone: {under}\nDECISION: {decision}")
S["decision"] = dict(gain=gain, seeds=seeds, share=share, ft_error=err, ft_error_sim=E_sim, onestep=loss, conditions=[c1, c2, c3, c4], state=state, a0_alone=under, decision=decision); json.dump(S, open(f"{folder}/summary.json", "w"), indent=1, default=float)
