# Picks the near-wall gate height with the rule of Block 2e (future_work/plans/EXPERIMENT_PLAN.md, written before the run). Training Twall only; refuses 97 and 107. CPU.
#   python scripts/gate_dev_pick.py [folder] [seeds]     default results/gate_dev 0,1,2; reads raw_s<k>.pt, raw_tv_s<k>.pt, raw_gate<row>_s<k>.pt -> <folder>/summary.json, text table on stdout
# F(30) = rises / wall bubbles, pooled over snapshots, starts and seeds. Intervals (printed, not used by the rule): 95% bootstrap over starts within Twall and seeds, crossed, paired.
import json, os, sys
import numpy as np, torch
from scipy import ndimage
folder = sys.argv[1] if len(sys.argv) > 1 else "results/gate_dev"; SEEDS = [int(k) for k in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2").split(",")]
ROWS = (16, 24, 32, 48); ARMS = {"noise": "raw_s%d.pt", "tv": "raw_tv_s%d.pt", **{f"gate{g}": f"raw_gate{g}_s%d.pt" for g in ROWS}}
GROUPS = {"cool": (90, 94, 98), "hot": (102, 106, 110)}; GROUPS["all"] = GROUPS["cool"] + GROUPS["hot"]; rng, S = np.random.default_rng(0), {}; FIELDS = ("rise", "n", "vapor", "flux", "one")


def describe(r):
    v = np.unpackbits(r["vapor"])[:36 * 128 * 128].reshape(36, 128, 128); sizes = np.concatenate([(lambda s: s[s >= 13])(np.bincount(ndimage.label(v[f])[0].ravel())[1:]) for f in range(5, 36, 5)])
    return np.array([sum(b["strict"][0] == "rise" for b in r["bubbles"]), len(r["bubbles"]), v[5:].mean(), float(np.mean(r["flux"][1:])), 1.0]), sizes


X, wall = {}, {}                                         # X[arm, source, seed][(start, snapshot)] = (counts, sizes)
for k in SEEDS:
    for arm, f in ARMS.items():
        run = torch.load(f"{folder}/{f % k}", weights_only=False); assert run["seed"] == k and not run["failed"] and len(run["done"]) == 48, (arm, k, run["failed"], len(run["done"]))
        for r in run["rows"]:
            wall[r["start"]] = r["twall"]
            if r["source"] != "sim": X.setdefault((arm, r["source"], k), {})[r["start"], r["snapshot"]] = describe(r)
            elif arm == "noise" and k == SEEDS[0]: X.setdefault(("sim", "sim", 0), {})[r["start"], r["snapshot"]] = describe(r)
assert set(wall.values()) == set(GROUPS["all"]), f"training Twall only, got {sorted(set(wall.values()))}"
pairs = sorted(X["sim", "sim", 0]); assert all(sorted(d) == pairs for d in X.values()); print("seeds", SEEDS, "pairs", len(pairs), {t: sum(wall[q[0]] == t for q in pairs) for t in GROUPS["all"]})


def get(arm, source): return [X[("sim", "sim", 0) if arm == "sim" else (arm, source, k)] for k in SEEDS]


for group, walls in GROUPS.items():
    by_wall = [sorted({q[0] for q in pairs if wall[q[0]] == t}) for t in walls]; starts = sum(by_wall, []); at = {s: i for i, s in enumerate(starts)}
    offsets = np.cumsum([0] + [len(b) for b in by_wall[:-1]]); ix = np.concatenate([o + rng.integers(len(b), size=(4000, len(b))) for o, b in zip(offsets, by_wall)], 1); ik = rng.integers(len(SEEDS), size=(4000, len(SEEDS)))
    for source in ("true", "model"):
        value, boot = {}, {}
        for arm in ("sim", *ARMS):
            m = np.zeros((len(SEEDS), len(starts), 5)); sizes = []
            for i, d in enumerate(get(arm, source)):
                for q in pairs:
                    if q[0] in at: m[i, at[q[0]]] += d[q][0]; sizes.append(d[q][1])
            tot = dict(zip(FIELDS, m.sum((0, 1)))); value[arm] = {"F30": tot["rise"] / tot["n"], "vapor": tot["vapor"] / tot["one"], "flux": tot["flux"] / tot["one"], "size": float(np.median(np.concatenate(sizes))), "bubbles": tot["n"] / len(SEEDS)}
            b = np.take_along_axis(np.array([m[j].sum(0) for j in ik]), ix[..., None], 1).sum(1); boot[arm] = b[:, 0] / b[:, 1]
        S[f"{source}/{group}"] = value; print(f"\n{source} states, {group} {walls}")
        for arm, v in value.items():
            ci = lambda a: "[%+.3f, %+.3f]" % tuple(np.percentile(boot[arm] - boot[a], [2.5, 97.5])); v["F30-noise_ci"] = np.percentile(boot[arm] - boot["noise"], [2.5, 97.5]).tolist()
            print(f"  {arm:7s} F30 {v['F30']:.3f}" + (" " * 46 if arm == "sim" else f"  minus sim {v['F30'] - value['sim']['F30']:+.3f} {ci('sim')}  minus noise {v['F30'] - value['noise']['F30']:+.3f} {ci('noise')}") + f"  median blob {v['size']:.0f}  vapor {v['vapor']:.4f}  flux {v['flux']:.0f}  bubbles {v['bubbles']:.0f}")


def close(arm, group, key): v = S[f"model/{group}"]; a, s, n = v[arm][key], v["sim"][key], v["noise"][key]; return bool(abs(a / s - 1) <= .1 or abs(a - s) <= abs(n - s))


T, M = S["true/all"], S["model/all"]; gain = T["tv"]["F30"] - T["noise"]["F30"]; print(f"\nRule of Block 2e: noise-to-tv gain from true states {gain:+.3f}"); ok = []
for g in ROWS if gain > 0 else ():
    a = f"gate{g}"; state = {f"{group} {key}": close(a, group, key) for group in ("cool", "hot") for key in ("size", "vapor", "flux")}; two = M[a]["F30"] >= M["noise"]["F30"] - .02; share = (T[a]["F30"] - T["noise"]["F30"]) / gain
    print(f"  {a}: (i) state {all(state.values())} {[k for k, v in state.items() if not v]}  (ii) rollout F30 {two}  (iii) share of the gain {share:.2f} {share >= .5}")
    if all(state.values()) and two and share >= .5: ok.append(g)
best = max((T[f"gate{g}"]["F30"] for g in ok), default=None); pick = min((g for g in ok if T[f"gate{g}"]["F30"] >= best - .01), default=None)
print("eligible:", ok, " PICK:", pick if pick else "none, stop"); S["rule"] = {"gain": gain, "eligible": ok, "pick": pick}; json.dump(S, open(f"{folder}/summary.json", "w"), indent=1, default=float)
