# Scores the split-head test with the reading rules of future_work/plans/EXPERIMENT_PLAN.md, Block 2c (written before the run). CPU.
#   python scripts/split_head_score.py      reads results/oracle/noise_off/raw_*s0.pt and results/start_state/arms/raw_*s0.pt -> results/split_head/summary.json, text table on stdout
# All arms: head seed 0, HPC3. 95% bootstrap on paired differences: over events (oracle), over starts (start-state; the same resampled starts in both terms).
import json, os, sys
import numpy as np, torch
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oracle_recontact import recontact
ARMS = {"noise": "raw_s0.pt", "dfun": "raw_dfun_s0.pt", "tv": "raw_tv_s0.pt", "zero": "raw_zero_s0.pt", "backbone": "raw_backbone_s0.pt"}
DIFFS = [(a, "sim") for a in ("noise", "dfun", "tv", "backbone")] + [(a, "noise") for a in ("dfun", "tv", "backbone")] + [(a, "backbone") for a in ("dfun", "tv")]
EDGES = np.array(json.load(open("results/fork_rl/frozen.json"))["size_edges"]); CLASSES = ("small", "medium", "large", "all")
rng, S = np.random.default_rng(0), {}; mask = lambda bits: np.unpackbits(bits)[:36 * 128 * 128].reshape(36, 128, 128).astype(bool)


def line(name, value, boot):
    """value: arm -> number; boot: arm -> bootstrap draws (same resampling in every arm)."""
    q = {a: float(v) for a, v in value.items()}; text = ""
    for a, b in DIFFS:
        lo, hi = np.percentile(boot[a] - boot[b], [2.5, 97.5]); q[f"{a}-{b}"] = [q[a] - q[b], float(lo), float(hi)]
        if b != "backbone" : text += f"  {a}-{b} {q[a] - q[b]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    S[name] = q; print(f"{name:28s} " + " ".join(f"{a} {q[a]:.3f}" for a in value) + text)


# oracle events
z = np.load("results/oracle/recontact/sim_vapor128.npz"); sim = {t: np.unpackbits(z[f"v{t}"], axis=-1).astype(bool) for t in (97, 107)}; O = {}; bits = {}
for arm, f in ARMS.items():
    run = torch.load(f"results/oracle/noise_off/{f}", weights_only=False)
    for r in run["rows"]:
        if r["sim"] is None or r["model"] is None: continue
        key = r["twall"], r["test"], r["event"]; row = {"sim": dict(r["sim"]), arm: dict(r["model"])}; bits.setdefault(key, {})[arm] = r["vapor"]
        if r["test"] == "B":
            end = run["events"][r["event"]]["detach"] - 1 + r["j"]
            for k, v in (("sim", sim[r["twall"]][end:end + 36]), (arm, mask(r["vapor"]))):
                q = recontact(v, r["column"]); assert (q["kind"] is not None) == row[k]["fallback10"]
                row[k].update(contact=q["kind"] is not None, merge=q["kind"] == "merge", merge_first_frame=q["kind"] == "merge" and q["k"] == 1, merge_6_to_10=q["kind"] == "merge" and q["k"] > 5, fall_back=q["kind"] == "fall_back")
        O.setdefault(key, {}).update(row)
O = {k: v for k, v in O.items() if len(v) == len(ARMS) + 1}
for a, b in (("dfun", "noise"), ("tv", "backbone"), ("dfun", "backbone")):
    d = [(mask(bits[k][a])[1:6] != mask(bits[k][b])[1:6]).mean() for k in O]; print(f"code check, forecast frames 1-5, cells that differ {a} vs {b}: mean {np.mean(d):.6f}, worst fork {np.max(d):.6f}")
for t in (97, 107):
    for test, keys in (("A", ("pinch10", "rise30")), ("B", ("contact", "merge", "merge_first_frame", "merge_6_to_10", "fall_back", "climb30", "rise30", "speed"))):
        ev = sorted(k for k in O if k[:2] == (t, test)); ix = rng.integers(len(ev), size=(4000, len(ev)))
        for key in keys:
            col = {a: np.array([float(O[k][a][key]) for k in ev]) for a in ("sim", *ARMS)}; line(f"T-{test}/{t}/{key}", {a: v.mean() for a, v in col.items()}, {a: v[ix].mean(1) for a, v in col.items()})
    print("events:", {test: sum(k[:2] == (t, test) for k in O) for test in "AB"})


# start-state forks
def describe(r):
    v = mask(r["vapor"]); sizes = np.concatenate([(lambda s: s[s >= 13])(np.bincount(ndimage.label(v[f])[0].ravel())[1:]) for f in range(5, 36, 5)]); out = {"one": 1.0, "vapor": v[5:].mean(), "flux": float(np.mean(r["flux"][1:])), "sizes": sizes}
    for c in CLASSES:
        g = [b["strict"][0] == "rise" for b in r["bubbles"] if c == "all" or CLASSES[int(np.searchsorted(EDGES, b["size"], side="right"))] == c]; out["rise_" + c], out["n_" + c] = sum(g), len(g)
    return out


F, wall, early = {}, {}, {}
for arm, f in ARMS.items():
    for r in torch.load(f"results/start_state/arms/{f}", weights_only=False)["rows"]:
        wall[r["start"]] = r["twall"]
        if r["source"] == "true" and arm in ("noise", "dfun", "tv", "backbone"): early.setdefault((r["start"], r["snapshot"]), {})[arm] = mask(r["vapor"])[1:6]
        if r["source"] != "sim": F.setdefault((arm, r["source"]), {})[r["start"], r["snapshot"]] = describe(r)
        elif arm == "noise":
            for source in ("true", "model"): F.setdefault(("sim", source), {})[r["start"], r["snapshot"]] = describe(r)
pairs = set.intersection(*[set(d) for d in F.values()]); print("start-state pairs:", len(pairs), " code check, true-state forks, frames 1-5, worst share of cells that differ:", {f"{a} vs {b}": float(max((v[a] != v[b]).mean() for v in early.values())) for a, b in (("dfun", "noise"), ("tv", "backbone"))})
for t in (97, 107):
    starts = sorted(s for s in wall if wall[s] == t and any(q[0] == s for q in pairs)); ix = rng.integers(len(starts), size=(4000, len(starts)))
    for source in ("true", "model"):
        for name, num, den in [("F30_" + c, "rise_" + c, "n_" + c) for c in CLASSES] + [("rises_per_fork", "rise_all", "one"), ("wall_bubbles", "n_all", "one"), ("vapor", "vapor", "one"), ("flux", "flux", "one")]:
            value, boot = {}, {}
            for a in ("sim", *ARMS):
                m = np.array([np.sum([[F[a, source][q][num], F[a, source][q][den]] for q in pairs if q[0] == s], 0) for s in starts], float); value[a] = m[:, 0].sum() / m[:, 1].sum(); b = m[ix].sum(1); boot[a] = b[:, 0] / np.maximum(b[:, 1], 1e-9)
            line(f"{source}/{t}/{name}", value, boot)
        S[f"{source}/{t}/median_size"] = q = {a: float(np.median(np.concatenate([F[a, source][p]["sizes"] for p in pairs if wall[p[0]] == t]))) for a in ("sim", *ARMS)}; print(f"{source}/{t}/median_size", q)

# the rules of Block 2c
print("\nRule 1"); one = {"tv": [], "dfun": []}
for t in (97, 107):
    for m in (f"T-B/{t}/merge", f"true/{t}/F30_all"):
        q = S[m]; gap = q["backbone"] - q["noise"]; share = {a: (q[a] - q["noise"]) / gap for a in ("tv", "dfun")}; clear = {a: q[f"{a}-noise"][1] > 0 or q[f"{a}-noise"][2] < 0 for a in share}
        print(f"  {m:20s} share of the noise-to-backbone gap closed: tv {share['tv']:.2f} (differs from noise: {clear['tv']}), dfun {share['dfun']:.2f} (differs from noise: {clear['dfun']})")
        one["tv"].append(share["tv"] >= .5 and clear["tv"] and share["dfun"] < .5); one["dfun"].append(share["dfun"] >= .5 and clear["dfun"] and share["tv"] < .5)
rule1 = "dfun residual causes the damage" if all(one["tv"]) else "temperature / velocity residual causes it" if all(one["dfun"]) else "mixed"; print("  ->", rule1)
print("Rule 2"); two = []
for t in (97, 107):
    q = S[f"model/{t}/F30_all"]; a, b = q["tv-noise"][1] > -.05, q["tv"] - q["sim"] <= .05; c = {}
    for m in ("median_size", "vapor", "flux"): v = S[f"model/{t}/{m}"]; c[m] = abs(v["tv"] / v["sim"] - 1) <= .1 or abs(v["tv"] - v["sim"]) <= abs(v["noise"] - v["sim"])
    print(f"  {t}: (a) F30 not clearly worse than noise {a} {q['tv-noise']}, (b) no overshoot {b}, (c) {c}"); two.append("yes" if a and b and all(c.values()) else "not shown" if b and all(c.values()) and q["tv-noise"][2] > -.05 else "no")       # only (a) fails, and the interval still reaches above -0.05: too wide to tell
rule2 = "no" if not rule1.startswith("dfun") or "no" in two else "not shown" if "not shown" in two else "yes"; print("  -> tv is a candidate fix:", rule2); S["rules"] = {"rule1": rule1, "rule2": rule2, "rule2_per_wall": two}
os.makedirs("results/split_head", exist_ok=True); json.dump(S, open("results/split_head/summary.json", "w"), indent=1, default=float)
