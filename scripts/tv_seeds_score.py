# Scores Block 2d of future_work/plans/EXPERIMENT_PLAN.md (rules written before the run): temperature / velocity-only head (tv) vs the full head (noise) at fresh head seeds. CPU.
#   python scripts/tv_seeds_score.py [folder] [seeds] [arm] [output folder]   Block 2e uses arm gate with the same rules
#      default results/tv_seeds 1,2,3,4,5; reads raw_s<k>.pt and raw_tv_s<k>.pt -> <folder>/summary.json, text table on stdout
# F(30) = rises / wall bubbles, pooled over snapshots, starts and seeds. 95% bootstrap resamples starts and seeds (crossed); the same draw for every arm, so differences are paired.
import json, os, sys
import numpy as np, torch
from scipy import ndimage
folder = sys.argv[1] if len(sys.argv) > 1 else "results/tv_seeds"; OUT = sys.argv[4] if len(sys.argv) > 4 else folder; ARM = sys.argv[3] if len(sys.argv) > 3 else "tv"; SEEDS = [int(k) for k in (sys.argv[2] if len(sys.argv) > 2 else "1,2,3,4,5").split(",")]
EDGES = np.array(json.load(open("results/fork_rl/frozen.json"))["size_edges"]); CLASSES = ("small", "medium", "large", "all"); DRAWS = 4000
FILES = {"noise": "raw_s%d.pt", ARM: f"raw_{ARM}_s%d.pt"}; rng, S = np.random.default_rng(0), {}


def describe(r):
    v = np.unpackbits(r["vapor"])[:36 * 128 * 128].reshape(36, 128, 128); sizes = [np.bincount(ndimage.label(v[f])[0].ravel())[1:] for f in range(5, 36, 5)]
    out = {"one": 1.0, "vapor": v[5:].mean(), "flux": float(np.mean(r["flux"][1:])), "sizes": np.concatenate([s[s >= 13] for s in sizes])}
    for c in CLASSES:
        g = [b["strict"][0] == "rise" for b in r["bubbles"] if c == "all" or CLASSES[int(np.searchsorted(EDGES, b["size"], side="right"))] == c]; out["rise_" + c], out["n_" + c] = sum(g), len(g)
    return out


D, wall, keys = {}, {}, []                              # D[arm, source, seed][(start, snapshot)]
for k in SEEDS:
    for arm, f in FILES.items():
        run = torch.load(f"{folder}/{f % k}", weights_only=False); assert run["seed"] == k and not run["failed"] and len(run["done"]) == 80, (k, arm, run["seed"], run["failed"], len(run["done"]))
        for r in run["rows"]:
            wall[r["start"]] = r["twall"]; q = r["start"], r["snapshot"]
            if r["source"] != "sim": D.setdefault((arm, r["source"], k), {})[q] = describe(r)
            elif arm == "noise" and k == SEEDS[0]: D.setdefault(("sim", "sim", 0), {})[q] = describe(r)
        keys.append(set(D[arm, "true", k])); keys.append(set(D[arm, "model", k]))
pairs = sorted(D["sim", "sim", 0]); assert all(set(pairs) == k for k in keys); print("seeds", SEEDS, "start-state pairs", len(pairs))


def counts(arm, source, starts, num, den):
    """(seeds, starts, 2): numerator and denominator summed over snapshots. The simulation has no seed: repeated."""
    one = lambda k: [np.sum([[D[arm, source, k][q][num], D[arm, source, k][q][den]] for q in pairs if q[0] == s], 0) for s in starts]
    return np.array([one(k) for k in SEEDS], float) if arm != "sim" else np.array([one(0)] * len(SEEDS), float)


for t in (97, 107):
    starts = sorted({q[0] for q in pairs if wall[q[0]] == t}); ix = rng.integers(len(starts), size=(DRAWS, len(starts))); ik = rng.integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    for source in ("true", "model"):
        for name, num, den in [("F30_" + c, "rise_" + c, "n_" + c) for c in CLASSES] + [("rises_per_fork", "rise_all", "one"), ("vapor", "vapor", "one"), ("flux", "flux", "one")]:
            m = {"sim": counts("sim", "sim", starts, num, den), **{a: counts(a, source, starts, num, den) for a in FILES}}; q, boot = {}, {}
            for a, x in m.items():
                q[a] = x[..., 0].sum() / x[..., 1].sum(); per_start = np.array([x[i].sum(0) for i in ik]); b = np.take_along_axis(per_start, ix[..., None], 1).sum(1); boot[a] = b[:, 0] / np.where(b[:, 1] > 0, b[:, 1], np.nan)
            for a, b in (("noise", "sim"), (ARM, "sim"), (ARM, "noise")): q[f"{a}-{b}"] = [q[a] - q[b], *np.nanpercentile(boot[a] - boot[b], [2.5, 97.5]).tolist()]
            q[f"{ARM}-noise per seed"] = [float(m[ARM][i, :, 0].sum() / m[ARM][i, :, 1].sum() - m["noise"][i, :, 0].sum() / m["noise"][i, :, 1].sum()) for i in range(len(SEEDS))]
            S[f"{source}/{t}/{name}"] = q; text = "  ".join(f"{d} {q[d][0]:+.3f} [{q[d][1]:+.3f}, {q[d][2]:+.3f}]" for d in ("noise-sim", f"{ARM}-sim", f"{ARM}-noise"))
            print(f"{source}/{t}/{name:15s} sim {q['sim']:.3f} noise {q['noise']:.3f} {ARM} {q[ARM]:.3f}  {text}  per seed " + " ".join(f"{x:+.3f}" for x in q[f"{ARM}-noise per seed"]))
        size = lambda a, s, ks: float(np.median(np.concatenate([D[a, s, k][p]["sizes"] for k in ks for p in pairs if wall[p[0]] == t])))
        S[f"{source}/{t}/median_size"] = q = {"sim": size("sim", "sim", [0]), **{a: size(a, source, SEEDS) for a in FILES}}; print(f"{source}/{t}/median_size", q)

if len(SEEDS) == 5:                                      # sensitivity only, not part of the rules (Gemini review): a 5-seed bootstrap runs narrow, so also the t interval over the five per-seed differences (4 degrees of freedom)
    for source in ("true", "model"):
        for t in (97, 107):
            d = np.array(S[f"{source}/{t}/F30_all"][f"{ARM}-noise per seed"]); h = 2.776 * d.std(ddof=1) / 5 ** .5; S[f"{source}/{t}/F30_all"][f"{ARM}-noise seed t interval"] = [float(d.mean()), float(d.mean() - h), float(d.mean() + h)]
            print(f"sensitivity {source}/{t}/F30_all  mean of 5 seed differences {d.mean():+.3f}, t interval [{d.mean() - h:+.3f}, {d.mean() + h:+.3f}]")
    assert len(pairs) == 229, len(pairs)
safe, gain, helps = [], [], []
for t in (97, 107):
    q = S[f"model/{t}/F30_all"]; lo, hi = q[f"{ARM}-noise"][1:]; state = {m: bool(abs(v[ARM] / v["sim"] - 1) <= .1 or abs(v[ARM] - v["sim"]) <= abs(v["noise"] - v["sim"])) for m in ("median_size", "vapor", "flux") for v in [S[f"model/{t}/{m}"]]}
    other = q[ARM] - q["sim"] <= .05 and all(state.values()); safe.append("no" if not other or hi < -.05 else "yes" if lo > -.05 else "not shown"); gain.append(S[f"true/{t}/F30_all"][f"{ARM}-noise"][1] > 0); helps.append(lo > 0)
    print(f"{t}: own rollouts {ARM}-noise [{lo:+.3f}, {hi:+.3f}], overshoot {q[ARM] - q['sim'] > .05}, state checks {state}")
S["rules"] = {"S": "no" if "no" in safe else "not shown" if "not shown" in safe else "yes", "G": all(gain), "R": all(helps), "per_wall": {"S": safe, "G": gain, "R": helps}}; print("Rules:", S["rules"])
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
