# Noise-off comparison: the same T-A / T-B starts with the head's noise on, with the head integrated from zero noise, and with the backbone alone. CPU.
#   python scripts/oracle_arms.py results/oracle/noise_off        reads raw_s0.pt, raw_zero_s0.pt, raw_backbone_s0.pt there, the Lambda seed 0 file in results/oracle/oracle (hardware check)
#                                                                  and results/oracle/recontact/sim_vapor128.npz -> <folder>/summary.json, text table on stdout
# Intervals: 95% bootstrap over events, on paired differences. One head seed.
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oracle_recontact import recontact
ARMS = {"noise": "raw_s0.pt", "zero": "raw_zero_s0.pt", "backbone": "raw_backbone_s0.pt"}
folder = sys.argv[1]; z = np.load("results/oracle/recontact/sim_vapor128.npz"); sim = {t: np.unpackbits(z[f"v{t}"], axis=-1).astype(bool) for t in (97, 107)}


def load(path):
    run, out = torch.load(path, weights_only=False), {}
    for r in run["rows"]:
        if r["sim"] is None or r["model"] is None: continue
        out[r["twall"], r["test"], r["event"]] = row = {"sim": dict(r["sim"]), "model": dict(r["model"]), "vapor": r["vapor"]}
        if r["test"] == "B":
            end = run["events"][r["event"]]["detach"] - 1 + r["j"]; masks = {"sim": sim[r["twall"]][end:end + 36], "model": np.unpackbits(r["vapor"])[:36 * 128 * 128].reshape(36, 128, 128).astype(bool)}
            for k, v in masks.items():
                q = recontact(v, r["column"]); assert (q["kind"] is not None) == row[k]["fallback10"]
                row[k].update(merge=q["kind"] == "merge", merge_at_1=q["kind"] == "merge" and q["k"] == 1, fall_back=q["kind"] == "fall_back", contact=q["kind"] is not None)
    return out


data = {a: load(f"{folder}/{f}") for a, f in ARMS.items() if os.path.exists(f"{folder}/{f}")}; lam = load("results/oracle/oracle/raw_s0.pt")
same = [np.mean(np.unpackbits(lam[k]["vapor"]) != np.unpackbits(v["vapor"])) for k, v in data["noise"].items() if k in lam]
print(f"control vs Lambda seed 0: {len(same)} shared forks, vapor cells that differ: mean {np.mean(same):.5f}, worst fork {np.max(same):.5f}")
rng, summary = np.random.default_rng(0), {}
for t in (97, 107):
    for test, keys in (("A", ("pinch10", "rise30")), ("B", ("contact", "merge_at_1", "merge", "fall_back", "climb30", "rise30", "speed"))):
        ev = sorted(set.intersection(*[{k for k in d if k[:2] == (t, test)} for d in data.values()])); ix = rng.integers(len(ev), size=(4000, len(ev)))
        for key in keys:
            col = {"sim": np.array([float(data["noise"][k]["sim"][key]) for k in ev])}; col.update({a: np.array([float(d[k]["model"][key]) for k in ev]) for a, d in data.items()})
            q = {"events": len(ev), **{a: v.mean() for a, v in col.items()}}; text = ""
            for a, b in [(a, "sim") for a in data] + [(a, "noise") for a in data if a != "noise"]:
                d = col[a] - col[b]; lo, hi = np.percentile(d[ix].mean(1), [2.5, 97.5]); q[f"{a}-{b}"] = [d.mean(), lo, hi]; text += f"  {a}-{b} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
            summary[f"T-{test}/{t}/{key}"] = q; print(f"T-{test} {t} {key:10s} n {len(ev)}  " + "  ".join(f"{a} {v.mean():.3f}" for a, v in col.items()) + text)
json.dump(summary, open(f"{folder}/summary.json", "w"), indent=1, default=float)
