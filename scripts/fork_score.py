# Fork RL: the locked score, written before any GPU run. Run once, after all 24 evaluation files exist (rl, sham, contextual, static x 6 seeds).
# Usage (from the repo root): PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/fork_score.py [--root /pub/ynagaraj/fork_rl]
# Primary error of one arm and seed: strata = Twall (97, 107) x size class; mean over t of |F(t) - F_simulation(t)|; weighted by the simulation's counts (lifecycle.py, fork_dev_gates.py).
# PASS needs all four rules of the plan:  1. mean of (contextual - RL) >= delta;  2. its paired 95% t interval over 6 seeds is above 0;  3. sham does not pass rules 1 and 2 against contextual;
#   4. guards: heat-flux W1, |vapor fraction - simulation| and |rising rate - simulation| of RL exceed the static tuned arm's by at most the frozen margin (mean over seeds).
# Also given, not part of the rule: RL against sham and static, the same without uncertain identities, and the share of uncertain identities.
import argparse, json, os
import numpy as np, torch
from scipy.stats import ttest_1samp
import lifecycle as lc
from posttrain_common import wasserstein_distance
p = argparse.ArgumentParser(); p.add_argument("--root", default="/pub/ynagaraj/fork_rl"); p.add_argument("--frozen", default="results/fork_rl/frozen.json"); p.add_argument("--out", default="results/fork_rl/score.md"); p.add_argument("--seeds", type=int, default=6); args = p.parse_args()
Z, ref, ARMS = json.load(open(args.frozen)), np.load(f"{args.root}/reference_eval.npz"), ("rl", "sham", "contextual", "static")
missing = [f"{a}_s{s}" for a in ARMS for s in range(args.seeds) if not os.path.exists(f"{args.root}/eval/{a}_s{s}.pt")]
if missing: raise SystemExit(f"not scored: {len(missing)} evaluations are missing ({', '.join(missing[:6])} ...)")
rows = {(a, s): torch.load(f"{args.root}/eval/{a}_s{s}.pt", weights_only=False)["rows"] for a in ARMS for s in range(args.seeds)}
for s in range(args.seeds): assert len({tuple((r["path"], r["column"]) for r in rows[a, s]) for a in ARMS}) == 1, "the arms of one seed did not see the same bubbles"
strata = [(t, k) for t in (97, 107) for k in range(3)]; W = np.array([float(ref[f"n_{t}_{k}"]) for t, k in strata]); W /= W.sum()


def error(rr):
    e = 0.0
    for (t, k), w in zip(strata, W):
        part = [(r["fate"], r["when"]) for r in rr if r["twall"] == t and int(np.searchsorted(Z["size_edges"], r["size"], side="right")) == k]
        assert part, f"no bubbles in stratum {t}, {k}"; e += w * np.abs(lc.incidence(part) - ref[f"F_{t}_{k}"]).mean()
    return e


def guards(rr):
    g = []
    for t in (97, 107):
        one = {r["path"]: r for r in rr if r["twall"] == t}.values()                 # whole-field signals: once per path
        g.append([wasserstein_distance(np.concatenate([r["flux"] for r in one]), ref[f"flux_{t}"]), abs(np.mean([r["vapor"].mean() for r in one]) - float(ref[f"vapor_{t}"])), abs(100 / lc.H * np.mean([r["rising"] for r in one]) - float(ref[f"rate_{t}"]))])
    return np.mean(g, axis=0)


E = {a: np.array([error(rows[a, s]) for s in range(args.seeds)]) for a in ARMS}; G = {a: np.mean([guards(rows[a, s]) for s in range(args.seeds)], axis=0) for a in ARMS}
C = {a: np.array([error([r for r in rows[a, s] if r["ambiguous"] < 2]) for s in range(args.seeds)]) for a in ARMS}


def contrast(x, y):
    t = ttest_1samp(x - y, 0); ci = t.confidence_interval(); return (x - y).mean(), ci.low, ci.high


beats = lambda c: c[0] >= Z["delta"] and c[1] > 0
main, sham = contrast(E["contextual"], E["rl"]), contrast(E["contextual"], E["sham"]); margin = np.array([Z["margins"][k] for k in ("heat_flux_w1", "vapor_fraction", "rising_rate")]); excess = G["rl"] - G["static"]
rules = {f"1. RL better than contextual by at least delta = {Z['delta']:.4f}": main[0] >= Z["delta"], "2. paired 95% interval above 0": main[1] > 0, "3. sham does not beat contextual by the same rule": not beats(sham), "4. guards within the margins": bool((excess <= margin).all())}
show = lambda c: f"{c[0]:+.4f} ({c[1]:+.4f} to {c[2]:+.4f})"
L = ["# Fork RL: locked score", "", f"**{'PASS' if all(rules.values()) else 'NO PASS'}**", ""] + [f"- {k}: {'yes' if v else 'NO'}" for k, v in rules.items()]
L += ["", "| Contrast (positive = the second arm is better) | Error difference, paired 95% interval |", "|---|---|", f"| contextual - RL (primary) | {show(main)} |", f"| contextual - sham | {show(sham)} |", f"| sham - RL | {show(contrast(E['sham'], E['rl']))} |", f"| static - RL | {show(contrast(E['static'], E['rl']))} |",
      f"| contextual - RL, without uncertain identities | {show(contrast(C['contextual'], C['rl']))} |", "", "| Arm | Primary error per seed | Rise within 30 frames | Uncertain identity | Heat-flux W1 | Vapor fraction error | Rising rate error |", "|---|---|---|---|---|---|---|"]
for a in ARMS:
    every = [r for s in range(args.seeds) for r in rows[a, s]]
    L.append(f"| {a} | {', '.join(f'{e:.4f}' for e in E[a])} | {np.mean([r['fate'] == 'rise' for r in every]):.3f} | {np.mean([r['ambiguous'] == 2 for r in every]):.2f} | {G[a][0]:.0f} | {G[a][1]:.5f} | {G[a][2]:.3f} |")
print("\n".join(L)); open(args.out, "w").write("\n".join(L) + "\n")
