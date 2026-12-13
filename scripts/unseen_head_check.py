# Exploratory, after the final test: does the head's one-step damage (found at Twall 97 and 107) also show at the unseen 85 and 117? CPU.
#   python scripts/unseen_head_check.py      full head (static arm, head seeds 1-3) and backbone alone (S) against the simulation, 40 new starts per Twall -> results/pushforward/full/unseen_head.md
# F(30), strict rule, all wall bubbles. 95% bootstrap over starts, seeds fixed.
import numpy as np, torch
F = "results/pushforward/full"; rows = lambda p: torch.load(p, weights_only=False)["rows"]; R = {"S": [rows(f"{F}/S/unseen.pt")], "head": [rows(f"{F}/static/unseen_s{k}.pt") for k in (1, 2, 3)]}; rng = np.random.default_rng(0); L = ["| Twall | Start | Simulation | Backbone alone | Full head (per seed) | Head minus simulation | Head minus backbone |", "|---|---|---|---|---|---|---|"]
for t in (85, 117):
    starts = sorted({r["start"] for r in R["S"][0] if r["twall"] == t}); at = {s: i for i, s in enumerate(starts)}; ix = rng.integers(len(starts), size=(4000, len(starts)))
    def count(rs, source):
        m = np.zeros((len(starts), 2))
        for r in rs:
            if r["twall"] == t and r["source"] == source: m[at[r["start"]]] += [sum(b["strict"][0] == "rise" for b in r["bubbles"]), len(r["bubbles"])]
        return m
    f = lambda m: m[..., 0].sum(-1) / m[..., 1].sum(-1); sim = count(R["S"][0], "sim")
    for source, name in (("true", "true states"), ("model", "own rollouts")):
        s, h = count(R["S"][0], source), [count(x, source) for x in R["head"]]; H = np.sum(h, 0); d = lambda a, b: f"{f(a) - f(b):+.3f} [%+.3f, %+.3f]" % tuple(np.percentile(f(a[ix]) - f(b[ix]), [2.5, 97.5]))
        L.append(f"| {t} | {name} | {f(sim):.3f} | {f(s):.3f} | {f(H):.3f} ({', '.join(f'{f(x):.3f}' for x in h)}) | {d(H, sim)} | {d(H, s)} |")
open(f"{F}/unseen_head.md", "w").write("# Head damage at unseen Twall (exploratory)\n\n" + "\n".join(L) + "\n"); print("\n".join(L))
