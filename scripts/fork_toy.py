# Fork RL: how many paired forks does the learning need? (CPU, minutes; no simulation data except the frozen development curves)
# Usage (from the repo root): PYTHONPATH=scripts python scripts/fork_toy.py
# Toy: a wall bubble of one of the 9 development strata rises within each 5-frame decision with a hazard. With gain 1 the hazards reproduce the tuned curves of frozen.json. Each gain shifts the
# log-odds by beta * (-1, -0.5, 0, 0.5, 1). beta is set so that the highest gain at every decision gives the simulation's F(30) on average. This is OPTIMISTIC: one action is always best, and it can
# close the whole gap. The real policy class, credit, paired update, sham and contextual arm are used. If an arm cannot learn here, it will not learn on the real problem with this many forks.
# Pass = the plan's primary rule: mean paired improvement over the contextual arm >= delta and its 95% t interval above 0, over 6 seeds. Output: results/fork_rl/toy.md
import json
import numpy as np, torch
from scipy.optimize import brentq
from scipy.stats import ttest_1samp
from gain_policy import GAINS, ANCHOR, DECISIONS, Learner
Z = json.load(open("results/fork_rl/frozen.json")); F_SIM, F_TUNED, W = map(np.array, (Z["F_sim"], Z["F_tuned"], Z["weight"])); S = len(W)
EFFECT = np.array([-1, -0.5, 0, 0.5, 1.0]); torch.set_num_threads(1)
grid = np.concatenate([np.zeros((S, 1)), F_TUNED[:, 4::5]], axis=1); base = np.clip(np.diff(grid, axis=1) / (1 - grid[:, :-1]), 1e-3, 0.99); logit = np.log(base / (1 - base))
hazard = lambda s, k, shift: 1 / (1 + np.exp(-(logit[s, k] + shift)))
f30 = lambda beta: float((W * (1 - np.prod([1 - hazard(np.arange(S), k, beta) for k in range(DECISIONS)], axis=0))).sum())
beta = brentq(lambda b: f30(b) - float((W * F_SIM[:, -1]).sum()), 0, 10)
CODE = torch.tensor(np.random.default_rng(1).normal(size=(S, 131)), dtype=torch.float32)          # what the policy sees of the stratum


def feats(s, rng, k):
    x = CODE[s] + 0.5 * torch.tensor(rng.normal(size=(len(s), 131)), dtype=torch.float32); x[:, -1] = k / 5; return x


def paths(policy, arm, s, rng, uniforms):
    """One path per bubble. uniforms (n, 12): the common noise of a pair (does it rise in this decision, and in which of its 5 frames)."""
    uniforms, when = uniforms[:, :6], uniforms[:, 6:]
    n = len(s); X, A, live, rise = [], [], [], np.zeros(n, int)
    for k in range(DECISIONS):
        x = feats(s, rng, k); a = np.full(n, ANCHOR)
        if policy is not None and (arm != "contextual" or k == 0):
            with torch.no_grad(): a = torch.multinomial(policy(x).exp(), 1, generator=GEN)[:, 0].numpy()
        X.append(x); A.append(a); live.append((rise == 0) & (arm != "contextual" or k == 0))
        now = (rise == 0) & (uniforms[:, k] < hazard(s, k, beta * EFFECT[a])); rise[now] = 5 * k + 1 + (5 * when[now, k]).astype(int)
    return torch.stack(X, 1), torch.tensor(np.stack(A, 1)), torch.tensor(np.stack(live, 1), dtype=torch.float32), rise


def error(policy, arm, n, rng):
    s = rng.choice(S, n, p=W); rise = paths(policy, arm, s, rng, rng.random((n, 12)))[3]; e = 0
    for j in range(S):
        r = rise[s == j]; e += W[j] * np.abs(np.array([((r > 0) & (r <= t)).mean() if len(r) else 0 for t in range(1, 31)]) - F_SIM[j]).mean()
    return e, (rise > 0).mean()


def train(arm, forks, seed, batch=16):
    global GEN
    GEN = torch.Generator().manual_seed(seed); torch.manual_seed(seed); rng = np.random.default_rng(seed); learner = Learner(arm, dict(enumerate(F_SIM)), dict(enumerate(F_TUNED)))
    for _ in range(forks // batch):
        s = rng.choice(S, batch, p=W); u = rng.random((batch, 12)); pair = [paths(learner.policy, arm, s, rng, u) for _ in range(2)]
        learner.update(list(s), [[int(q[3][i]) or None for q in pair] for i in range(batch)], *(torch.stack([q[k] for q in pair], 1) for k in range(3)), rng)
    return learner.average


class Fixed:
    """Always the same gain: the best that an arm can reach in the toy."""
    def __init__(self, a): self.a = a
    def __call__(self, x): l = torch.full((len(x), 5), -30.0); l[:, self.a] = 0; return torch.log_softmax(l, -1)


def experiment(job):
    """One whole 6-seed experiment: (6 seeds, 3 arms, (error, F30))."""
    forks, rep = job; out = np.zeros((6, 3, 2))
    for seed in range(6):
        for j, arm in enumerate(("rl", "sham", "contextual")):
            q = 1000 * rep + seed; out[seed, j] = error(train(arm, forks, q), arm, Z["eval_bubbles"], np.random.default_rng(10 ** 6 + q))
    return forks, out


if __name__ == "__main__":
    from multiprocessing import Pool
    GEN = torch.Generator().manual_seed(0); rng = np.random.default_rng(0); best = lambda policy, arm: [error(policy, arm, 200000, rng)[0]]
    ceiling = {"static": error(None, "rl", 200000, rng), **{f"gain {GAINS[a]} at every decision": error(Fixed(a), "rl", 200000, rng) for a in (3, 4)}, "gain 2.0 at the first decision only (best contextual)": error(Fixed(4), "contextual", 200000, rng)}
    lines = ["# Fork RL toy: forks needed per arm and seed", "", f"delta {Z['delta']:.4f}. Optimistic by design (see the script).", "", "| Known policy, no sampling noise | Primary error | F(30) |", "|---|---|---|"] + [f"| {k} | {e:.4f} | {f:.3f} |" for k, (e, f) in ceiling.items()]
    lines += ["", f"Trained arms: means over 6 seeds and 24 repeats, {Z['eval_bubbles']} test bubbles per arm and seed. Pass rate: share of the 24 repeats in which the plan's primary rule passes.", "",
              "| Forks | RL error | Sham error | Contextual error | RL F(30) | RL better than contextual by | Primary rule passes |", "|---|---|---|---|---|---|---|"]; print("\n".join(lines), flush=True)
    with Pool(8) as pool:
        for forks in (120, 200, 1600, 4800, 9600):
            res = np.stack([r for _, r in pool.imap_unordered(experiment, [(forks, rep) for rep in range(24)])]); d = res[:, :, 2, 0] - res[:, :, 0, 0]
            ok = [x.mean() >= Z["delta"] and ttest_1samp(x, 0).confidence_interval().low > 0 for x in d]; m = res.mean(axis=(0, 1))
            lines.append(f"| {forks} | {m[0, 0]:.4f} | {m[1, 0]:.4f} | {m[2, 0]:.4f} | {m[0, 1]:.3f} | {d.mean():+.4f} | {np.mean(ok):.0%} |"); print(lines[-1], flush=True)
    open("results/fork_rl/toy.md", "w").write("\n".join(lines) + "\n")
