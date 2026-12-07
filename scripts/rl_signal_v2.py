# X10 and X11 (CPU only, saved rollouts): is there a signal for the reward, and how long must a rollout be to see the deficit?
# Usage (from the repo root): PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/rl_signal_v2.py --workers 8
#
# X10, reliability. Post-training gives each rollout one weight, from its reward relative to the group. This only teaches the head
#   something if a rollout with a high reward is better, not lucky. Rollouts of one head at one Twall are split into two halves.
#   If some rollouts are lastingly better, their two halves agree (correlation above 0). If the differences are luck, it is 0.
#   Deviations from the group mean are pooled over all groups. With groups of 4, luck gives 0 (each half is centered separately).
#   95% interval: bootstrap over groups. A correlation above 0 shows that differences last; it does not show that the head's
#   noise caused them. They can also come from a slow state that the rollout drifted into.
# X11, power. Random stretches of the simulations: how often does a stretch of N frames with a true deficit (departures removed
#   at random) fall below the 5% quantile of unchanged stretches? Stretches overlap, so this is optimistic for long N.
# Output: results/diagnostics/rl_signal.md and .json
import argparse, glob, json, os, re, sys
from multiprocessing import Pool
import numpy as np
p = argparse.ArgumentParser()
p.add_argument("--rollouts", default="/pub/ynagaraj/bubble_posttrain/eval_rollouts")
p.add_argument("--workers", type=int, default=8)
args = p.parse_args()
import detect_departures as dd
from rising_bubbles import crossing_frames
DATA = "/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D"
rng = np.random.default_rng(0)


def run(path):
    if path.startswith("sim"):
        v = np.load(f"{DATA}/Twall_{path[3:]}_vapor.npy", mmap_mode="r")[105:]
        vapor = np.stack([f.reshape(128, 4, 128, 4).mean(axis=(1, 3)) > 0.5 for f in v])
    else:
        z = np.load(path); vapor = np.unpackbits(z["vapor_bits"])[:np.prod(z["shape"])].reshape(z["shape"]).astype(bool)
    return path, {"frozen": sorted(t for t, _ in dd.find_departures(vapor, 0.1, cell=4)[0]), "rising": crossing_frames(vapor)[8], "n": len(vapor)}


if __name__ == "__main__":
    paths = [f for f in glob.glob(f"{args.rollouts}/*/Twall_*.npz") if "/alpha_" not in f and "/unseen" not in f]
    sims = [f"sim{t}" for t in (90, 94, 97, 98, 102, 106, 107, 110)]
    with Pool(args.workers) as pool:
        found = dict(pool.imap_unordered(run, sims + paths))
    groups = {}
    for f in paths:
        groups.setdefault(re.sub(r"_eval\d+\.npz$", "", f), []).append(found[f])
    groups = [g for g in groups.values() if len(g) >= 4]
    lines = ["# Is there a signal for the reward?", "", f"## X10. Do good rollouts stay good? ({len(groups)} groups of 4 or 8 rollouts, 1,895 frames)", "",
             "| Count | Correlation of the two halves, within groups | 95% interval | Between-rollout std / mean, whole rollout |", "|---|---|---|---|"]
    out = {}
    for kind in ("frozen", "rising"):
        halves = [np.array([[sum(t < r["n"] / 2 for t in r[kind]), sum(t >= r["n"] / 2 for t in r[kind])] for r in g], float) for g in groups]
        dev = [h - h.mean(axis=0) for h in halves]
        corr = lambda D: (D[:, 0] * D[:, 1]).sum() / np.sqrt((D[:, 0] ** 2).sum() * (D[:, 1] ** 2).sum())
        scaled = [d / np.sqrt(np.maximum(h.mean(), 1)) for d, h in zip(dev, halves)]        # so that busy groups do not dominate
        boot = [corr(np.concatenate([scaled[i] for i in rng.integers(0, len(scaled), len(scaled))])) for _ in range(2000)]
        cv = np.mean([h.sum(axis=1).std(ddof=1) / h.sum(axis=1).mean() for h in halves])
        out[kind] = {"corr": corr(np.concatenate(scaled)), "ci": np.quantile(boot, [.025, .975]).tolist(), "cv": cv}
        lines.append(f"| {kind} | {out[kind]['corr']:.2f} | {out[kind]['ci'][0]:.2f} to {out[kind]['ci'][1]:.2f} | {cv:.2f} |")
    lines += ["", "## X11. Chance of detecting a deficit in one rollout (5% false alarms)", "",
              "| Twall | Count | Frames | 10% deficit | 20% | 40% |", "|---|---|---|---|---|---|"]
    for twall in (97, 107):
        sim = found[f"sim{twall}"]
        for kind in ("frozen", "rising"):
            ev = np.array(sim[kind])
            for n in (100, 200, 500, 1000):
                starts = rng.integers(0, sim["n"] - n, 4000)
                counts = np.array([((ev >= s) & (ev < s + n)).sum() for s in starts])
                limit = np.quantile(counts, 0.05)
                power = [np.mean(rng.binomial(counts, 1 - d) < limit) for d in (0.1, 0.2, 0.4)]
                out[f"power/{twall}/{kind}/{n}"] = power
                lines.append(f"| {twall} | {kind} | {n} | " + " | ".join(f"{x:.2f}" for x in power) + " |")
    print("\n".join(lines)); open("results/diagnostics/rl_signal.md", "w").write("\n".join(lines) + "\n")
    json.dump(out, open("results/diagnostics/rl_signal.json", "w"), indent=1, default=float)
