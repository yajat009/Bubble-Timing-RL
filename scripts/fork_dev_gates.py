# Fork RL, unpaid steps 2 and 3: CPU gates on development data, then freeze the success threshold (delta) and the guard margins.
# Usage (from the repo root): PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/fork_dev_gates.py --workers 8
# Development data only: Twall 94, 102, 110 (simulations, and the saved rollouts of the 3 pretrained heads with noise factors f^alpha, 1,895 frames each).
# Twall 97 and 107 are the locked evaluation. This script refuses to open them.
#
# Primary error of a set of rollouts: for each stratum (Twall x size tercile of the wall bubble), the mean over t = 1 ... 30 of |F(t) - F_simulation(t)|, where F is the cumulative
# incidence of wall-to-rise (lifecycle.py); then the mean over strata, weighted by the simulation's counts.
# Gates:  1. the tracker can decide: really uncertain identities (lifecycle.py, level 2) at most 20% in the simulation and in the tuned rollouts; the error without them is also given;
#         2. the event happens inside the horizon: F_simulation(30) at least 0.10 in most strata;
#         3. there is an error to fix: the tuned noise size's error is larger than the simulation's own split-half error (95% quantile of random block splits);
#         4. the gain matters: the error or F(30) changes with the noise factor by more than the block-bootstrap noise (this is global gain; the local gain needs a GPU).
# delta = max(0.20 * error of the static tuned arm, MDE). MDE: 6 paired seeds, 80% power, 5% two-sided; spread of a paired difference between two arms with the SAME policy, from
# block resamples of the development rollouts at the size of the evaluation. Margins: 90% quantile of |arm A - arm B| over the same kind of resamples.
# Output: results/fork_rl/dev_gates.md and frozen.json
import argparse, json, os, re
from multiprocessing import Pool
import numpy as np
import lifecycle as lc
from posttrain_common import DATA, reference_statistics, wasserstein_distance
from rising_bubbles import crossing_frames

p = argparse.ArgumentParser()
p.add_argument("--workers", type=int, default=8); p.add_argument("--rollouts", default="/pub/ynagaraj/bubble_posttrain/eval_rollouts")
p.add_argument("--eval-bubbles", type=int, default=1200, help="wall bubbles per seed and arm in the locked evaluation")
args = p.parse_args()
DEV, ALPHAS, BLOCK = (94, 102, 110), ("0", "0.25", "0.5", "0.75", "1"), 100
rng = np.random.default_rng(0)


def load(key):
    """(fate table, heat flux, vapor fraction per frame, rising frames) of one simulation or rollout."""
    if isinstance(key, int):
        assert key not in (97, 107), "locked evaluation data"
        ref = reference_statistics(key, 1000); vapor, flux = ref["vapor_128"], ref["heat_flux"]
    else:
        assert not re.search(r"Twall_(97|107)_", key), "locked evaluation data"
        z = np.load(key); vapor, flux = np.unpackbits(z["vapor_bits"])[:np.prod(z["shape"])].reshape(z["shape"]).astype(bool), z["heat_flux"]
    return key, (lc.table(vapor), flux, vapor.mean(axis=(1, 2)), np.array(crossing_frames(vapor)[8]))


def curves(rows, strata):
    """Cumulative incidence per stratum, (strata, 30). rows: list of (stratum, fate, when)."""
    return np.array([lc.incidence([r[1:] for r in rows if r[0] == s]) for s in strata])


if __name__ == "__main__":
    paths = {(a, t, s): f"{args.rollouts}/alpha_{a}/Twall_{t}_h_s{s}_eval0.npz" for a in ALPHAS for t in DEV for s in range(3)}
    with Pool(args.workers) as pool:
        data = dict(pool.imap_unordered(load, list(DEV) + list(paths.values())))
    edges = np.quantile([r[2] for t in DEV for r in data[t][0]], [1 / 3, 2 / 3])
    strata = [(t, k) for t in DEV for k in range(3)]
    rows = lambda key, t: [((t, int(np.searchsorted(edges, r[2], side="right"))), r[3], r[4], r[0] // BLOCK, r[5]) for r in data[key][0]]
    sim = [r for t in DEV for r in rows(t, t)]
    weight = np.array([sum(r[0] == s for r in sim) for s in strata], float); weight /= weight.sum()
    F_sim = curves(sim, strata)
    error = lambda F, ref=F_sim: float(np.nansum(weight * np.abs(F - ref).mean(axis=1)))
    arm = {a: [(s, r) for t in DEV for s in range(3) for r in rows(paths[a, t, s], t)] for a in ALPHAS}
    only = lambda a: [r for _, r in arm[a]]

    def resample(a, n=None):
        """Block resample: blocks of 100 frames within each Twall, drawn over heads and time; cut to about n bubbles."""
        out = []
        for t in DEV:
            blocks = {}
            for s, r in arm[a]:
                if r[0][0] == t: blocks.setdefault((s, r[3]), []).append(r)
            keys, want, got = list(blocks), (n or sum(map(len, blocks.values())) * 3) / 3, 0
            while got < want:
                b = blocks[keys[rng.integers(len(keys))]]; out += b; got += len(b)
        return out

    L = ["# Fork RL: CPU gates and frozen thresholds (development data only)", "", f"Development: Twall {', '.join(map(str, DEV))}. Wall bubbles every 10 frames, horizon {lc.H} frames, confirmation {lc.CONFIRM} frames. "
         f"Size terciles at {edges[0]:.0f} and {edges[1]:.0f} cells.", "", "| Source | Wall bubbles | Rise | Absorbed | Collapsed | Still on the wall | Takes in or loses a smaller piece | Identity uncertain | F(30) | Primary error |", "|---" * 10 + "|"]

    def line(name, rr, err):
        n = len(rr); share = lambda k: sum(r[1] == k for r in rr) / n
        L.append(f"| {name} | {n} | " + " | ".join(f"{share(k):.2f}" for k in ("rise", "absorbed", "collapsed", "wall")) + f" | {sum(r[4] == 1 for r in rr) / n:.2f} | {sum(r[4] == 2 for r in rr) / n:.2f} | {float(np.nansum(weight * curves(rr, strata)[:, -1])):.3f} | {err} |")
    line("simulation", sim, "-")
    errors, spread, f30 = {}, {}, {}
    for a in ALPHAS:
        errors[a] = error(curves(only(a), strata)); boot = [curves(resample(a), strata) for _ in range(200)]
        spread[a] = np.quantile([error(F) for F in boot], [.025, .975]); f30[a] = np.quantile([np.nansum(weight * F[:, -1]) for F in boot], [.025, .975])
        line(f"noise factor f^{a}" + (" (tuned)" if a == "0.75" else ""), only(a), f"{errors[a]:.4f} ({spread[a][0]:.4f} to {spread[a][1]:.4f})")
    L += ["", "| Stratum (Twall, size) | Weight | Simulation F(10), F(20), F(30) | Tuned F(10), F(20), F(30) |", "|---|---|---|---|"]
    F_tuned = curves(only("0.75"), strata)
    for s, w, x, y in zip(strata, weight, F_sim, F_tuned):
        L.append(f"| {s[0]}, {('small', 'medium', 'large')[s[1]]} | {w:.2f} | " + ", ".join(f"{x[k]:.2f}" for k in (9, 19, 29)) + " | " + ", ".join(f"{y[k]:.2f}" for k in (9, 19, 29)) + " |")

    # Simulation split into two random halves of blocks: the error of a perfect emulator with half of the data.
    split = []
    for _ in range(200):
        side = {(t, b): rng.random() < 0.5 for t in DEV for b in range(20)}
        split.append(error(curves([r for r in sim if side[r[0][0], r[3]]], strata), curves([r for r in sim if not side[r[0][0], r[3]]], strata)))
    floor = float(np.quantile(split, .95))
    # Null spread between two arms with the same policy, at the size of the evaluation.
    pairs = np.array([error(curves(resample("0.75", args.eval_bubbles), strata)) - error(curves(resample("0.75", args.eval_bubbles), strata)) for _ in range(400)])
    mde = float((2.571 + 0.920) * pairs.std(ddof=1) / np.sqrt(6)); delta = max(0.20 * errors["0.75"], mde)

    W = lc.H                                                  # the evaluation sees windows of 30 frames, 100 parent states per Twall

    def guards(idx):
        """Guard statistics of a set of tuned windows, given (Twall, head, window) indices: mean over Twall."""
        g = []
        for t in DEV:
            part = [(paths["0.75", t, s], b) for tt, s, b in idx if tt == t]; ref = data[t]
            cut = lambda k, j: np.concatenate([data[q][j][b * W:(b + 1) * W] for q, b in part])
            rate = 100 / W * np.mean([((data[q][3] >= b * W) & (data[q][3] < (b + 1) * W)).sum() for q, b in part])
            g.append([wasserstein_distance(cut(0, 1), ref[1]), abs(cut(0, 2).mean() - ref[2].mean()), abs(rate - 100 * len(ref[3]) / len(ref[1]))])
        return np.mean(g, axis=0)
    draw = lambda: [(t, int(rng.integers(3)), int(rng.integers(63))) for t in DEV for _ in range(100)]
    null = np.abs([guards(draw()) - guards(draw()) for _ in range(400)]); margins = np.quantile(null, .90, axis=0)
    base = guards([(t, s, b) for t in DEV for s in range(3) for b in range(63)])

    amb = {"simulation": sum(r[4] == 2 for r in sim) / len(sim), "tuned": sum(r[4] == 2 for r in only("0.75")) / len(only("0.75"))}
    clear = lambda rr: [r for r in rr if r[4] < 2]
    error_clear = error(curves(clear(only("0.75")), strata), curves(clear(sim), strata))
    gates = {"1 tracker can decide (ambiguous <= 0.20)": max(amb.values()) <= 0.20, "2 event inside the horizon (F(30) >= 0.10 in most strata)": bool((F_sim[:, -1] >= 0.10).mean() > 0.5),
             "3 there is an error to fix (tuned error > split-half floor)": errors["0.75"] > floor, "4 global gain changes the fate (95% ranges of F(30) at f^0 and f^1 do not overlap)": bool(f30["0"][1] < f30["1"][0] or f30["1"][1] < f30["0"][0])}
    L += ["", f"Split-half error of the simulation: median {np.median(split):.4f}, 95% quantile {floor:.4f}. Tuned error without uncertain identities: {error_clear:.4f}.", "", "## Gates", ""] + [f"- {k}: **{'pass' if v else 'FAIL'}**" for k, v in gates.items()]
    L += ["", "## Frozen", "", f"- Error of the static tuned arm: {errors['0.75']:.4f}; 20% of it: {0.2 * errors['0.75']:.4f}; MDE with 6 paired seeds and {args.eval_bubbles} bubbles per arm and seed: {mde:.4f}.",
          f"- **delta = {delta:.4f}** ({100 * delta / errors['0.75']:.0f}% of the static error).", "- Guard margins (against the fixed tuned baseline): " + "; ".join(f"{n} {m:.4g} (tuned value {b:.4g})" for n, m, b in zip(("heat-flux W1", "vapor fraction", "rising per 100 frames"), margins, base)) + ".",
          "- The MDE covers sampling only. Differences between training seeds are not in it, because no policy has been trained."]
    os.makedirs("results/fork_rl", exist_ok=True)
    json.dump({"delta": delta, "mde_sampling": mde, "static_error": errors["0.75"], "split_half_95": floor, "margins": {"heat_flux_w1": margins[0], "vapor_fraction": margins[1], "rising_rate": margins[2]}, "comparator": "fixed tuned baseline",
               "size_edges": edges.tolist(), "horizon": lc.H, "confirm": lc.CONFIRM, "gates": gates, "ambiguous": amb, "error_without_uncertain": error_clear, "errors": errors, "F_sim": F_sim.tolist(), "F_tuned": F_tuned.tolist(), "strata": strata, "weight": weight.tolist(), "eval_bubbles": args.eval_bubbles},
              open("results/fork_rl/frozen.json", "w"), indent=1, default=float)
    print("\n".join(L)); open("results/fork_rl/dev_gates.md", "w").write("\n".join(L) + "\n")
