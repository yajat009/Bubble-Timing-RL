# A1 table: which statistics notice that S and L lack bubbles? (CPU; ensembles from audit_ensemble.sbatch)
# Usage (from the repo root): PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/audit_table_v2.py
# 8 rollouts of 1,895 frames per model and Twall, each compared with the whole simulation.
# Statistics: heat-flux histogram (W1), vapor fraction, and relative errors of the rising count (height 1) and the frozen departure count.
# Noise limit of a statistic: the largest distance between the two halves of the simulation, over 20 circular positions of the split. A
# rollout is flagged if its distance is larger. Halves are shorter than a rollout, so the limit is lenient, in the same way for every statistic.
# There is one simulation per Twall, so this noise is variation in time within one simulation, not between simulations.
# Output: results/posttrain/audit/audit_table.md and .json
import glob, json, os
from multiprocessing import Pool
import numpy as np
from detect_departures import find_departures
from posttrain_common import reference_statistics, wasserstein_distance, DATA
from rising_bubbles import crossing_frames
ROLLOUTS, STATS = "/pub/ynagaraj/bubble_posttrain/eval_rollouts", ["heat flux", "vapor fraction", "rising", "departures"]


def series(heat_flux, vapor):
    """Per-frame signals: heat flux, vapor fraction, number of rising bubbles, number of departures."""
    n = len(heat_flux); rising, departures = np.zeros(n), np.zeros(n)
    np.add.at(rising, crossing_frames(vapor)[8], 1)
    np.add.at(departures, [t for t, _ in find_departures(vapor, 0.1, cell=4)[0]], 1)
    return np.stack([heat_flux, vapor.mean(axis=(1, 2)), rising, departures])


def distances(a, b, level):
    """Distances between two stretches; all but the heat flux are relative to the simulation's level."""
    return np.array([wasserstein_distance(a[0], b[0])] + [abs(a[k].mean() - b[k].mean()) / level[k] for k in (1, 2, 3)])


def load(path):
    if isinstance(path, int):
        ref = reference_statistics(path, 1895, DATA, 1); return path, series(ref["heat_flux"], ref["vapor_128"])
    z = np.load(path); return path, series(z["heat_flux"], np.unpackbits(z["vapor_bits"])[:np.prod(z["shape"])].reshape(z["shape"]).astype(bool))


if __name__ == "__main__":
    walls = (85, 97, 107, 117)
    paths = {(m, t): sorted(glob.glob(f"{ROLLOUTS}/audit_{m}_{t}/*.npz")) for t in walls for m in "SL"}
    with Pool(8) as pool:
        data = dict(pool.imap_unordered(load, list(walls) + [p for v in paths.values() for p in v]))
    lines = ["# Audit of S and L with ensembles of 8 rollouts", "", "Cells: mean distance / noise limit (rollouts flagged of 8). The count columns also give the mean "
             "ratio to the simulation and its std over rollouts.", "", "| Twall | Model | Heat-flux histogram | Vapor fraction | Rising bubbles | Departures (frozen detector) |", "|---|---|---|---|---|---|"]
    out = {}
    for t in walls:
        sim = data[t]; level = sim.mean(axis=1); n = sim.shape[1]
        limit = np.max([distances(*np.split(np.roll(sim, s, axis=1)[:, :n // 2 * 2], 2, axis=1), level) for s in np.linspace(0, n / 2, 20, endpoint=False).astype(int)], axis=0)
        for m in "SL":
            D = np.array([distances(data[p], sim, level) for p in paths[m, t]]); R = np.array([data[p].mean(axis=1) / level for p in paths[m, t]])
            cells = [f"{D[:, k].mean() / limit[k]:.1f} ({(D[:, k] > limit[k]).sum()})" + (f"; {R[:, k].mean():.2f} +- {R[:, k].std(ddof=1):.2f}" if k else "") for k in range(4)]
            lines.append(f"| {t} | {m} | " + " | ".join(cells) + " |")
            out[f"{t}/{m}"] = {"distance": D.tolist(), "ratio": R.tolist(), "limit": limit.tolist(), "n": len(D)}
    print("\n".join(lines)); open("results/posttrain/audit/audit_table.md", "w").write("\n".join(lines) + "\n")
    json.dump(out, open("results/posttrain/audit/audit_table.json", "w"), indent=1)
