# Diagnostics on saved rollouts, without the departure detector (CPU only; no new rollouts).
# Usage (from the repo root):
#   python scripts/rollout_diagnostics_v2.py --twall 97  --tags "" _L _head _R2s0 _R3s0
#   python scripts/rollout_diagnostics_v2.py --twall 107 --tags _S _L _head _R2s0 _R3s0
# Each tag names <DATA>/Twall_<T>_rollout<tag>_vapor.npy and _fields128.npy (tag "" = the first S rollout at Twall 97).
#
# It answers two questions:
#   1. What does R3 do to the wall? Bubble counts from connected vapor regions (no detector), wall vapor coverage,
#      and near-wall liquid temperature and liquid fraction, per 300-frame block and overall.
#      If R3 "hacks" the detector, the wall should show many small, short-lived vapor blobs.
#      If R3 heats the wall instead, the wall-row liquid fraction or (Twall - liquid temperature) rises.
#   2. How does the rollout compare with Table 8 of the Bubbleformer paper? The paper's relative vapor volume error,
#      RVV = mean over frames of (V_model - V_sim) / V_sim, where V is the number of vapor cells (dfun > 0) at 512 x 512.
#      Reported signed, and with |.| inside the mean, over the first 200 frames and over the whole rollout.
#      Also the heat-flux KL divergence D(P_sim || P_model) from kernel density estimates of the 128 x 128 heat-flux
#      proxy (the paper uses the full-resolution heat flux, so this KL is close to, not equal to, the paper's).
# Output: results/diagnostics/rollout_diagnostics_Twall_<T>.md and .json
import argparse, json, os
import numpy as np
from scipy import ndimage, stats

p = argparse.ArgumentParser()
p.add_argument("--twall", type=int, required=True)
p.add_argument("--tags", nargs="+", required=True, help='rollout tags; use "" for the untagged S rollout')
p.add_argument("--data", default="/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D")
p.add_argument("--out", default="results/diagnostics")
p.add_argument("--every", type=int, default=5, help="count bubbles on every n-th frame (labeling is slow)")
args = p.parse_args()

FIRST = 105                 # first predicted frame (rollouts start from frames 100-104)
WALL_ROWS = 2               # bottom pixel rows that count as the heater wall, as in detect_departures.py
MIN_BUBBLE = 20             # pixels; smaller vapor regions are not counted as bubbles
SMALL_WALL_BLOB = 200       # pixels; wall blobs below the detector's MIN_AREA are counted separately
BLOCK = 300                 # frames per block in the per-block table
name = f"Twall_{args.twall}"
meta = json.load(open(f"{args.data}/{name}.json"))
heater = meta["heater"]
x512 = meta["x_min"] + (np.arange(512) + 0.5) * (meta["x_max"] - meta["x_min"]) / 512
x128 = meta["x_min"] + (np.arange(128) + 0.5) * (meta["x_max"] - meta["x_min"]) / 128
over_512 = (x512 >= heater["xMin"]) & (x512 <= heater["xMax"])
over_128 = (x128 >= heater["xMin"]) & (x128 <= heater["xMax"])


def bubble_counts(frame):
    """Bubbles in the domain, bubbles touching the wall, and small wall blobs, for one 512 x 512 vapor mask."""
    labels, n = ndimage.label(frame)
    if n == 0:
        return 0, 0, 0
    sizes = np.bincount(labels.ravel())[1:]
    wall = np.unique(labels[:WALL_ROWS][labels[:WALL_ROWS] > 0]) - 1
    big = sizes >= MIN_BUBBLE
    return int(big.sum()), int(big[wall].sum()), int((sizes[wall] < SMALL_WALL_BLOB).sum())


def heat_flux(fields):
    """The same 128 x 128 wall heat-flux proxy as compare_rollout_timing_v2.py."""
    dfun, temp = fields[:, 0, 0, over_128].astype(np.float32), fields[:, 1, 0, over_128].astype(np.float32)
    return (0.054 * (dfun < 0) * (heater["wallTemp"] - temp) / ((1 / 32) * 0.0007)).mean(axis=1)


def per_frame(vapor, fields):
    """Per-frame signals of one stretch: vapor cells, wall coverage, wall liquid fraction and superheat, heat flux."""
    dfun_wall, temp_wall = fields[:, 0, 0, over_128].astype(np.float32), fields[:, 1, 0, over_128].astype(np.float32)
    liquid = dfun_wall < 0
    superheat = np.where(liquid, heater["wallTemp"] - temp_wall, np.nan)
    return {"vapor_cells": vapor.reshape(len(vapor), -1).sum(axis=1).astype(float),
            "wall_coverage": vapor[:, 0, over_512].mean(axis=1),
            "wall_liquid_fraction": liquid.mean(axis=1),
            "wall_liquid_superheat": np.nanmean(superheat, axis=1),
            "heat_flux": heat_flux(fields)}


def kl_divergence(sim, model):
    """D_KL(P_sim || P_model) from Gaussian kernel density estimates on a shared grid."""
    grid = np.linspace(min(sim.min(), model.min()), max(sim.max(), model.max()), 512)
    p_sim, p_model = stats.gaussian_kde(sim)(grid) + 1e-12, stats.gaussian_kde(model)(grid) + 1e-12
    p_sim, p_model = p_sim / p_sim.sum(), p_model / p_model.sum()
    return float(np.sum(p_sim * np.log(p_sim / p_model)))


def summarize(vapor, fields, sim=None):
    signals = per_frame(vapor, fields)
    counts = np.array([bubble_counts(vapor[t]) for t in range(0, len(vapor), args.every)])
    row = {"bubbles in domain": counts[:, 0].mean(), "bubbles on wall": counts[:, 1].mean(),
           f"small wall blobs (< {SMALL_WALL_BLOB} px)": counts[:, 2].mean(),
           "wall vapor coverage": signals["wall_coverage"].mean(),
           "wall-row liquid fraction": signals["wall_liquid_fraction"].mean(),
           "wall-row liquid superheat (Twall - T)": float(np.nanmean(signals["wall_liquid_superheat"])),
           "heat-flux mean": signals["heat_flux"].mean(), "heat-flux std": signals["heat_flux"].std(),
           "vapor fraction": vapor.mean()}
    blocks = []
    for b in range(0, len(vapor), BLOCK):
        c = counts[b // args.every:(b + BLOCK) // args.every]
        blocks.append({"frames": f"{FIRST + b}-{FIRST + min(b + BLOCK, len(vapor)) - 1}", "bubbles in domain": c[:, 0].mean(),
                       "bubbles on wall": c[:, 1].mean(), "wall vapor coverage": signals["wall_coverage"][b:b + BLOCK].mean()})
    if sim is not None:
        relative = (signals["vapor_cells"] - sim["vapor_cells"]) / sim["vapor_cells"]
        for label, sl in (("first 200 frames", slice(0, 200)), ("whole rollout", slice(None))):
            row[f"RVV signed, {label}"] = relative[sl].mean()
            row[f"RVV absolute, {label}"] = np.abs(relative[sl]).mean()
            row[f"heat-flux KL (proxy), {label}"] = kl_divergence(sim["heat_flux"][sl], signals["heat_flux"][sl])
    return row, blocks, signals


n_frames = None
columns, block_tables = {}, {}
for tag in args.tags:
    vapor = np.load(f"{args.data}/{name}_rollout{tag}_vapor.npy")
    fields = np.load(f"{args.data}/{name}_rollout{tag}_fields128.npy")
    if n_frames is None:
        n_frames = len(vapor)
        sim_vapor = np.asarray(np.load(f"{args.data}/{name}_vapor.npy", mmap_mode="r")[FIRST:FIRST + n_frames])
        sim_fields = np.asarray(np.load(f"{args.data}/{name}_fields128.npy", mmap_mode="r")[FIRST:FIRST + n_frames])
        columns["simulation"], block_tables["simulation"], sim_signals = summarize(sim_vapor, sim_fields)
    assert len(vapor) == n_frames, f"rollout {tag!r} has {len(vapor)} frames, the first one has {n_frames}"
    label = tag or "_S (first rollout)"
    columns[label], block_tables[label], _ = summarize(vapor, fields, sim_signals)
    print(f"{label}: done", flush=True)

keys = list(dict.fromkeys(k for c in columns.values() for k in c))
lines = [f"# Rollout diagnostics without the detector, Twall {args.twall}", "",
         f"Frames {FIRST}-{FIRST + n_frames - 1}. Bubble counts use every {args.every}th frame. "
         "RVV and KL compare with the simulation over the same frames (paper Table 8 definitions; KL on the 128 x 128 proxy).", "",
         "| Statistic | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
for k in keys:
    lines.append(f"| {k} | " + " | ".join(f"{c[k]:.3g}" if k in c else "-" for c in columns.values()) + " |")
lines += ["", "## Per 300-frame block: bubbles in domain / bubbles on wall / wall coverage", "",
          "| Frames | " + " | ".join(block_tables) + " |", "|---" * (len(block_tables) + 1) + "|"]
for i, block in enumerate(block_tables["simulation"]):
    cells = [f"{t[i]['bubbles in domain']:.1f} / {t[i]['bubbles on wall']:.1f} / {t[i]['wall vapor coverage']:.2f}"
             for t in block_tables.values()]
    lines.append(f"| {block['frames']} | " + " | ".join(cells) + " |")
table = "\n".join(lines)
print(table)
os.makedirs(args.out, exist_ok=True)
out = f"{args.out}/rollout_diagnostics_{name}"
open(f"{out}.md", "w").write(table + "\n")
json.dump({"columns": {c: {k: float(v) for k, v in row.items()} for c, row in columns.items()},
           "blocks": block_tables}, open(f"{out}.json", "w"), indent=1, default=float)
