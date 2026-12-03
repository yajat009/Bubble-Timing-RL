# Table 8 audit: does the start frame explain the gap to the Bubbleformer paper's relative vapor-volume (RVV) error?
# The paper reports RVV 2.66 (S) and 0.38 (L) at Twall 97, and 2.32 (S) and 0.12 (L) at Twall 107, with no horizon or
# start frame. We get 0.15-0.25 for S from start frame 100, over 200 frames and over the whole rollout. An RVV near
# 2.7 needs about 3.7 times too much vapor, or a very small simulated vapor volume. The second happens early in a
# simulation, during the startup transient (the checkpoint's own data settings start at frame 100).
#
# Usage (from the repo root, on a GPU node):
#   PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/rvv_start_sweep_v2.py \
#       --ckpt S=<S.ckpt> L=<L.ckpt> --twalls 97 107 --starts 0 10 25 50 100 300 1000 --frames 200
#
# For each model, Twall and start frame s: give the model true frames s ... s+4, roll out --frames frames, and compare
# the vapor cells (dfun > 0, 512 x 512) per frame with the simulation over the same frames:
#   RVV = mean over frames of (V_model - V_sim) / V_sim   (paper's definition), signed and with |.| inside the mean,
#   and the ratio of the mean volumes, mean(V_model) / mean(V_sim) - 1, which is not sensitive to small V_sim.
# Also reports the smallest and mean V_sim in the window, to show whether the reference volume is small there.
# Output: results/diagnostics/rvv_start_sweep.{md,json}
import argparse, json, os, time
import numpy as np, torch
from bubbleformer_io import FIELDS, load_model, fluid_params, read_frames

p = argparse.ArgumentParser()
p.add_argument("--ckpt", nargs="+", required=True, help="NAME=path pairs, e.g. S=... L=...")
p.add_argument("--twalls", type=int, nargs="+", default=[97, 107])
p.add_argument("--starts", type=int, nargs="+", default=[0, 10, 25, 50, 100, 300, 1000])
p.add_argument("--frames", type=int, default=200)
p.add_argument("--data", default="/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D")
p.add_argument("--out", default="results/diagnostics")
args = p.parse_args()

W = 5
dev = "cuda" if torch.cuda.is_available() else "cpu"
rows = []
for spec in args.ckpt:
    label, path = spec.split("=", 1)
    model, diff, div = load_model(path, dev)
    shift = torch.tensor([diff[k] for k in FIELDS]).view(1, 4, 1, 1)
    scale = torch.tensor([div[k] for k in FIELDS]).view(1, 4, 1, 1)
    for twall in args.twalls:
        name = f"Twall_{twall}"
        meta = json.load(open(f"{args.data}/{name}.json"))
        cond = fluid_params(meta).to(dev)
        sim_vapor = np.load(f"{args.data}/{name}_vapor.npy", mmap_mode="r")
        for s in args.starts:
            n = min(args.frames, len(sim_vapor) - (s + W))
            x = ((read_frames(args.data, name, s, s + W) - shift) / scale)[None].to(dev)
            v_model = []
            t0 = time.time()
            with torch.no_grad():
                for b in range(-(-n // W)):
                    x = model(x, cond)
                    y = (x[0].cpu() * scale + shift).numpy()
                    if not np.isfinite(y).all():
                        raise RuntimeError(f"{label} {name} start {s}: not finite at bundle {b}")
                    v_model.extend((y[:, 0] > 0).reshape(W, -1).sum(axis=1).tolist())
            v_model = np.array(v_model[:n], dtype=float)
            v_sim = np.asarray(sim_vapor[s + W:s + W + n]).reshape(n, -1).sum(axis=1).astype(float)
            rel = (v_model - v_sim) / np.maximum(v_sim, 1.0)
            row = {"model": label, "twall": twall, "start": s, "frames": n,
                   "RVV signed": float(rel.mean()), "RVV absolute": float(np.abs(rel).mean()),
                   "ratio of means - 1": float(v_model.mean() / max(v_sim.mean(), 1.0) - 1),
                   "min V_sim": float(v_sim.min()), "mean V_sim": float(v_sim.mean()), "mean V_model": float(v_model.mean())}
            rows.append(row)
            print(f"{label} {name} start {s}: RVV abs {row['RVV absolute']:.3f} signed {row['RVV signed']:.3f} "
                  f"(min V_sim {row['min V_sim']:.0f}) in {time.time() - t0:.0f} s", flush=True)
    del model
    torch.cuda.empty_cache() if dev == "cuda" else None

keys = ["RVV absolute", "RVV signed", "ratio of means - 1", "min V_sim", "mean V_sim", "mean V_model"]
paper = {("S", 97): 2.658, ("S", 107): 2.318, ("L", 97): 0.376, ("L", 107): 0.123}
lines = ["# Table 8 audit: RVV against the start frame", "",
         f"{args.frames}-frame rollouts. Paper Table 8 RVV: S 2.658 / 2.318, L 0.376 / 0.123 (Twall 97 / 107). "
         "V = vapor cells (dfun > 0) at 512 x 512.", "",
         "| Model | Twall | Start | " + " | ".join(keys) + " | Paper RVV |", "|---" * (len(keys) + 4) + "|"]
for r in rows:
    lines.append(f"| {r['model']} | {r['twall']} | {r['start']} | " + " | ".join(f"{r[k]:.3g}" for k in keys)
                 + f" | {paper.get((r['model'], r['twall']), '-')} |")
os.makedirs(args.out, exist_ok=True)
open(f"{args.out}/rvv_start_sweep.md", "w").write("\n".join(lines) + "\n")
json.dump(rows, open(f"{args.out}/rvv_start_sweep.json", "w"), indent=1)
print("\n".join(lines))
