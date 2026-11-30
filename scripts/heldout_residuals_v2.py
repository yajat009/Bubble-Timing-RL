# Is the head's noise the right size on held-out wall temperatures? (one GPU, about 10-20 minutes)
# Usage (from the repo root):
#   PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/heldout_residuals_v2.py \
#       --ckpt <S ckpt> --head /pub/ynagaraj/bubble_posttrain/head_pretrained.pt --twalls 90 98 106 97 107
#
# The head was pretrained on the backbone's one-step errors (residual = true next frames - backbone prediction)
# on 6 files that the backbone was also trained on. On held-out files the backbone's errors may be larger.
# If the head's samples stay at the training size there, the head adds too little randomness (under-dispersion).
#
# For each file, from true input frames (no rollout), on 40 windows spread over frames 100-1990:
#   - true residual RMS per field, on the 128 x 128 grid;
#   - RMS of the head's sampled residual (4 samples per window), and the spread between samples.
# Ratio = head sample RMS / true residual RMS. About 1 on training files is expected. Clearly below 1 on 97 and 107
# means the head is under-dispersed there.
# Output: results/diagnostics/heldout_residuals.md and .json
import argparse, json, os
import numpy as np, torch
from flow_matching_head import average_to_128, sample_residual, load_head
from posttrain_common import DATA, Backbone, load_metadata
from bubbleformer_io import FIELDS, fluid_params, read_frames

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--head", required=True)
p.add_argument("--twalls", type=int, nargs="+", default=[90, 98, 106, 97, 107])
p.add_argument("--windows", type=int, default=40)
p.add_argument("--samples", type=int, default=4)
p.add_argument("--data", default=DATA)
p.add_argument("--out", default="results/diagnostics")
p.add_argument("--scales", default="/pub/ynagaraj/bubble_posttrain/head_data/scales.json")
args = p.parse_args()

FRAMES, START = 5, 100
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
backbone = Backbone(args.ckpt, device)
head, normalizer = load_head(args.head, device, args.scales)
results = {}
for t in args.twalls:
    metadata = load_metadata(t, args.data)
    fields128 = np.load(f"{args.data}/Twall_{t}_fields128.npy", mmap_mode="r")
    full_path = f"{args.data}/Twall_{t}_fields512.npy"
    full = np.load(full_path, mmap_mode="r") if os.path.exists(full_path) else None
    starts = np.linspace(START, len(fields128) - 2 * FRAMES, args.windows).astype(int)
    fluid = fluid_params(metadata).to(device)
    true_sq, head_sq, spread_sq = np.zeros(4), np.zeros(4), np.zeros(4)
    for s in starts:
        frames = (torch.from_numpy(full[s:s + FRAMES].astype(np.float32)) if full is not None
                  else read_frames(args.data, f"Twall_{t}", s, s + FRAMES))[None].to(device)
        prediction = average_to_128(backbone(frames, fluid))                        # (1, 5, 4, 128, 128)
        truth = torch.from_numpy(fields128[s + FRAMES:s + 2 * FRAMES].astype(np.float32))[None].to(device)
        condition = normalizer.build_condition(prediction, average_to_128(frames[:, -1]),
                                               torch.tensor([float(t)], device=device))
        condition = condition.expand(args.samples, -1, -1, -1)
        _, sample = sample_residual(head, condition)
        sampled = normalizer.to_physical_residual(sample)                          # (samples, 5, 4, 128, 128)
        true_sq += ((truth - prediction) ** 2).mean(dim=(0, 1, 3, 4)).cpu().numpy()
        head_sq += (sampled ** 2).mean(dim=(0, 1, 3, 4)).cpu().numpy()
        spread_sq += sampled.var(dim=0).mean(dim=(0, 2, 3)).cpu().numpy()
    n = len(starts)
    results[t] = {"true_rms": np.sqrt(true_sq / n).tolist(), "head_rms": np.sqrt(head_sq / n).tolist(),
                  "between_sample_std": np.sqrt(spread_sq / n).tolist(),
                  "held_out": t not in normalizer.values.get("twalls", [])}
    print(t, results[t], flush=True)

lines = ["# Head noise size on training and held-out files", "",
         f"Head `{args.head}`. {args.windows} windows per file from true input frames; {args.samples} head samples each. "
         "Ratio = head sample RMS / true one-step residual RMS (128 x 128).", "",
         "| Twall | Held out | " + " | ".join(f"{f}: true RMS / ratio" for f in FIELDS) + " |",
         "|---" * (len(FIELDS) + 2) + "|"]
for t, r in results.items():
    cells = [f"{r['true_rms'][k]:.3g} / {r['head_rms'][k] / r['true_rms'][k]:.2f}" for k in range(4)]
    lines.append(f"| {t} | {'yes' if r['held_out'] else 'no'} | " + " | ".join(cells) + " |")
table = "\n".join(lines)
print(table)
os.makedirs(args.out, exist_ok=True)
open(f"{args.out}/heldout_residuals.md", "w").write(table + "\n")
json.dump({str(k): v for k, v in results.items()}, open(f"{args.out}/heldout_residuals.json", "w"), indent=1)
