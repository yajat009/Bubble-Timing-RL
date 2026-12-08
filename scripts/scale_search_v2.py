# Experiment 8B: search a few numbers with a reward, instead of 3.9M weights.
# Usage: PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/scale_search_v2.py --ckpt <S ckpt> --seed 0 [--shuffle]
# The policy is the frozen pretrained head with its samples multiplied by exp(a_field + b * (Twall - 100) / 10). 4 numbers: a for dfun,
# temperature and velocity, and one slope b with wall temperature. Start: the tuned noise size (alpha 0.75, b = 0).
# Cross-entropy method: each generation draws 12 candidates, runs each at the 6 training wall temperatures (1,000 frames, the same starts and noise seed for
# all candidates), and moves the mean and the spread toward the best 4. Score of a candidate = mean over the 6 files of
#   -( |rising ratio - 1| + 0.25 * heat-flux histogram W1 / std of the simulation's heat flux ).
# Gate: a candidate whose departure count (frozen detector, mean ratio over the 6 files) is outside 0.8-1.25 ranks below every candidate inside.
# --grid: no search. Score a fixed 4 x 3 grid once (common factor 0.75, 1, 1.25, 1.5 on the tuned factors; slope -0.3, 0, 0.3) and take the best.
# The result is the mean after the last generation. --shuffle: the scores are permuted before the best 4 are chosen (random-reward control).
# Why this can work where the weight update did not: a candidate's score averages 6 rollouts of the SAME policy, and no credit must be given to single steps.
# Output: <work>/runs/search[_shuffled]_s<seed>/ with state.pkl (resume), log.jsonl and policy.json.
import argparse, json, os, pickle
import numpy as np, torch
from flow_matching_head import load_head
from posttrain_common import (DATA, Backbone, load_metadata, run_rollout, rollout_statistics, reference_statistics, heater_columns, wasserstein_distance)
from bubbleformer_io import fluid_params

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--seed", type=int, required=True); p.add_argument("--shuffle", action="store_true"); p.add_argument("--grid", action="store_true")
p.add_argument("--start", type=float, nargs=4, required=True, help="tuned factors: dfun, temperature, velx, vely")
p.add_argument("--twalls", type=int, nargs="+", default=[90, 94, 98, 102, 106, 110])
p.add_argument("--generations", type=int, default=8); p.add_argument("--candidates", type=int, default=12); p.add_argument("--elite", type=int, default=4)
p.add_argument("--bundles", type=int, default=200); p.add_argument("--batch", type=int, default=8)
p.add_argument("--work", default="/pub/ynagaraj/bubble_posttrain"); p.add_argument("--data", default=DATA); p.add_argument("--pretrained", default=None)
args = p.parse_args()
FRAMES, START = 5, 100
device = "cuda" if torch.cuda.is_available() else "cpu"


def factors(theta, twall):
    """Policy parameters -> 4 factors at one wall temperature, limited to 0.3 ... 8."""
    a = np.array([theta[0], theta[1], theta[2], theta[2]]) + theta[3] * (twall - 100) / 10
    return np.clip(np.exp(a), 0.3, 8.0)


def save(path, text_or_state):
    with open(path + ".tmp", "wb") as f:
        f.write(text_or_state)
    os.replace(path + ".tmp", path)


assert not (args.grid and args.shuffle)
if args.grid:
    args.generations, args.candidates, args.elite = 1, 12, 1
run = f"{args.work}/runs/{'grid' if args.grid else 'search_shuffled' if args.shuffle else 'search'}_s{args.seed}"; os.makedirs(run, exist_ok=True)
start = np.log(args.start)
state = {"mean": np.array([start[0], start[1], (start[2] + start[3]) / 2, 0.0]), "std": np.array([0.25, 0.25, 0.25, 0.15]), "generation": 0, "scores": {}, "log": []}
if os.path.exists(f"{run}/state.pkl"):
    state = pickle.load(open(f"{run}/state.pkl", "rb")); print(f"resumed at generation {state['generation']}, {len(state['scores'])} rollouts done", flush=True)
head, normalizer = load_head(args.pretrained or f"{args.work}/head_pretrained_s{args.seed}.pt", device, None)
backbone = Backbone(args.ckpt, device)
metas = {t: load_metadata(t, args.data) for t in args.twalls}
assert all((heater_columns(m) == heater_columns(metas[args.twalls[0]])).all() for m in metas.values())
references = {t: reference_statistics(t, FRAMES * args.bundles, args.data) for t in args.twalls}
fields = {t: np.load(f"{args.data}/Twall_{t}_fields512.npy", mmap_mode="r") for t in args.twalls}
while state["generation"] < args.generations:
    g = state["generation"]
    rng = np.random.default_rng([args.seed, g])                     # the same candidates and starts after a resume; arms differ only in selection
    theta = state["mean"] + state["std"] * rng.standard_normal((args.candidates, 4))
    if args.grid:
        theta = np.array([state["mean"] + np.array([np.log(f)] * 3 + [b]) for f in (0.75, 1.0, 1.25, 1.5) for b in (-0.3, 0.0, 0.3)])
    starts = {t: int(rng.integers(START, len(fields[t]) - FRAMES * args.bundles - FRAMES)) for t in args.twalls}
    jobs = [(c, t) for t in args.twalls for c in range(args.candidates)]
    for i in range(0, len(jobs), args.batch):
        batch = [j for j in jobs[i:i + args.batch]]
        if all(j in state["scores"] for j in batch):
            continue
        frames = torch.from_numpy(np.stack([fields[t][starts[t]:starts[t] + FRAMES] for _, t in batch]).astype(np.float32)).to(device)
        fluid = torch.cat([fluid_params(metas[t]) for _, t in batch]).to(device)
        walls = torch.tensor([float(t) for _, t in batch], device=device)
        flux_walls = torch.tensor([float(metas[t]["heater"]["wallTemp"]) for _, t in batch])
        head.output_scale = torch.tensor(np.stack([np.tile(factors(theta[c], t), FRAMES) for c, t in batch]), dtype=torch.float32, device=device).view(len(batch), -1, 1, 1)
        try:
            out = run_rollout(backbone, head, normalizer, frames, fluid, walls, metas[batch[0][1]], args.bundles, flux_wall_temp=flux_walls.to(device),
                              noise_seeds=[10 ** 6 * args.seed + 1000 * g + t for _, t in batch])          # the same noise for all candidates at one Twall
        except FloatingPointError as error:
            print(error, flush=True); out = None
        for k, (c, t) in enumerate(batch):
            if out is None:
                state["scores"][c, t] = (-3.0, 0.0, 9.0, 0.0); continue           # a batch with a rollout that is not finite counts as bad
            s = rollout_statistics(out["heat_flux"][k], out["vapor_128"][k], references[t]["quiet_threshold"])
            ref = references[t]["statistics"]; ratio = s["rising_rate"] / ref["rising_rate"]
            flux = wasserstein_distance(s["heat_flux"], ref["heat_flux"]) / np.std(ref["heat_flux"])
            state["scores"][c, t] = (-(abs(ratio - 1) + 0.25 * min(flux, 8.0)), ratio, flux, s["departure_rate"] / ref["departure_rate"])
        save(f"{run}/state.pkl", pickle.dumps(state))
    table = np.array([[state["scores"][c, t] for t in args.twalls] for c in range(args.candidates)])       # (candidates, files, 4)
    frozen = table[:, :, 3].mean(axis=1); outside = np.maximum(0.8 - frozen, 0) + np.maximum(frozen - 1.25, 0)
    score = table[:, :, 0].mean(axis=1) - np.where(outside > 0, 10 + outside, 0)
    used = np.random.default_rng([args.seed, g, 7]).permutation(score) if args.shuffle else score
    best = np.argsort(-used)[:args.elite]
    row = {"generation": g, "mean": state["mean"].tolist(), "std": state["std"].tolist(), "theta": theta.tolist(), "score": score.tolist(), "best": best.tolist(),
           "mean_score": float(score.mean()), "mean_ratio": float(table[:, :, 1].mean()), "mean_flux": float(table[:, :, 2].mean()), "frozen": frozen.tolist(), "table": table.tolist(), "ratio_by_twall": table[:, :, 1].mean(axis=0).tolist()}
    state["mean"] = theta[best[0]] if args.grid else 0.3 * state["mean"] + 0.7 * theta[best].mean(axis=0)
    state["std"] = np.maximum(0.3 * state["std"] + 0.7 * theta[best].std(axis=0), 0.05)
    state["log"].append(row); state["scores"] = {}; state["generation"] += 1
    save(f"{run}/state.pkl", pickle.dumps(state))
    print(json.dumps({k: row[k] for k in ("generation", "mean", "mean_score", "mean_ratio", "mean_flux")}), flush=True)
save(f"{run}/log.jsonl", "".join(json.dumps(r) + "\n" for r in state["log"]).encode())
save(f"{run}/policy.json", json.dumps({"theta": state["mean"].tolist(), "factors": {t: factors(state["mean"], t).tolist() for t in (85, 97, 107, 117)}}).encode())
print("done", run)
