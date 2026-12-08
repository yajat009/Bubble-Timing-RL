# Post-train the flow-matching head with a reward (run on a GPU node, from the repo root).
# Usage: PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/posttrain_v2.py --ckpt <S ckpt> --reward R3 --seed 0
#
# Rewards (see posttrain_common.REWARD_TERMS):
#   R2 = snapshot statistics: heat-flux histogram and vapor fraction;
#   R3 = timing statistics: departure rate, waiting times between departures, and lengths of quiet periods;
#   R3d = departure timing only: departure rate and waiting times (no heat-flux term);
#   R4 = R2 and R3 together.
#
# Each iteration:
#   1. Pick one training file and one start state (5 true frames at 512 x 512, from Twall_<T>_fields512.npy).
#   2. Generate a group of rollouts from that state with the sampling copy of the head.
#   3. Score each rollout against the simulation at the same wall temperature. Each distance is divided by its
#      noise scale (posttrain_common.reference_statistics), and the reward is minus their sum.
#   4. Turn the rewards into weights between 0 and 1: a rollout above the group mean gets a weight above 0.5,
#      a rollout below the mean gets a weight below 0.5.
#   5. Update the head with the DiffusionNFT loss on the kept steps of each rollout (noise, sample, condition):
#        positive velocity = (1 - beta) * sampling head + beta * head
#        negative velocity = (1 + beta) * sampling head - beta * head
#        loss = (1 / beta) * mean[weight * |positive - target|^2 + (1 - weight) * |negative - target|^2]
#      where target = sample - noise. This pulls the head toward samples of high-reward rollouts and pushes it
#      away from samples of low-reward rollouts. Two more terms keep it close to the data and to its start:
#        + lambda_sup * flow-matching loss on true training pairs
#        + lambda_ref * |head - pretrained head|^2
#   6. Move the sampling copy a small step toward the trained head (exponential moving average).
# The update follows ReAl and DiffusionNFT. The defaults below come from the calibration run (results/posttrain/RESULTS.md):
# the proposal's first settings (beta 0.1, lambda_sup 0.1, learning rate 5e-5) did not raise the reward in 60 iterations.
import argparse, copy, json, os, time
import numpy as np, torch
from flow_matching_head import ResidualHead, Normalizer, flow_matching_loss, output_scale_tensor
from posttrain_common import (DATA, Backbone, load_metadata, run_rollout, rollout_statistics,
                              distances_to_reference, compute_reward, reference_statistics, REWARD_TERMS)
from bubbleformer_io import fluid_params

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True, help="Bubbleformer-S checkpoint")
parser.add_argument("--reward", choices=list(REWARD_TERMS), required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--twalls", type=int, nargs="+", default=None, help="training files; default: those of the pretrained head")
parser.add_argument("--iters", type=int, default=48)
parser.add_argument("--group", type=int, default=8, help="rollouts per group")
parser.add_argument("--bundles", type=int, default=100, help="steps of 5 frames per rollout (100 steps = 500 frames)")
parser.add_argument("--keep", type=int, default=32, help="steps per rollout kept for the update")
parser.add_argument("--epochs", type=int, default=4, help="passes over the kept steps per iteration")
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--beta", type=float, default=0.5)
parser.add_argument("--lambda-sup", type=float, default=0.02)
parser.add_argument("--lambda-ref", type=float, default=0.01)
parser.add_argument("--ema", type=float, default=0.5, help="sampling head <- ema * sampling head + (1 - ema) * head")
parser.add_argument("--data", default=DATA)
parser.add_argument("--work", default="/pub/ynagaraj/bubble_posttrain")
parser.add_argument("--fixed-starts", type=int, default=12,
                    help="if > 0: draw this many (file, start frame) pairs once and cycle through them, so that the "
                         "reward of the same start can be compared across cycles; 0 = a new random start every iteration")
parser.add_argument("--pretrained", default=None, help="pretrained head checkpoint; default <work>/head_pretrained.pt")
parser.add_argument("--name", default=None, help="name of the run folder; default: <reward>_seed<seed>")
parser.add_argument("--term-cap", type=float, default=10.0, help="cap of each reward term, in noise scales")
parser.add_argument("--shuffle-rewards", action="store_true", help="Exp 7 control: give each rollout the reward of a random one in its group")
parser.add_argument("--local-credit", type=int, default=0, help="Exp 7, reward Rise only: weight each kept step by the rising bubbles in "
                    "the next N frames, compared over all kept steps of the group; 0 = one weight per rollout")
parser.add_argument("--easy", choices=["amplitude", "vapor"], default=None, help="Exp 8 positive control: replace the reward by the mean "
                    "square of the head's samples, or by the vapor fraction. More is better. Can the update raise something easy?")
parser.add_argument("--easy-reliability", type=float, default=0.0, help="Exp 8A: add noise to the easy reward until only this share of its variance is real")
parser.add_argument("--output-scale", type=float, nargs=4, default=None,
                    help="Exp 6: fixed factors (dfun, temperature, velx, vely) on every sample of the head, in training and evaluation")
args = parser.parse_args()
assert not args.local_credit or args.reward == "Rise", "--local-credit is defined for the Rise reward only"

FRAMES, START_FRAME = 5, 100
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(args.seed); np.random.seed(args.seed)

# Three copies of the head: the one that is trained, the sampling copy that generates rollouts,
# and the frozen pretrained head for the lambda_ref term.
pretrained = torch.load(args.pretrained or f"{args.work}/head_pretrained.pt", map_location="cpu")
normalizer = Normalizer(pretrained["scales"]).to(device)
train_walls = args.twalls or pretrained["twalls"]
head = ResidualHead(pretrained["width"]).to(device)
head.load_state_dict(pretrained["head"])
head_pretrained = copy.deepcopy(head).eval().requires_grad_(False)
head_sampling = copy.deepcopy(head).eval().requires_grad_(False)
if args.output_scale:                  # in all 3 copies, so that every saved state_dict has it (the velocity does not use it)
    for copy_ in (head, head_pretrained, head_sampling):
        copy_.output_scale.copy_(output_scale_tensor(args.output_scale, device))
optimizer = torch.optim.AdamW(head.parameters(), args.lr, weight_decay=0.0)
backbone = Backbone(args.ckpt, device)
rollout_frames = FRAMES * args.bundles

print("reference statistics ...", flush=True)
references = {t: reference_statistics(t, rollout_frames, args.data) for t in train_walls}
for t, ref in references.items():
    print(f"Twall {t}: {ref['statistics']['departure_rate']:.2f} departures per 100 frames; noise scales "
          + ", ".join(f"{k} {v:.3g}" for k, v in ref["noise_scales"].items()), flush=True)

# True training pairs for the lambda_sup term (the same data as the pretraining).
# Read into memory (3 GB): random reads from /pub made every iteration 2-4 times slower when the storage was slow.
supervised_files = [(t, np.load(f"{args.work}/head_data/Twall_{t}_pred128.npy"),
                     np.load(f"{args.data}/Twall_{t}_fields128.npy")) for t in train_walls]


def supervised_batch(size):
    """Normalized true residuals and their conditions, for `size` random windows of one random training file."""
    wall_temp, predictions, fields = supervised_files[np.random.randint(len(supervised_files))]
    window = np.random.randint(0, len(predictions), size)
    first = START_FRAME + FRAMES * window                         # first input frame of each window
    prediction = torch.from_numpy(predictions[window].astype(np.float32)).to(device)
    truth = torch.from_numpy(np.stack([fields[f + FRAMES:f + 2 * FRAMES] for f in first]).astype(np.float32)).to(device)
    last_input = torch.from_numpy(np.stack([fields[f + FRAMES - 1] for f in first]).astype(np.float32)).to(device)
    condition = normalizer.build_condition(prediction, last_input, torch.full((size,), float(wall_temp), device=device))
    return normalizer.to_normalized_residual(truth - prediction), condition


start_frames = {t: np.load(f"{args.data}/Twall_{t}_fields512.npy", mmap_mode="r") for t in train_walls}
# Fixed start states: the same number from each training file, spread over the file.
fixed_starts = []
for k in range(args.fixed_starts):
    t = train_walls[k % len(train_walls)]
    last_start = len(start_frames[t]) - rollout_frames - FRAMES
    fixed_starts.append((t, int(np.random.randint(START_FRAME, last_start))))
run_dir = f"{args.work}/runs/{args.name or f'{args.reward}_seed{args.seed}'}"
os.makedirs(run_dir, exist_ok=True)
# Resume: state.pt is written after every iteration, so a job that is stopped (the free-gpu partition stops jobs when a
# paying job needs the node) continues from its last finished iteration, with the same random numbers.
state_path, log_path = f"{run_dir}/state.pt", f"{run_dir}/log.jsonl"
first_iteration = 0
if os.path.exists(state_path):
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    changed = {k: (v, vars(args).get(k)) for k, v in state["args"].items() if vars(args).get(k) != v}
    if changed:
        raise SystemExit(f"{state_path} is from a run with other settings (saved, now): {changed}")
    head.load_state_dict(state["head"]); head_sampling.load_state_dict(state["head_sampling"])
    optimizer.load_state_dict(state["optimizer"])
    if args.output_scale:              # a state from before Dec 8 has no factor in its state_dicts
        for copy_ in (head, head_sampling):
            copy_.output_scale.copy_(output_scale_tensor(args.output_scale, device))
    first_iteration = state["iteration"]
    np.random.set_state(state["rng_numpy"]); torch.set_rng_state(state["rng_torch"])
    if device == "cuda":
        torch.cuda.set_rng_state(state["rng_cuda"])
    print(f"resumed after {first_iteration} iterations", flush=True)
# Keep only the log rows of the iterations that are in the saved state.
old_rows = [line for line in open(log_path) if json.loads(line)["iteration"] < first_iteration] if os.path.exists(log_path) else []
with open(log_path, "w") as f:
    f.writelines(old_rows)
log_file = open(log_path, "a")


def save_atomic(content, path):
    """Write to a temporary file first, so a job stopped during the write leaves the old file intact."""
    torch.save(content, path + ".tmp")
    os.replace(path + ".tmp", path)


t0 = time.time()
for iteration in range(first_iteration, args.iters):
    # 1-2. One start state, a group of rollouts from it with the sampling head.
    if args.fixed_starts:
        wall_temp, start = fixed_starts[iteration % len(fixed_starts)]
    else:
        wall_temp = int(np.random.choice(train_walls))
        start = int(np.random.randint(START_FRAME, len(start_frames[wall_temp]) - rollout_frames - FRAMES))
    metadata = load_metadata(wall_temp, args.data)
    frames = torch.from_numpy(start_frames[wall_temp][start:start + FRAMES].astype(np.float32)).to(device)
    frames = frames[None].expand(args.group, -1, -1, -1, -1).contiguous()
    fluid = fluid_params(metadata).to(device).expand(args.group, -1)
    walls = torch.full((args.group,), float(wall_temp), device=device)
    try:
        rollouts = run_rollout(backbone, head_sampling, normalizer, frames, fluid, walls, metadata, args.bundles,
                               bundles_to_keep=args.keep)
    except FloatingPointError as error:
        print(f"iteration {iteration}: {error}; skipped", flush=True)
        continue

    # 3. Score each rollout.
    reference = references[wall_temp]
    statistics = [rollout_statistics(rollouts["heat_flux"][g], rollouts["vapor_128"][g], reference["quiet_threshold"])
                  for g in range(args.group)]
    distances = [distances_to_reference(s, reference["statistics"]) for s in statistics]
    rewards = np.array([compute_reward(args.reward, d, reference["noise_scales"], args.term_cap) for d in distances])

    if args.easy:
        rewards = rollouts["sample_square"].astype(float) if args.easy == "amplitude" else np.array([s["vapor_fraction"] for s in statistics])

    # 4. Weights from the rewards, relative to the group.
    clean = rewards
    if args.easy_reliability:          # noise sd so that (variance between rollouts) / (variance with noise) = the given reliability
        rewards = rewards + np.random.normal(0, rewards.std(ddof=1) * np.sqrt((1 - args.easy_reliability) / args.easy_reliability), len(rewards))
    used = np.random.permutation(rewards) if args.shuffle_rewards else rewards
    advantage = (used - used.mean()) / (used.std() + (1e-12 if args.easy else 1e-8))
    weights = np.clip(0.5 + 0.25 * advantage, 0.0, 1.0)

    # 5. DiffusionNFT update. kept_steps holds one (noise, sample, condition) triple per kept step, each for the whole
    # group, so the weights repeat once per kept step.
    noise = torch.cat([step[0] for step in rollouts["kept_steps"]])
    samples = torch.cat([step[1] for step in rollouts["kept_steps"]])
    conditions = torch.cat([step[2] for step in rollouts["kept_steps"]])
    sample_weights = np.tile(weights, len(rollouts["kept_steps"]))
    if args.local_credit:
        # Step k makes frames 5k ... 5k+4. Its score: how close the count in the next N frames is to the simulation's mean count.
        target, window = reference["statistics"]["rising_rate"] * args.local_credit / 100, args.local_credit
        first = FRAMES * np.array(rollouts["kept_at"])
        score = np.array([[-abs(((s["rising_frames"] >= f) & (s["rising_frames"] < f + window)).sum() - target) for s in statistics] for f in first])
        whole = first + window <= rollout_frames                     # steps near the end have no full window: neutral weight
        advantage = np.where(whole[:, None], (score - score[whole].mean()) / (score[whole].std() + 1e-8), 0.0)
        sample_weights = np.clip(0.5 + 0.25 * advantage, 0.0, 1.0).reshape(-1)     # (kept steps, group), the order of torch.cat
    sample_weights = torch.from_numpy(sample_weights).float()
    head.train()
    losses = []
    for _ in range(args.epochs):
        for batch in torch.randperm(len(noise)).split(args.batch):
            z0, z1 = noise[batch].to(device).float(), samples[batch].to(device).float()
            condition, weight = conditions[batch].to(device).float(), sample_weights[batch].to(device)
            tau = torch.rand(len(batch), device=device)
            z_tau = (1 - tau.view(-1, 1, 1, 1)) * z0 + tau.view(-1, 1, 1, 1) * z1
            target = z1 - z0
            velocity = head(z_tau, tau, condition)
            with torch.no_grad():
                velocity_sampling = head_sampling(z_tau, tau, condition)
                velocity_pretrained = head_pretrained(z_tau, tau, condition)
            positive = (1 - args.beta) * velocity_sampling + args.beta * velocity
            negative = (1 + args.beta) * velocity_sampling - args.beta * velocity
            loss_positive = (positive - target).pow(2).mean(dim=(1, 2, 3))
            loss_negative = (negative - target).pow(2).mean(dim=(1, 2, 3))
            loss_align = (weight * loss_positive + (1 - weight) * loss_negative).mean() / args.beta
            loss = (loss_align
                    + args.lambda_sup * flow_matching_loss(head, *supervised_batch(args.batch))
                    + args.lambda_ref * (velocity - velocity_pretrained).pow(2).mean())
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); optimizer.step()
            losses.append(loss.item())

    # 6. The sampling head follows the trained head.
    with torch.no_grad():
        for p_sampling, p_trained in zip(head_sampling.parameters(), head.parameters()):
            p_sampling.mul_(args.ema).add_((1 - args.ema) * p_trained)

    row = {"iteration": iteration, "twall": wall_temp, "start_frame": start,
           "reward_mean": float(clean.mean()), "reward_std": float(rewards.std()), "loss": float(np.mean(losses)),
           "departure_rate_rollouts": float(np.mean([s["departure_rate"] for s in statistics])),
           "departure_rate_simulation": reference["statistics"]["departure_rate"],
           "rising_rate_rollouts": float(np.mean([s["rising_rate"] for s in statistics])),
           "rising_rate_simulation": reference["statistics"]["rising_rate"], "rewards": rewards.tolist(),
           "sample_square": float(rollouts["sample_square"].mean()), "vapor_fraction": float(np.mean([s["vapor_fraction"] for s in statistics])), "time_s": round(time.time() - t0)}
    for term in REWARD_TERMS["R4"]:
        row[f"distance_{term}"] = float(np.mean([d[term] for d in distances]))
    log_file.write(json.dumps(row) + "\n"); log_file.flush()
    print(json.dumps(row), flush=True)
    if (iteration + 1) % 10 == 0 or iteration + 1 == args.iters:
        save_atomic({"head": head.state_dict(), "width": pretrained["width"], "scales": pretrained["scales"],
                     "twalls": train_walls, "iteration": iteration + 1, "args": vars(args),
                     "output_scale": args.output_scale}, f"{run_dir}/head.pt")
    save_atomic({"head": head.state_dict(), "head_sampling": head_sampling.state_dict(), "optimizer": optimizer.state_dict(),
                 "iteration": iteration + 1, "args": vars(args), "rng_numpy": np.random.get_state(),
                 "rng_torch": torch.get_rng_state(),
                 "rng_cuda": torch.cuda.get_rng_state() if device == "cuda" else None}, state_path)
print("done", run_dir)
