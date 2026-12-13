# Pushforward fine-tune of the Bubbleformer-S backbone (future_work/05_pushforward_plan.md; future_work/plans/EXPERIMENT_PLAN.md, Block 3P).
#   python scripts/pushforward_v2.py train --arm A0|A1 --seed 0 --out <dir>      GPU. Arm A0: one forecast from a true state (the original training). A1: the same target frames, but for a share of the samples
#                                                   (0 to 50% over the first quarter of the run) the model first runs 1 or 2 forecasts by itself, without gradient, from a true state 5 or 10 frames earlier.
#                                                   Writes <out>/state.pt every --save-every steps (a stopped run continues from it) and <out>/weights.pt at the end.
#   python scripts/pushforward_v2.py check --out <dir>    GPU, before the pilot: speed and memory with every sample unrolled twice; then 200 steps in one go against 100 + a fresh start + 100: the weights must be identical.
#   python scripts/pushforward_v2.py starts --out <root>  CPU: <root>/starts_dev.npz, 24 starts for each development Twall, not used by any earlier start file
#   python scripts/pushforward_v2.py onestep --weights <file or S> --out <file.json>     GPU: the training loss of one forecast from true states on the development Twall, fixed windows
# Fine-tuning reads Twall 90, 98, 106 only; development is 94, 102, 110. Any other Twall (97 and 107 above all) is refused.
# Samples and all randomness (drop path) are a function of (seed, step), so a resumed run repeats the uninterrupted one, and A0 and A1 get the same Twall and target frames in the same order.
import argparse, functools, json, os, shutil, tempfile, threading, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np, torch
import bubbleformer_io as bio

TRAIN, DEV, UNSEEN, FRAMES, FIRST = (90, 98, 106), (94, 102, 110), (85, 117), 5, 100      # frames before 100 are not used, as in the original training
p = argparse.ArgumentParser()
p.add_argument("mode", choices=["train", "check", "starts", "onestep"]); p.add_argument("--unseen", action="store_true", help="starts: Twall 85 and 117 (final check only, 40 starts each, starts_unseen.npz) instead of the development Twall"); p.add_argument("--arm", choices=["A0", "A1"]); p.add_argument("--seed", type=int, default=0); p.add_argument("--out", required=True)
p.add_argument("--data", default="/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D"); p.add_argument("--ckpt", default="/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt"); p.add_argument("--weights", default="S")
p.add_argument("--steps", type=int, default=4000); p.add_argument("--batch", type=int, default=8); p.add_argument("--micro", type=int, default=4, help="samples per backward pass; gradients are averaged over the batch")
p.add_argument("--lr", type=float, default=1e-5); p.add_argument("--lr-min", type=float, default=1e-6); p.add_argument("--warmup", type=int, default=200); p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--unroll", type=int, default=2, help="A1: most forecasts without gradient"); p.add_argument("--share", type=float, default=0.5, help="A1: final share of unrolled samples"); p.add_argument("--save-every", type=int, default=200)
p.add_argument("--starts", default="/pub/ynagaraj/pushforward/starts_dev.npz", help="onestep: the development starts"); p.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"), help="fast local disk for the training state"); p.add_argument("--check-steps", type=int, default=200); p.add_argument("--used-starts", nargs="*", default=["/pub/ynagaraj/fork_rl/starts_train.npz"])
args = p.parse_args(); assert args.mode != "train" or args.arm, "train needs --arm"; device = "cuda" if torch.cuda.is_available() else "cpu"


def load_fields(walls, ram):
    out = {}
    for t in walls:
        assert t in TRAIN + DEV or (args.mode == "starts" and args.unseen and t in UNSEEN), f"Twall {t} is not training or development data"
        out[t] = np.load(f"{args.data}/Twall_{t}_fields512.npy", mmap_mode=None if ram else "r")
    return out


@functools.lru_cache(maxsize=None)
def fluid_of(t):
    with open(f"{args.data}/Twall_{t}.json") as f: return bio.fluid_params(json.load(f))              # read once: the shared disk of HPC3 made this the slowest part of a step


def fluid(walls): return torch.cat([fluid_of(t) for t in walls]).to(device)


def build(weights="S"):
    """Bubbleformer-S from the public checkpoint, or with fine-tuned weights, and its field shift and scale."""
    model, shift, scale = bio.load_model(args.ckpt, device)
    if weights != "S": model.load_state_dict(torch.load(weights, map_location=device, weights_only=True)["model"])
    s = lambda d: torch.tensor([d[k] for k in bio.FIELDS], device=device).view(1, 1, 4, 1, 1); return model, s(shift), s(scale)


def loss_per_sample(prediction, target):
    """Bubbleformer's LpLoss: relative L2 norm per field and frame, mean over frames, summed over fields. Returns (B,)."""
    d, n = (prediction - target).flatten(-2).norm(dim=-1), target.flatten(-2).norm(dim=-1); return (d / n).mean(1).sum(-1)


class Lion:
    """Lion (Chen et al. 2023) as in lion-pytorch: p <- p (1 - lr wd) - lr sign(b1 m + (1 - b1) g), m <- b2 m + (1 - b2) g."""

    def __init__(self, parameters, wd, betas=(0.9, 0.99)): self.p, self.wd, self.b = list(parameters), wd, betas; self.m = [torch.zeros_like(q) for q in self.p]

    @torch.no_grad()
    def step(self, lr):
        for q, m in zip(self.p, self.m):
            if q.grad is None: continue
            q.mul_(1 - lr * self.wd).add_(torch.sign(m * self.b[0] + q.grad * (1 - self.b[0])), alpha=-lr); m.mul_(self.b[1]).add_(q.grad, alpha=1 - self.b[1]); q.grad = None


def rate(step, steps):
    """Learning rate of step 0, 1, ...: linear warm-up, then cosine to lr_min."""
    if step < args.warmup: return args.lr * (step + 1) / args.warmup
    return args.lr_min + (args.lr - args.lr_min) * 0.5 * (1 + np.cos(np.pi * (step - args.warmup) / max(steps - 1 - args.warmup, 1)))


def plan(arm, seed, step, steps, lengths, force=False):
    """The batch of one step: (Twall, first target frame, forecasts without gradient). Twall and frame do not depend on the arm."""
    rng = np.random.default_rng([20261213, seed, step]); walls = sorted(lengths); out = []
    share = 1.0 if force else args.share * min(1.0, step / (steps / 4)) if arm == "A1" else 0.0
    for _ in range(args.batch):
        t = walls[rng.integers(len(walls))]; first = int(rng.integers(FIRST + FRAMES * (args.unroll + 1), lengths[t] - FRAMES + 1)); u, k = rng.random(), int(rng.integers(1, args.unroll + 1))
        out.append((t, first, (args.unroll if force else k) if u < share else 0))
    return out


def window(data, t, first): return torch.from_numpy(np.asarray(data[t][first:first + FRAMES], dtype=np.float32))


def train_step(model, shift, scale, optimizer, data, jobs, step, seed, lr):
    """One optimizer step. Returns the mean loss."""
    forward = lambda x, f: model((x - shift) / scale, f) * scale + shift; x = torch.stack([window(data, t, first - FRAMES * (k + 1)) for t, first, k in jobs]).to(device); y = torch.stack([window(data, t, first) for t, first, _ in jobs]).to(device)
    f = fluid([t for t, *_ in jobs]); ahead = torch.tensor([k for *_, k in jobs]); model.eval()
    with torch.no_grad():
        for i in range(int(ahead.max())):                                                                                              # the model's own forecasts, no gradient, no drop path
            for ids in torch.nonzero(ahead > i).flatten().split(args.micro): x[ids] = forward(x[ids], f[ids])
    if not torch.isfinite(x).all(): raise FloatingPointError(f"step {step}: own forecast is not finite")
    model.train(); torch.manual_seed(10 ** 6 * (seed + 1) + step); total = 0.0
    for ids in torch.arange(len(jobs)).split(args.micro):
        loss = loss_per_sample(forward(x[ids], f[ids]), y[ids]).sum() / len(jobs); loss.backward(); total += float(loss.detach())
    if not np.isfinite(total): raise FloatingPointError(f"step {step}: loss is not finite")
    optimizer.step(lr); return total


def save(path, content): os.makedirs(os.path.dirname(path), exist_ok=True); torch.save(content, path + ".tmp"); os.replace(path + ".tmp", path)


class Saver:
    """Saves the training state without waiting for a slow shared disk: written to the node's own disk, then copied to its place by a thread. While one copy is still running, the next state is skipped."""

    def __init__(self, path): self.path, self.thread = path, None; self.local = os.path.join(tempfile.mkdtemp(dir=args.scratch), "state.pt"); os.makedirs(os.path.dirname(path), exist_ok=True)

    def copy(self): shutil.copyfile(self.local, self.path + ".tmp"); os.replace(self.path + ".tmp", self.path)

    def __call__(self, content, wait=False):
        if self.thread and self.thread.is_alive():
            if not wait: print("previous state still being copied, this one skipped", flush=True); return
            self.thread.join()
        torch.save(content, self.local); self.thread = threading.Thread(target=self.copy); self.thread.start()
        if wait: self.thread.join(); shutil.rmtree(os.path.dirname(self.local), ignore_errors=True)


def run(arm, seed, steps, out, data, stop=None, force=False):
    """Train from the last saved state (or the public checkpoint) to `stop` (default: the end). Returns the model."""
    config = dict(arm=arm, seed=seed, steps=steps, batch=args.batch, micro=args.micro, lr=args.lr, lr_min=args.lr_min, warmup=args.warmup, wd=args.wd, unroll=args.unroll, share=args.share, walls=list(TRAIN))
    model, shift, scale = build(); optimizer = Lion(model.parameters(), args.wd); begin, log, path = 0, [], f"{out}/state.pt"
    if os.path.exists(path):
        s = torch.load(path, map_location=device, weights_only=True); assert s["config"] == config, f"{path} belongs to another run: {s['config']}"
        model.load_state_dict(s["model"]); [a.copy_(b) for a, b in zip(optimizer.m, s["momentum"])]; begin, log = s["step"], s["log"]; print("continues at step", begin, flush=True)
    stop, lengths, t0 = min(stop or steps, steps), {t: len(a) for t, a in data.items()}, time.time()
    saver, spent = Saver(path), 0.0; keep = lambda n: saver(dict(model=model.state_dict(), momentum=optimizer.m, step=n, log=log, config=config), wait=n == stop)
    for step in range(begin, stop):
        jobs = plan(arm, seed, step, steps, lengths, force); log.append([step, train_step(model, shift, scale, optimizer, data, jobs, step, seed, rate(step, steps)), float(np.mean([k > 0 for *_, k in jobs]))])
        if (step + 1) % args.save_every == 0 or step + 1 == stop:
            s0 = time.time(); keep(step + 1); spent += time.time() - s0; recent = np.mean([l[1] for l in log[-args.save_every:]]); print(f"{arm} seed {seed} step {step + 1}/{steps} loss {recent:.5f} unrolled {np.mean([l[2] for l in log[-args.save_every:]]):.2f} {(time.time() - t0) / (step + 1 - begin):.2f} s/step, saving {spent:.0f} s in all", flush=True)
    if stop == steps: save(f"{out}/weights.pt", dict(model=model.state_dict(), config=config)); json.dump(log, open(f"{out}/log.json", "w"))
    return model


def dev_windows():
    """Fixed development windows for the one-step loss: the 72 development starts and 2 later times each, (Twall, first target frame)."""
    z = np.load(args.starts); return [(int(t), int(f) + FRAMES + 100 * j) for t, f in zip(z["twall"], z["first"]) for j in range(3)]


if args.mode == "starts":
    walls, per, name = (UNSEEN, 40, "starts_unseen") if args.unseen else (DEV, 24, "starts_dev"); data, taken, rng, rows = load_fields(walls, False), set(), np.random.default_rng(20261213), []
    for f in args.used_starts: z = np.load(f); taken |= set(zip(z["twall"].tolist(), z["first"].tolist()))
    for t in walls:
        edges = np.linspace(FIRST, len(data[t]) - 200 - FRAMES - 40, per + 1).astype(int)                       # one start in each of 24 equal parts; the simulation must reach 200 + 40 frames past it
        for a, b in zip(edges, edges[1:]): rows.append((t, int(rng.choice([i for i in range(a, b) if (t, i) not in taken]))))
    os.makedirs(args.out, exist_ok=True); np.savez(f"{args.out}/{name}.npz", frames=np.stack([np.asarray(data[t][f:f + FRAMES]) for t, f in rows]), twall=[t for t, _ in rows], first=[f for _, f in rows]); print(len(rows), "starts", rows[:3])

elif args.mode == "onestep":
    data = load_fields(DEV, False); model, shift, scale = build(args.weights); model.eval(); jobs, losses = dev_windows(), []
    with torch.no_grad():
        for i in range(0, len(jobs), args.micro):
            part = jobs[i:i + args.micro]; x = torch.stack([window(data, t, f - FRAMES) for t, f in part]).to(device); y = torch.stack([window(data, t, f) for t, f in part]).to(device)
            losses += loss_per_sample(model((x - shift) / scale, fluid([t for t, _ in part])) * scale + shift, y).tolist()
    json.dump({"weights": args.weights, "windows": jobs, "loss": losses, "mean": float(np.mean(losses))}, open(args.out, "w")); print("one-step loss on development Twall:", float(np.mean(losses)), "windows", len(jobs))

else:
    torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.benchmark = False; data = load_fields(TRAIN, True); print("training data in memory:", {t: a.shape for t, a in data.items()}, flush=True)
    if args.mode == "train": run(args.arm, args.seed, args.steps, args.out, data)
    else:
        n = args.check_steps; full, parts = f"{args.out}/full", f"{args.out}/parts"; [shutil.rmtree(d, ignore_errors=True) for d in (full, parts)]
        if device == "cuda": torch.cuda.reset_peak_memory_stats()
        a = {k: v.detach().cpu().clone() for k, v in run("A1", 99, n, full, data, force=True).state_dict().items()}; peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0.0
        run("A1", 99, n, parts, data, stop=n // 2, force=True); b = run("A1", 99, n, parts, data, force=True).state_dict(); worst = max(float((a[k].float() - v.detach().cpu().float()).abs().max()) for k, v in b.items())
        print(f"CHECK peak memory {peak:.1f} GB, largest weight difference after a stop and restart {worst:.3g}:", "OK" if worst == 0 else "NOT IDENTICAL"); assert worst == 0
