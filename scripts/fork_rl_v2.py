# Fork RL: paired common-noise forks from saved parent states. GPU for the real run; tests/test_fork_rl.py runs every mode on a CPU with a fake backbone.
#   python scripts/fork_rl_v2.py starts                                  CPU, HPC3: cut the few true start frames out of the 4-16 GB files -> <root>/starts_{train,eval}.npz
#   python scripts/fork_rl_v2.py reference --split train|eval            CPU, HPC3: simulation curves per stratum -> <root>/reference_<split>.npz. eval = LOCKED data, only its curves are written, nothing is printed
#   python scripts/fork_rl_v2.py farm --split train|eval --seed 0        parent states: static tuned rollouts from true starts, saved after 100, 150 and 200 frames
#   python scripts/fork_rl_v2.py preflight --seed 0                      speed of serial paired forks, and: does the gain change the fate? (training parents only)
#   python scripts/fork_rl_v2.py train --arm rl|sham|contextual --seed 0
#   python scripts/fork_rl_v2.py eval --arm rl|sham|contextual|static --seed 0      one sampled path per bubble of the locked schedule; writes raw fates, prints no score
# One path can carry several forks: target bubbles at least 24 columns apart have separate patches, actions and fates. The actions of the other patches are independent of this one's, so they add noise, not bias.
# Matched arms: for one seed, every arm sees the same parents, bubbles and noise, in the same order. Head: pretrained head of the same seed, frozen, with the tuned output_scale.
import argparse, json, os, time
import numpy as np, torch
import lifecycle as lc
from bubbleformer_io import fluid_params, read_frames
from flow_matching_head import average_to_128, load_head, output_scale_tensor, sample_residual
from gain_policy import AMPLITUDES, ANCHOR, DECISIONS, EDGE, FRAMES, GAINS, HALF_WIDTH, GainPolicy, Learner, band_noise, features, gain_field
import posttrain_common as pc

TRAIN, EVAL, START = (90, 94, 98, 102, 106, 110), (97, 107), 100
SNAPSHOTS, BUNDLES = (20, 30, 40), 7                   # parents after 100, 150, 200 frames; a fork is 7 bundles: 30 frames and the 3 for the confirmation
p = argparse.ArgumentParser()
p.add_argument("mode", choices=["starts", "reference", "farm", "preflight", "train", "eval"])
p.add_argument("--root", default="/pub/ynagaraj/fork_rl"); p.add_argument("--data", default=pc.DATA); p.add_argument("--heads", default="/pub/ynagaraj/bubble_posttrain")
p.add_argument("--ckpt", default="/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt"); p.add_argument("--frozen", default="results/fork_rl/frozen.json")
p.add_argument("--split", choices=["train", "eval"], default="train"); p.add_argument("--arm", choices=["rl", "sham", "contextual", "static"], default="rl"); p.add_argument("--seed", type=int, default=0)
p.add_argument("--scale", type=float, nargs=4, default=None, help="tuned output_scale (scripts/tuned_factors.py)")
p.add_argument("--train-starts", type=int, default=8, help="true starts per training Twall"); p.add_argument("--eval-starts", type=int, default=40, help="per evaluation Twall")
p.add_argument("--forks", type=int, default=4800, help="target bubbles with a pair of paths, per arm and seed"); p.add_argument("--update", type=int, default=8, help="parent states per policy update (about 2 forks each)"); p.add_argument("--batch", type=int, default=8, help="paths on the GPU at the same time")
p.add_argument("--action", choices=["gain", "noise"], default="gain", help="noise = the pivot of the plan: the action is the size of added band-limited noise in the patch; use another --root for it")
p.add_argument("--credit-scale-updates", type=int, default=10, help="updates whose credit spread sets the scale (Learner); 0 = average over all updates. Locked run: 10")
p.add_argument("--credit-scale-floor", type=float, default=0.0, help="lower bound on the credit scale (Learner). Locked run: 0")
p.add_argument("--bubbles", type=int, default=2400, help="locked schedule: wall bubbles per arm and seed"); p.add_argument("--probe", type=int, default=240, help="preflight: bubbles for the action check")
args = p.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
walls = TRAIN if args.split == "train" and args.mode != "eval" else EVAL
split = "eval" if args.mode == "eval" else args.split
frozen = json.load(open(args.frozen)); EDGES = np.array(frozen["size_edges"])
assert frozen["horizon"] == lc.H == DECISIONS * FRAMES and frozen["confirm"] == lc.CONFIRM
size_class = lambda size: int(np.searchsorted(EDGES, size, side="right"))


def save(path, writer):
    """Write to a temporary file first, so a stopped job leaves the old file."""
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + ".tmp"
    with open(tmp, "wb") as f: writer(f)
    os.replace(tmp, path)


class World:
    """Frozen backbone + frozen head + gain near one bubble."""

    def __init__(self):
        self.backbone = pc.Backbone(args.ckpt, device)
        self.head, self.norm = load_head(f"{args.heads}/head_pretrained_s{args.seed}.pt", device, None)
        assert args.scale, "--scale is required: the static arm is the tuned noise size"
        self.head.output_scale.copy_(output_scale_tensor(args.scale, device))
        self.meta = {t: pc.load_metadata(t, args.data) for t in TRAIN + EVAL}; self.columns = pc.heater_columns(self.meta[TRAIN[0]]).to(device)

    @torch.no_grad()
    def step(self, frames, twall, noise, gain=None, extra=None):
        fluid = torch.cat([fluid_params(self.meta[int(t)]) for t in twall]).to(device); wall = torch.tensor([float(t) for t in twall], device=device)
        prediction = self.backbone(frames, fluid)
        condition = self.norm.build_condition(average_to_128(prediction), average_to_128(frames[:, -1]), wall)
        residual = self.norm.to_physical_residual(sample_residual(self.head, condition, noise=noise)[1])
        if gain is not None: residual = residual * gain
        if extra is not None: residual = residual + extra
        out = prediction + torch.nn.functional.interpolate(residual.flatten(0, 1), scale_factor=4, mode="bilinear", align_corners=False).view_as(prediction)
        if not torch.isfinite(out).all(): raise FloatingPointError("rollout is not finite")
        return out

    def observe(self, frames, twall):
        coarse = average_to_128(frames); vapor = average_to_128((frames[:, :, 0] > 0).float()) > 0.5
        wall = torch.tensor([self.meta[int(t)]["heater"]["wallTemp"] for t in twall], device=device).view(-1, 1, 1)
        return vapor.cpu().numpy(), pc.wall_heat_flux(coarse[:, :, 0, 0, self.columns], coarse[:, :, 1, 0, self.columns], wall).cpu().numpy()

    def paths(self, jobs, policy, kind, actions_rng, forced=None):
        """jobs: list of (frames, Twall, [(column, size), ...], noise seed). kind: rl, contextual or static. Returns one list per job with one dict per target bubble."""
        out = []
        for i in range(0, len(jobs), args.batch):
            part = jobs[i:i + args.batch]
            frames = torch.stack([torch.from_numpy(np.asarray(j[0], dtype=np.float32)) for j in part]).to(device); twall = [j[1] for j in part]
            owner = torch.tensor([b for b, j in enumerate(part) for _ in j[2]], device=device); targets = [c for j in part for c in j[2]]; n = len(targets)
            column = torch.tensor([c for c, _ in targets], device=device, dtype=torch.float32); size = torch.tensor([s for _, s in targets], device=device); wall = torch.tensor([float(t) for t in twall], device=device)[owner]
            seeds = sorted({j[3] for j in part}); gens = {s: torch.Generator(device=device).manual_seed(s) for s in seeds}
            vapor, flux = self.observe(frames, twall); vapor, flux, X, A = [vapor[:, -1:]], [], [], []
            for k in range(BUNDLES):
                draws = {s: torch.randn(1, 20, 128, 128, device=device, generator=gens[s]) for s in seeds}
                a = torch.full((n,), ANCHOR)
                if k < DECISIONS:
                    x = features(average_to_128(frames[:, -1])[owner], self.norm, column, size, wall, k).cpu(); X.append(x)
                    if forced is not None: a = torch.full((n,), forced)
                    elif kind == "rl" or (kind == "contextual" and k == 0):
                        with torch.no_grad(): a = torch.multinomial(policy(x).exp(), 1, generator=actions_rng)[:, 0]
                    A.append(a)
                levels = torch.tensor(GAINS if args.action == "gain" else AMPLITUDES)[a].to(device) + (args.action == "noise"); each = gain_field(levels, column); gain = torch.ones(len(part), 1, 1, 128, 128, device=device)
                for q, b in enumerate(owner.tolist()): gain[b] *= each[q]                     # the patches of one path do not overlap
                extra = None
                if args.action == "noise":                                                  # gain - 1 is now the amplitude inside the patches; one noise field per bundle, shared by the pair
                    white = {s: torch.randn(1, 1, 4, 128, 128, device=device, generator=gens[s]) for s in seeds}; size_of = self.norm.residual_std * self.head.output_scale.view(1, FRAMES, 4, 1, 1)
                    extra, gain = (gain - 1) * band_noise(torch.cat([white[j[3]] for j in part])) * size_of, None
                frames = self.step(frames, twall, torch.cat([draws[j[3]] for j in part]), gain, extra)
                v, q = self.observe(frames, twall); vapor.append(v); flux.append(q)
            vapor, flux, X, A = np.concatenate(vapor, 1), np.concatenate(flux, 1), torch.stack(X, 1), torch.stack(A, 1)
            labels = [lc.Labels(v) for v in vapor]; out += [[] for _ in part]
            for q, b in enumerate(owner.tolist()):
                # The target is bound by identity, not by the nearest column: the same blob (column and size) that farm found in this saved state, before any action.
                found = [w for w in lc.wall_bubbles(labels[b][0]) if abs(w[2] - targets[q][0]) < 1e-3 and w[1] == targets[q][1]]
                if len(found) != 1: raise RuntimeError(f"target bubble at column {targets[q][0]:.2f} (size {targets[q][1]}) not found exactly once in its parent state: {len(found)}")
                target = found[0]
                fate, when, ambiguous = lc.follow(labels[b], 0, target[0]); decisions = torch.arange(DECISIONS)
                live = (decisions * FRAMES < when).float() * (1.0 if kind == "rl" else (decisions == 0).float())
                out[i + b].append({"fate": fate, "when": when, "ambiguous": ambiguous, "x": X[q], "a": A[q], "live": live, "flux": flux[b, :lc.H], "vapor": vapor[b, 1:lc.H + 1].mean(axis=(1, 2)),
                            "rising": len(pc.crossing_frames(vapor[b, :lc.H + 1])[8])})
        return out


def states(split):
    """Every (parent file, Twall, its wall bubbles) of the farmed parents of this seed."""
    index = json.load(open(f"{args.root}/parents_{split}_s{args.seed}/index.json")); return [(q["file"], q["twall"], q["bubbles"]) for q in index if q["bubbles"]]


def choose(found, rng):
    """Random target bubbles whose patches do not touch, so that each wall bubble gets its turn over the draws."""
    taken = []
    for i in rng.permutation(len(found)):
        if all(abs(found[i][0] - c) >= 2 * (HALF_WIDTH + EDGE) for c, _ in taken): taken.append(tuple(found[i]))
    return taken


class Parents:
    def __init__(self, split): self.dir, self.cache = f"{args.root}/parents_{split}_s{args.seed}", {}
    def __getitem__(self, name):
        if name not in self.cache:
            if len(self.cache) > 64: self.cache.clear()
            self.cache[name] = np.load(f"{self.dir}/{name}")
        return self.cache[name]


if args.mode == "starts":
    for split, walls, count in (("train", TRAIN, args.train_starts), ("eval", EVAL, args.eval_starts)):
        rng = np.random.default_rng(20261208 + (split == "eval")); frames, twall, first = [], [], []
        for t in walls:
            local = f"{args.data}/Twall_{t}_fields512.npy"; source = np.load(local, mmap_mode="r") if os.path.exists(local) else None
            for s in np.sort(rng.choice(np.arange(START, 1960), count, replace=False)):
                frames.append(np.asarray(source[s:s + FRAMES], dtype=np.float16) if source is not None else read_frames(args.data, f"Twall_{t}", int(s), int(s) + FRAMES).numpy().astype(np.float16)); twall.append(t); first.append(s)
        save(f"{args.root}/starts_{split}.npz", lambda f: np.savez(f, frames=np.stack(frames), twall=twall, first=first)); print(split, len(frames), "starts")

elif args.mode == "reference":
    curves, weight, flux, vapor, rate = {}, {}, {}, {}, {}
    for t in walls:
        ref = pc.reference_statistics(t, 1000, args.data) if split == "train" else pc.reference_statistics(t, 1895, args.data, 1)
        rows = lc.table(ref["vapor_128"])
        for k in range(3):
            part = [r[3:] for r in rows if size_class(r[2]) == k]; curves[f"{t}_{k}"] = lc.incidence(part); weight[f"{t}_{k}"] = len(part)
        flux[f"flux_{t}"] = ref["heat_flux"]; vapor[f"vapor_{t}"] = ref["vapor_128"].mean(); rate[f"rate_{t}"] = ref["statistics"]["rising_rate"]
    save(f"{args.root}/reference_{split}.npz", lambda f: np.savez(f, **{f"F_{k}": v for k, v in curves.items()}, **{f"n_{k}": v for k, v in weight.items()}, **flux, **vapor, **rate)); print("written", split)

elif args.mode == "farm":
    world, z, folder = World(), np.load(f"{args.root}/starts_{split}.npz"), f"{args.root}/parents_{split}_s{args.seed}"
    index = json.load(open(f"{folder}/index.json")) if os.path.exists(f"{folder}/index.json") else []
    frames_all, twall_all = z["frames"], z["twall"]; done = {q["start"] for q in index}; os.makedirs(folder, exist_ok=True)
    for i in range(0, len(twall_all), args.batch):
        ids = list(range(i, min(i + args.batch, len(twall_all))))
        if set(ids) <= done: continue
        index = [q for q in index if q["start"] not in ids]; frames = torch.from_numpy(frames_all[ids].astype(np.float32)).to(device); twall = twall_all[ids].tolist()
        gen = torch.Generator(device=device).manual_seed(10 ** 7 * (1 + (split == "eval")) + 1000 * args.seed + i)
        for k in range(1, max(SNAPSHOTS) + 1):
            frames = world.step(frames, twall, torch.randn(len(ids), 20, 128, 128, device=device, generator=gen))
            if k in SNAPSHOTS:
                vapor = world.observe(frames.half().float(), twall)[0]                   # the state as it is saved, so that paths() finds the same blobs
                for b, q in enumerate(ids):
                    found = [(c, s) for _, s, c in lc.wall_bubbles(lc.Labels(vapor[b, -1:])[0]) if 22 <= c < 106]; name = f"{q:04d}_{k:02d}.npy"
                    save(f"{folder}/{name}", lambda f: np.save(f, frames[b].half().cpu().numpy())); index.append({"file": name, "start": q, "twall": int(twall[b]), "bubbles": [[float(c), int(s)] for c, s in found]})
        save(f"{folder}/index.json", lambda f: f.write(json.dumps(index).encode()))
    print(split, "parents:", len(index), "wall bubbles:", sum(len(q["bubbles"]) for q in index))

elif args.mode in ("preflight", "train"):
    world, pool, parents = World(), states("train"), Parents("train"); ref = np.load(f"{args.root}/reference_train.npz")
    order = np.random.default_rng([args.seed, 1])                                     # the same for all arms
    job = lambda q, noise, targets: (parents[q[0]], q[1], targets, noise)
    if args.mode == "preflight":
        policy, gen, batch = GainPolicy(), torch.Generator().manual_seed(0), args.batch; args.batch = 2; t0 = None
        for i in range(23):                                                           # serial paired forks: 2 paths on the GPU; the first 3 are warm-up
            if i == 3: t0 = time.time()
            q = pool[order.integers(len(pool))]; r = sum(world.paths([job(q, i, choose(q[2], order))] * 2, policy, "rl", gen), [])
            save(f"{args.root}/preflight/fork.pt", lambda f: torch.save([(x["x"], x["a"], x["live"], x["fate"], x["when"]) for x in r], f))
        serial = 20 * 2 * lc.H / (time.time() - t0); args.batch = batch
        picks, n = [], 0
        for q in (pool[i] for i in order.permutation(len(pool))):
            if n < args.probe: picks.append((q, choose(q[2], order))); n += len(picks[-1][1])
        t0 = time.time()
        runs = {g: sum(world.paths([job(q, 10 ** 5 + i, c) for i, (q, c) in enumerate(picks)], None, "static", None, forced=g), []) for g in range(len(GAINS))}; batched = len(GAINS) * len(picks) * lc.H / (time.time() - t0)
        rise = {g: np.array([r["fate"] == "rise" for r in runs[g]], float) for g in runs}; report = {"frames_per_s_serial_pair": serial, f"frames_per_s_batch_{batch}": batched, "bubbles": n, "bubbles_per_path": n / len(picks), "action": args.action, "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu", "gains": {}}
        for g in runs:
            d = rise[g] - rise[ANCHOR]; half = 1.96 * d.std(ddof=1) / len(d) ** 0.5
            report["gains"][(GAINS if args.action == "gain" else AMPLITUDES)[g]] = {"F30": rise[g].mean(), "change": d.mean(), "low": d.mean() - half, "high": d.mean() + half, "fate_changed": float(np.mean([a["fate"] != b["fate"] for a, b in zip(runs[g], runs[ANCHOR])])), "uncertain": float(np.mean([r["ambiguous"] == 2 for r in runs[g]]))}
        others = [v for g, v in report["gains"].items() if g != (GAINS if args.action == "gain" else AMPLITUDES)[ANCHOR]]
        # 4 gains are compared with gain 1, so the interval is 98.75% (Bonferroni): 2.50 / 1.96 times wider than the 95% half width.
        # Speed gate (code review, Dec 8): the plan's serial rule (2.0 frames/s for one pair) AND the batched speed that training really needs: all training frames of 6 seeds x 3 arms in 33 GPU-hours,
        # with the plan's 0.7 safety factor. Training frames: forks / (forks per path) x 2 paths x 35 frames.
        per_path = n / len(picks); needed = 6 * 3 * args.forks / per_path * 2 * BUNDLES * FRAMES / (33 * 3600) / 0.7
        report.update({"frames_per_s_needed_batched": needed, "training_hours_at_measured_speed": 6 * 3 * args.forks / per_path * 2 * BUNDLES * FRAMES / batched / 3600})
        report["action_gate"] = any(v["fate_changed"] >= 0.15 and abs(v["change"]) > 2.50 / 1.96 * (v["high"] - v["change"]) for v in others); report["speed_gate"] = serial >= 2.0 and batched >= needed
        save(f"{args.root}/preflight/report_s{args.seed}.json", lambda f: f.write(json.dumps(report, indent=1, default=float).encode())); print(json.dumps(report, indent=1, default=float))
    else:
        assert args.arm != "static"
        run = f"{args.root}/runs/{args.arm}_s{args.seed}"; torch.manual_seed(args.seed); tuned = np.array(frozen["F_tuned"]).reshape(3, 3, -1).mean(axis=0)
        target = {(t, k): ref[f"F_{t}_{k}"] for t in TRAIN for k in range(3)}; learner = Learner(args.arm, target, {s: tuned[s[1]] for s in target},
                                                                                             scale_updates=args.credit_scale_updates or None, scale_floor=args.credit_scale_floor)
        config, log, forks, gen = {k: v for k, v in vars(args).items() if k not in ("batch", "root", "data", "heads", "ckpt")}, [], 0, torch.Generator().manual_seed(1000 + args.seed)
        if os.path.exists(f"{run}/state.pt"):
            old = torch.load(f"{run}/state.pt", weights_only=False); assert old["config"] == config, "the saved run has other settings"
            learner.load(old["learner"]); log, forks = old["log"], old["forks"]; gen.set_state(old["gen"]); print("resumed after", learner.updates, "updates", flush=True)
        while forks < args.forks:
            u = learner.updates; pick = np.random.default_rng([args.seed, 2, u]); t0 = time.time(); chosen = []             # the same parents, bubbles and noise for every arm
            for i, q in enumerate(pool[k] for k in pick.integers(len(pool), size=args.update)): chosen.append(job(q, 10 ** 8 * (args.seed + 1) + 1000 * u + i, choose(q[2], pick)))
            res = world.paths([c for c in chosen for _ in range(2)], learner.policy, "contextual" if args.arm == "contextual" else "rl", gen)
            pairs = [(x, y) for i in range(len(chosen)) for x, y in zip(res[2 * i], res[2 * i + 1])]; strata = [(c[1], size_class(s)) for c in chosen for _, s in c[2]]
            R, entropy = learner.update(strata, [[r["when"] if r["fate"] == "rise" else None for r in q] for q in pairs], *(torch.stack([torch.stack([x[key], y[key]]) for x, y in pairs]) for key in ("x", "a", "live")), pick)
            every = [r for q in pairs for r in q]; forks += len(pairs)
            log.append({"update": u, "forks": forks, "rise": float(np.mean([r["fate"] == "rise" for r in every])), "uncertain": float(np.mean([r["ambiguous"] == 2 for r in every])), "pairs_with_different_credit": float(np.mean(R[:, 0] != R[:, 1])),
                        "entropy": entropy, "mean_level": float(torch.tensor(GAINS if args.action == "gain" else AMPLITUDES)[torch.stack([r["a"] for r in every])].mean()), "seconds": time.time() - t0})
            save(f"{run}/state.pt", lambda f: torch.save({"config": config, "learner": learner.state(), "log": log, "forks": forks, "gen": gen.get_state()}, f)); print(json.dumps(log[-1]), flush=True)
        save(f"{run}/policy.pt", lambda f: torch.save({"policy": learner.average.state_dict(), "arm": args.arm, "seed": args.seed, "forks": forks, "log": log}, f)); print("done", run)

else:
    world, pool, parents = World(), states("eval"), Parents("eval"); policy = None
    if args.arm != "static":
        policy = GainPolicy(); policy.load_state_dict(torch.load(f"{args.root}/runs/{args.arm}_s{args.seed}/policy.pt", weights_only=False)["policy"])
    rng = np.random.default_rng(777); schedule, n = [], 0                             # the same states, bubbles and noise for every arm of one seed
    while n < args.bubbles:
        for q in rng.permutation(len(pool)):
            if n < args.bubbles: schedule.append((int(q), choose(pool[q][2], rng), 10 ** 9 + len(schedule))); n += len(schedule[-1][1])
    out = f"{args.root}/eval/{args.arm}_s{args.seed}.pt"; old = torch.load(out, weights_only=False) if os.path.exists(out) else {"paths": 0, "rows": []}
    rows, kind = old["rows"], {"static": "static", "contextual": "contextual"}.get(args.arm, "rl")
    for i in range(old["paths"], len(schedule), 32):
        part = schedule[i:i + 32]; gen = torch.Generator().manual_seed(10 ** 6 + 10 ** 5 * args.seed + i)
        for (q, targets, noise), found in zip(part, world.paths([(parents[pool[q][0]], pool[q][1], c, z) for q, c, z in part], policy, kind, gen)):
            for (column, size), r in zip(targets, found):
                rows.append({"path": noise, "parent": pool[q][0], "twall": pool[q][1], "column": column, "size": size, **{k: r[k] for k in ("fate", "when", "ambiguous", "flux", "vapor", "rising")}, "actions": r["a"].tolist()})
        save(out, lambda f: torch.save({"paths": i + len(part), "rows": rows, "arm": args.arm, "seed": args.seed}, f))
    print("evaluated", args.arm, args.seed, len(rows), "bubbles (no score printed)")
