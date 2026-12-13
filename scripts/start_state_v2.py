# Start-state test (step 2 of future_work/README.md): is the rise deficit already there one forecast from a TRUE simulation state, or only from the model's own states?
#   python scripts/start_state_v2.py run --seed 0        GPU: for every locked evaluation start (starts_eval.npz, Twall 97 and 107) and snapshot 100/150/200 frames:
#                                                         - "model": the static tuned rollout from the true start, as in fork_rl_v2.py farm (same noise formula), forked for 35 frames
#                                                         - "true":  the simulation's own 5 frames at the same time, forked for 35 frames with the SAME fork noise
#                                                         - "sim":   the simulation's own next 35 frames (no model)
#                                                         All wall bubbles over the heater in the fork's first frame are followed (lifecycle.follow), strict=False and strict=True.
#                                                         Raw 128 x 128 vapor masks of every fork are saved (packed bits), so the scoring can be redone after the tracker check.
#   python scripts/start_state_v2.py summary             CPU: F(30) per Twall x size class for sim / true / model, with 95% bootstrap intervals over starts -> <root>/start_state/summary.json
# Nothing here reads or writes the locked Fork RL files: it reads starts_eval.npz, frozen.json (size edges) and the heads, and writes only to <root>/start_state/.
# Static arm = frozen Bubbleformer-S + frozen pretrained head of the seed + tuned output_scale, no gain (the locked "static" arm).
import argparse, glob, json, os, urllib.request
import numpy as np, torch
import lifecycle as lc
from bubbleformer_io import HF, fluid_params, read_frames
from flow_matching_head import average_to_128, load_head, output_scale_tensor, sample_residual
import posttrain_common as pc

TRAIN, DEV = (90, 94, 98, 102, 106, 110), (94, 102, 110)
UNSEEN = (85, 117)                                      # final check of Block 3P only
EVAL, SNAPSHOTS, FORK_BUNDLES, FRAMES = (97, 107), (20, 30, 40), 7, 5      # same constants as fork_rl_v2.py
KEEP = {"dfun": (1., 0., 0., 0.), "tv": (0., 1., 1., 1.)}               # --arm: fields (dfun, temperature, velx, vely) that get the head's residual
TAPER = 4                                              # --arm gate: the signed-distance residual is 0 below coarse row gate-row - TAPER, full from gate-row + TAPER, linear between (8 rows = 1 l_c, row 0 = wall)
p = argparse.ArgumentParser()
p.add_argument("mode", choices=["run", "summary"])
p.add_argument("--root", default="/pub/ynagaraj/fork_rl"); p.add_argument("--data", default=pc.DATA); p.add_argument("--heads", default="/pub/ynagaraj/bubble_posttrain")
p.add_argument("--ckpt", default="/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt"); p.add_argument("--frozen", default="results/fork_rl/frozen.json")
p.add_argument("--seed", type=int, default=0); p.add_argument("--batch", type=int, default=8, help="8 = the batch of the locked farm, so the model parents use the same noise")
p.add_argument("--scale", type=float, nargs=4, default=None, help="tuned output_scale (scripts/tuned_factors.py)")
p.add_argument("--limit", type=int, default=0, help="only the first N starts (smoke test)")
p.add_argument("--arm", choices=["noise", "zero", "backbone", "dfun", "tv", "gate"], default="noise", help="noise = head with random noise (the locked static arm); zero = head integrated from z = 0 (not its mean); backbone = no head; dfun / tv = the noisy head's residual on the signed distance only / on temperature and velocity only; gate = the full residual, but on the signed distance only above --gate-row. Parents and forks both use it")
p.add_argument("--gate-row", type=int, default=0, help="--arm gate: center of the gate in coarse rows; picked on training Twall only (CLAUDE.md rule 2)")
p.add_argument("--split", choices=["eval", "train", "dev", "unseen"], default="eval", help="train = starts_train.npz, the six training Twall, output in <root>/start_state_train; dev = starts_dev.npz (pushforward_v2.py starts), Twall 94, 102, 110; unseen = starts_unseen.npz, Twall 85 and 117")
p.add_argument("--weights", default=None, help="fine-tuned backbone weights (pushforward_v2.py); only with --arm backbone, because the head belongs to the public checkpoint")
args = p.parse_args(); WALLS = {"eval": EVAL, "train": TRAIN, "dev": DEV, "unseen": UNSEEN}[args.split]; assert args.weights is None or args.arm == "backbone", "--weights needs --arm backbone"; assert (args.arm == "gate") == (args.gate_row > 0), "--arm gate needs --gate-row"
device = "cuda" if torch.cuda.is_available() else "cpu"
OUT = f"{args.root}/start_state" + ("" if args.split == "eval" else f"_{args.split}")
EDGES = np.array(json.load(open(args.frozen))["size_edges"]); size_class = lambda size: int(np.searchsorted(EDGES, size, side="right"))


def metadata(t):
    path = f"{args.data}/Twall_{t}.json"
    if not os.path.exists(path):
        os.makedirs(args.data, exist_ok=True); urllib.request.urlretrieve(f"{HF}/Twall_{t}.json", path)
    return pc.load_metadata(t, args.data)


class World:
    """The static arm of fork_rl_v2.World: backbone + head + tuned noise size, no gain."""

    def __init__(self):
        self.backbone = pc.Backbone(args.ckpt, device)
        if args.weights: self.backbone.model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True)["model"]); self.backbone.model.eval()
        self.head, self.norm = load_head(f"{args.heads}/head_pretrained_s{args.seed}.pt", device, None)
        assert args.scale, "--scale is required: the static arm is the tuned noise size"
        self.head.output_scale.copy_(output_scale_tensor(args.scale, device))
        self.meta = {t: metadata(t) for t in WALLS}; self.columns = pc.heater_columns(self.meta[WALLS[0]]).to(device)

    @torch.no_grad()
    def step(self, frames, twall, noise):
        fluid = torch.cat([fluid_params(self.meta[int(t)]) for t in twall]).to(device); wall = torch.tensor([float(t) for t in twall], device=device)
        prediction = self.backbone(frames, fluid)
        if args.arm == "backbone":
            if not torch.isfinite(prediction).all(): raise FloatingPointError("rollout is not finite")
            return prediction
        if args.arm == "zero": noise = torch.zeros_like(noise)
        condition = self.norm.build_condition(average_to_128(prediction), average_to_128(frames[:, -1]), wall)
        residual = self.norm.to_physical_residual(sample_residual(self.head, condition, noise=noise)[1])
        if args.arm in KEEP: residual = residual * torch.tensor(KEEP[args.arm], device=residual.device).view(1, 1, 4, 1, 1)
        if args.arm == "gate":
            weight = torch.ones_like(residual); rows = torch.arange(residual.shape[-2], device=residual.device, dtype=residual.dtype)
            weight[:, :, 0] = ((rows - args.gate_row + TAPER) / (2 * TAPER)).clamp(0, 1).view(-1, 1); residual = residual * weight
        out = prediction + torch.nn.functional.interpolate(residual.flatten(0, 1), scale_factor=4, mode="bilinear", align_corners=False).view_as(prediction)
        if not torch.isfinite(out).all(): raise FloatingPointError("rollout is not finite")
        return out


def vapor128(frames):
    """(B, T, 4, 512, 512) -> bool (B, T, 128, 128), as fork_rl_v2.World.observe."""
    return (average_to_128((frames[:, :, 0] > 0).float()) > 0.5).cpu().numpy()


def heat_flux(frames, twall, world):
    """Wall heat-flux proxy of the post-training scores (posttrain_common.wall_heat_flux), per frame: (B, T)."""
    coarse = average_to_128(frames); wall = torch.tensor([world.meta[int(t)]["heater"]["wallTemp"] for t in twall], device=frames.device).view(-1, 1, 1)
    return pc.wall_heat_flux(coarse[:, :, 0, 0, world.columns], coarse[:, :, 1, 0, world.columns], wall).cpu().numpy()


def fates(vapor):
    """All wall bubbles over the heater in frame 0 of one (36, 128, 128) mask, followed with the locked and the strict rule."""
    labels, rows = lc.Labels(vapor), []
    for b, size, col in lc.wall_bubbles(labels[0]):
        if 22 <= col < 106:
            rows.append({"column": col, "size": size, "loose": lc.follow(labels, 0, b), "strict": lc.follow(labels, 0, b, strict=True)})
    return rows


def true_window(t, first, n):
    """Simulation frames first ... first+n-1, (n, 4, 512, 512) float32: from the local 512 file if present, else streamed from Hugging Face."""
    local = f"{args.data}/Twall_{t}_fields512.npy"
    if os.path.exists(local): return torch.from_numpy(np.asarray(np.load(local, mmap_mode="r")[first:first + n], dtype=np.float32))
    return read_frames(args.data, f"Twall_{t}", first, first + n)


def fork(world, states, twall, seeds):
    """35-frame static forks from (B, 5, 4, 512, 512) states; fork i uses noise seed seeds[i]. Returns bool (B, 36, 128, 128) and the heat flux (B, 36): the state's last frame, then 35 frames."""
    gens = [torch.Generator(device=device).manual_seed(int(s)) for s in seeds]; frames = states; first = frames.half().float()[:, -1:]; out, flux = [vapor128(first)], [heat_flux(first, twall, world)]
    for _ in range(FORK_BUNDLES):
        noise = torch.cat([torch.randn(1, 20, 128, 128, device=device, generator=g) for g in gens])
        frames = world.step(frames, twall, noise); out.append(vapor128(frames)); flux.append(heat_flux(frames, twall, world))
    return np.concatenate(out, 1), np.concatenate(flux, 1)


if args.mode == "run":
    world, z = World(), np.load(f"{args.root}/starts_{args.split}.npz"); os.makedirs(OUT, exist_ok=True)
    frames_all, twall_all, first_all = z["frames"], z["twall"], z["first"]; n = args.limit or len(twall_all)
    path = f"{OUT}/raw_{'' if args.arm == 'noise' else args.arm + (str(args.gate_row) if args.gate_row else '') + '_'}s{args.seed}.pt"; old = torch.load(path, weights_only=False) if os.path.exists(path) else {"done": [], "rows": []}
    rows, done, failed = old["rows"], set(old["done"]), old.get("failed", [])
    for i in range(0, n, args.batch):
        ids = list(range(i, min(i + args.batch, n)))
        if set(ids) <= done: continue
        rows = [r for r in rows if r["start"] not in ids]; batch_rows = []
        try:
            twall = twall_all[ids].tolist()
            frames = torch.from_numpy(frames_all[ids].astype(np.float32)).to(device)
            gen = torch.Generator(device=device).manual_seed(10 ** 7 * 2 + 1000 * args.seed + i)              # = fork_rl_v2.py farm, split eval
            for k in range(1, max(SNAPSHOTS) + 1):
                frames = world.step(frames, twall, torch.randn(len(ids), 20, 128, 128, device=device, generator=gen))
                if k not in SNAPSHOTS: continue
                need = FRAMES + FORK_BUNDLES * FRAMES
                sim = [true_window(int(twall_all[q]), int(first_all[q]) + FRAMES * k, need) for q in ids]
                keep = [b for b in range(len(ids)) if len(sim[b]) == need]                                     # the simulation file must reach 35 frames past the state; else skip this pair entirely
                if len(keep) < len(ids): print(f"snapshot {k}: {len(ids) - len(keep)} start(s) skipped, simulation ends too early", flush=True)
                if not keep: continue
                seeds = [10 ** 9 + 10 ** 6 * args.seed + 100 * ids[b] + k for b in keep]                       # the same fork noise for the model and the true state
                model_state = frames[keep].half().float()                                                      # the parent as farm saves it
                true_state = torch.stack([sim[b][:FRAMES] for b in keep]).to(device); twk = [twall[b] for b in keep]
                sim_frames = torch.stack([sim[b][FRAMES - 1:] for b in keep]).to(device)
                masks = {"model": fork(world, model_state, twk, seeds), "true": fork(world, true_state, twk, seeds),
                         "sim": (vapor128(sim_frames), heat_flux(sim_frames, twk, world))}
                for j, b in enumerate(keep):
                    q = ids[b]
                    for source, (m, flux) in masks.items():
                        batch_rows.append({"start": q, "twall": int(twall_all[q]), "snapshot": k, "source": source, "bubbles": fates(m[j]), "vapor": np.packbits(m[j]), "flux": flux[j].astype(np.float32)})
        except FloatingPointError as e:                                                                   # one non-finite rollout must not stop the paid run; the batch is recorded as failed
            print(f"starts {ids[0]}-{ids[-1]} FAILED ({e}); skipped", flush=True); batch_rows = []; failed.extend(ids)
        rows += batch_rows
        done |= set(ids)
        tmp = path + ".tmp"; torch.save({"done": sorted(done), "failed": failed, "rows": rows, "seed": args.seed, "scale": args.scale}, tmp); os.replace(tmp, path)
        print(f"starts {ids[0]}-{ids[-1]} done", flush=True)
    print("failed starts:", failed); print("forks:", len(rows), "wall bubbles:", sum(len(r["bubbles"]) for r in rows))

else:
    runs = [torch.load(f, weights_only=False) for f in sorted(glob.glob(f"{OUT}/raw_s*.pt"))]; rng = np.random.default_rng(0); summary = {}
    for rule in ("loose", "strict"):
        for t in WALLS:
            for c in range(3):
                for source in ("sim", "true", "model"):
                    per_start = {}                                                                          # start -> list of rose-within-30 flags (pooled over seeds and snapshots)
                    for run in (runs[:1] if source == "sim" else runs):                              # the sim rows are identical in every seed file
                        for r in run["rows"]:
                            if r["twall"] == t and r["source"] == source:
                                per_start.setdefault(r["start"], []).extend(f[rule][0] == "rise" for f in r["bubbles"] if size_class(f["size"]) == c)
                    groups = [np.array(v, float) for v in per_start.values() if v]
                    if not groups: continue
                    F = np.concatenate(groups).mean(); boot = [np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))]).mean() for _ in range(1000)]
                    summary[f"{rule}/{t}/{['small', 'medium', 'large'][c]}/{source}"] = {"F30": F, "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5), "bubbles": int(sum(len(g) for g in groups)), "starts": len(groups)}
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    for key, v in summary.items(): print(f"{key:32s} F30 {v['F30']:.3f} [{v['low']:.3f}, {v['high']:.3f}]  n={v['bubbles']}")
