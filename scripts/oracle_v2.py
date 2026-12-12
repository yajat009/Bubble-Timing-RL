# Oracle tests T-A and T-B (future_work/01, "Three cheap oracle tests"; plan step 2): does the model fail to complete pinch-off, or fail to lift a bubble that has detached?
#   python scripts/oracle_v2.py catalog                CPU: simulation departures at Twall 97 and 107 (512 files -> 128 x 128 vapor mask): every wall bubble the tracker sees rise,
#                                                       with its detachment frame (first frame its blob no longer touches row 0) -> <root>/oracle/catalog.json
#   python scripts/oracle_v2.py run --seed 0           GPU: for each catalogued departure (at most --per-wall per Twall, fixed random choice):
#                                                       T-A: the simulation's 5 frames ending j = 1..5 frames BEFORE detachment (j cycles over events), static fork 35 frames
#                                                       T-B: the 5 frames ending j = 1..3 frames AFTER detachment, static fork 35 frames
#                                                       and the simulation's own continuation of the same windows. Raw vapor masks kept.
#   python scripts/oracle_v2.py summary                CPU: per Twall and test: pinch within 10 frames (T-A), locked rise within 30 (T-A and T-B), climb of 1 l_c within 30 (T-B), rise speed over 10 frames and
#                                                       fall-back to the wall within 10 frames (T-B), for model forks (pooled seeds) vs simulation, 95% bootstrap over events
# Static arm and noise formula as scripts/start_state_v2.py. Reads no locked Fork RL output; writes only <root>/oracle/.
import argparse, glob, json, os
import numpy as np, torch
from scipy import ndimage
import lifecycle as lc
from bubbleformer_io import fluid_params
from flow_matching_head import average_to_128, load_head, output_scale_tensor, sample_residual
import posttrain_common as pc

EVAL, FORK_BUNDLES, FRAMES, PINCH, LIFT = (97, 107), 7, 5, 10, 10
KEEP = {"dfun": (1., 0., 0., 0.), "tv": (0., 1., 1., 1.)}               # --arm: fields (dfun, temperature, velx, vely) that get the head's residual
p = argparse.ArgumentParser()
p.add_argument("mode", choices=["catalog", "run", "summary"])
p.add_argument("--root", default="/pub/ynagaraj/fork_rl"); p.add_argument("--data", default=pc.DATA); p.add_argument("--heads", default="/pub/ynagaraj/bubble_posttrain")
p.add_argument("--ckpt", default="/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt")
p.add_argument("--seed", type=int, default=0); p.add_argument("--batch", type=int, default=8); p.add_argument("--per-wall", type=int, default=150)
p.add_argument("--scale", type=float, nargs=4, default=None, help="tuned output_scale (scripts/tuned_factors.py)")
p.add_argument("--arm", choices=["noise", "zero", "backbone", "dfun", "tv"], default="noise", help="run: noise = head with random noise (the locked static arm); zero = head integrated from z = 0, no randomness (not its mean); backbone = no head at all; dfun / tv = the noisy head's residual on the signed distance only / on temperature and velocity only")
args = p.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
OUT = f"{args.root}/oracle"; NEED = FRAMES + FORK_BUNDLES * FRAMES


def fields(t):
    return np.load(f"{args.data}/Twall_{t}_fields512.npy", mmap_mode="r")


def vapor128(frames):
    """(B, T, 4, 512, 512) -> bool (B, T, 128, 128), as fork_rl_v2.World.observe."""
    return (average_to_128((frames[:, :, 0] > 0).float()) > 0.5).cpu().numpy()


def sim_vapor(t, chunk=200):
    f = fields(t); out = []
    for s in range(0, len(f), chunk):
        out.append(vapor128(torch.from_numpy(np.asarray(f[s:s + chunk], dtype=np.float32))[None])[0])
    return np.concatenate(out)


def track(labels, t0, b, steps):
    """Follow blob b of frame t0 by largest overlap for `steps` frames. Returns the per-frame (on wall?, center row, size) list; stops early if it vanishes."""
    current, out = b, []
    for k in range(1, steps + 1):
        before = labels[t0 + k - 1][0]; now, sizes, rows, _, wall = labels[t0 + k]
        hit = np.bincount(now[before == current], minlength=len(sizes)); hit[0] = 0
        if hit.sum() == 0:
            hit = np.bincount(now[ndimage.binary_dilation(before == current)], minlength=len(sizes)); hit[0] = 0
        if hit.sum() == 0 or sizes[hit.argmax()] < 4: break
        current = hit.argmax(); out.append((current in wall, float(rows[current]), int(sizes[current])))
    return out


def pick(frame, column, on_wall):
    """The blob of one Labels frame nearest to `column` that is (on_wall=True) a wall bubble, or (False) off the wall: its label, or None."""
    labels, sizes, rows, cols, wall = frame
    cand = [b for b in range(1, len(sizes)) if sizes[b] >= 4 and ((b in wall) == on_wall) and abs(cols[b] - column) <= 6]
    if not on_wall: return min(cand, key=lambda b: rows[b]) if cand else None                     # T-B: the just-detached bubble is the lowest off-wall one, not an older bubble higher in the plume
    return min(cand, key=lambda b: abs(cols[b] - column)) if cand else None


def score(vapor, column, test):
    """Fate of the target in one (36, 128, 128) mask (frame 0 = last frame of the start window)."""
    labels = lc.Labels(vapor); b = pick(labels[0], column, test == "A")
    if b is None: return None
    path = track(labels, 0, b, 35); fate = lc.follow(labels, 0, b, strict=True)
    off = [k + 1 for k, (w, _, _) in enumerate(path) if not w]
    r = {"rise30": fate[0] == "rise", "fate": fate[0], "size0": int(labels[0][1][b])}
    if test == "A": r["pinch10"] = bool(off) and off[0] <= PINCH
    else:
        rows = [float(labels[0][2][b])] + [q[1] for q in path[:LIFT]]
        r["speed"] = (rows[-1] - rows[0]) / max(len(rows) - 1, 1)                            # coarse rows per frame (8 rows = 1 l_c, frame = 0.1 t_c)
        r["fallback10"] = any(w for w, _, _ in path[:LIFT])
        r["climb30"] = any((not w) and q - rows[0] >= 8 for w, q, _ in path[:lc.H])             # its center climbs 1 l_c above where it started, off the wall (rise30 can be true at once: centers may already sit at row 8)
    return r


if args.mode == "catalog":
    os.makedirs(OUT, exist_ok=True); cat = []
    for t in EVAL:
        v = sim_vapor(t); labels = lc.Labels(v); n = len(v)
        for t0 in range(100, n - 45, 5):
            for b, size, col in lc.wall_bubbles(labels[t0]):
                if not 22 <= col < 106: continue
                fate = lc.follow(labels, t0, b, strict=True)
                if fate[0] != "rise": continue
                path = track(labels, t0, b, min(fate[1] + lc.H, n - 1 - t0)); off = [k + 1 for k, (w, _, _) in enumerate(path) if not w]   # tall bubbles can reach row 8 before they detach
                if off: cat.append({"twall": t, "detach": t0 + off[0], "column": col, "size": size, "t0": t0})
            for old in [k for k in labels.cache if k < t0]: del labels.cache[old]
        print(t, "departures seen:", sum(c["twall"] == t for c in cat), flush=True)
    kept = []                                                                                       # the same departure is seen from several t0, and its column drifts: keep the sighting nearest detachment
    for c in sorted(cat, key=lambda c: (c["twall"], c["detach"], -c["t0"])):
        if not any(k["twall"] == c["twall"] and k["detach"] == c["detach"] and abs(k["column"] - c["column"]) <= 6 for k in kept): kept.append(c)
    cat = sorted(kept, key=lambda c: (c["twall"], c["detach"]))
    json.dump(cat, open(f"{OUT}/catalog.json", "w"), indent=0); print("catalog:", len(cat), "departures")

elif args.mode == "run":
    cat = json.load(open(f"{OUT}/catalog.json")); rng = np.random.default_rng(20261211); events = []
    for t in EVAL:
        mine = [c for c in cat if c["twall"] == t]; events += [mine[i] for i in sorted(rng.choice(len(mine), min(args.per_wall, len(mine)), replace=False))]
    jobs = []                                                                                           # (event id, test, j, window end)
    for e, c in enumerate(events):
        jobs.append((e, "A", 1 + e % 5, c["detach"] - (1 + e % 5))); jobs.append((e, "B", 1 + e % 3, c["detach"] - 1 + (1 + e % 3)))
    backbone = pc.Backbone(args.ckpt, device); head, norm = load_head(f"{args.heads}/head_pretrained_s{args.seed}.pt", device, None)
    assert args.scale, "--scale is required"; head.output_scale.copy_(output_scale_tensor(args.scale, device))
    meta = {t: pc.load_metadata(t, args.data) for t in EVAL}; data = {t: fields(t) for t in EVAL}
    path = f"{OUT}/raw_{'' if args.arm == 'noise' else args.arm + '_'}s{args.seed}.pt"; old = torch.load(path, weights_only=False) if os.path.exists(path) else {"done": 0, "rows": []}; rows = old["rows"]
    for i in range(old["done"], len(jobs), args.batch):
        part = [q for q in jobs[i:i + args.batch] if q[3] - FRAMES + 1 >= 0 and q[3] + NEED - FRAMES < len(data[events[q[0]]["twall"]])]
        if part:
            win = [np.asarray(data[events[e]["twall"]][end - FRAMES + 1:end + 1 + FORK_BUNDLES * FRAMES], dtype=np.float32) for e, _, _, end in part]
            twall = [events[e]["twall"] for e, *_ in part]; frames = torch.from_numpy(np.stack([w[:FRAMES] for w in win])).to(device)
            gens = [torch.Generator(device=device).manual_seed(2 * 10 ** 9 + 10 ** 6 * args.seed + 10 * e + (test == "B")) for e, test, _, _ in part]
            fluid = torch.cat([fluid_params(meta[t]) for t in twall]).to(device); wall = torch.tensor([float(t) for t in twall], device=device)
            model = [vapor128(frames.half().float()[:, -1:])]
            with torch.no_grad():
                for _ in range(FORK_BUNDLES):
                    pred = backbone(frames, fluid)
                    if args.arm == "backbone":
                        frames = pred
                        if not torch.isfinite(frames).all(): print("non-finite batch skipped at job", i, flush=True); model = None; break
                        model.append(vapor128(frames)); continue
                    cond = norm.build_condition(average_to_128(pred), average_to_128(frames[:, -1]), wall)
                    noise = torch.cat([torch.randn(1, 20, 128, 128, device=device, generator=g) for g in gens])
                    res = norm.to_physical_residual(sample_residual(head, cond, noise=torch.zeros_like(noise) if args.arm == "zero" else noise)[1])
                    if args.arm in KEEP: res = res * torch.tensor(KEEP[args.arm], device=device).view(1, 1, 4, 1, 1)
                    frames = pred + torch.nn.functional.interpolate(res.flatten(0, 1), scale_factor=4, mode="bilinear", align_corners=False).view_as(pred)
                    if not torch.isfinite(frames).all(): print("non-finite batch skipped at job", i, flush=True); model = None; break
                    model.append(vapor128(frames))
            if model is not None:
                model = np.concatenate(model, 1); sim = vapor128(torch.from_numpy(np.stack([w[FRAMES - 1:] for w in win])))
                for b, (e, test, j, end) in enumerate(part):
                    c = events[e]
                    rows.append({"event": e, "twall": c["twall"], "test": test, "j": j, "column": c["column"], "size": c["size"],
                                 "model": score(model[b], c["column"], test), "sim": score(sim[b], c["column"], test), "vapor": np.packbits(model[b])})
        tmp = path + ".tmp"; torch.save({"done": i + args.batch, "rows": rows, "seed": args.seed, "events": events}, tmp); os.replace(tmp, path)
    print("jobs:", len(jobs), "scored rows:", len(rows), flush=True)

else:
    runs = [torch.load(f, weights_only=False) for f in sorted(glob.glob(f"{OUT}/raw_s*.pt"))]; rng = np.random.default_rng(0); summary = {}
    for t in EVAL:
        for test, keys in (("A", ("pinch10", "rise30")), ("B", ("rise30", "climb30", "fallback10", "speed"))):
            for source in ("sim", "model"):
                per = {}
                for k, run in enumerate(runs):
                    for r in run["rows"]:
                        if r["twall"] == t and r["test"] == test and r[source] is not None and (source == "model" or k == 0):
                            per.setdefault(r["event"], []).append(r[source])
                missing = sum(1 for run in runs[:1] for r in run["rows"] if r["twall"] == t and r["test"] == test and r[source] is None)
                for key in keys:
                    g = [np.array([float(x[key]) for x in v]) for v in per.values()]
                    if not g: continue
                    m = np.concatenate(g).mean(); boot = [np.concatenate([g[i] for i in rng.integers(len(g), size=len(g))]).mean() for _ in range(1000)]
                    summary[f"T-{test}/{t}/{source}/{key}"] = {"value": m, "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5), "events": len(g), "target_not_found": missing}
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    for k, v in summary.items(): print(f"{k:34s} {v['value']:.3f} [{v['low']:.3f}, {v['high']:.3f}]  events={v['events']}  not found={v['target_not_found']}")
