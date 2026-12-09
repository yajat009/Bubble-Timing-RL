# Runs every mode of scripts/fork_rl_v2.py on a CPU with a fake backbone and tiny settings (about 2 minutes): python tests/test_fork_rl.py
# Fake world: 3 wall bubbles per start. The residual heats the fluid in proportion to the gain, the heat decays, and a bubble rises while it is hot: gain 1 keeps it on the wall, a high gain lifts it.
# Checks: the pair shares its noise; gain 1 equals the static path; a stopped run continues to the same policy; arms see the same forks; evaluation writes fates for the same bubbles.
import json, os, runpy, shutil, sys, tempfile
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{ROOT}/scripts"); os.chdir(ROOT)
import posttrain_common as pc, flow_matching_head as fm, bubbleformer_io as io, lifecycle as lc
torch.set_num_threads(6); D = tempfile.mkdtemp(); yy, xx = np.mgrid[:512, :512]


class Fake:                                             # moves each bubble up once the lift left by the residual near it is large enough
    def __init__(self, *a, **k): pass
    def __call__(self, frames, fluid):
        last = frames[:, -1]; up = torch.roll(last, 8, dims=-2); up[..., :8, :] = -1
        lifted = (torch.nn.functional.avg_pool2d(last[:, 1:2], 65, 1, 32) > 0.028).float(); new = lifted * up + (1 - lifted) * last
        new[:, 1] = 0.5 * last[:, 1]; return new[:, None].expand(-1, 5, -1, -1, -1).clone()


def residual(head, condition, steps=8, noise=None):    # heat (field 1) builds up with |noise|: the gain scales it
    r = torch.zeros_like(noise).view(len(noise), 5, 4, 128, 128); r[:, :, 1] = 0.02 * noise.view_as(r)[:, :, 1].abs(); return noise, r.flatten(1, 2)


def start(rng):
    d = np.full((512, 512), -1.0)
    for x in (130, 250, 370): d[(xx - x - rng.integers(-10, 10)) ** 2 + (yy - 8) ** 2 <= rng.integers(14, 30) ** 2] = 1.0
    f = np.zeros((4, 512, 512)); f[0] = d; return np.repeat(f[None], 5, 0)


pc.Backbone, fm.sample_residual = Fake, residual
io.read_frames = None; meta = dict(heater=dict(xMin=-5.25, xMax=5.25, wallTemp=97.0, nucWaitTime=1), x_min=-8, x_max=8, inv_reynolds=1, cpgas=1, mugas=1, rhogas=1, thcogas=1, stefan=1, prandtl=1)
for t in (90, 94, 98, 102, 106, 110, 97, 107): json.dump(meta, open(f"{D}/Twall_{t}.json", "w"))
torch.save({"head": fm.ResidualHead(8).state_dict(), "width": 8, "scales": dict(field_mean=[0.] * 4, field_std=[1.] * 4, residual_std=[1.] * 4, twall_mean=100., twall_std=7.)}, f"{D}/head_pretrained_s0.pt")
rng = np.random.default_rng(0); F = np.linspace(0.02, 0.6, 30)
for split, walls in (("train", (90, 94, 98, 102, 106, 110)), ("eval", (97, 107))):
    np.savez(f"{D}/starts_{split}.npz", frames=np.stack([start(rng) for _ in walls]).astype(np.float16), twall=walls, first=[100] * len(walls))
    np.savez(f"{D}/reference_{split}.npz", **{f"F_{t}_{k}": F for t in walls for k in range(3)})
json.dump({"size_edges": [21, 36], "horizon": 30, "confirm": 3, "F_tuned": np.tile(F / 2, (9, 1)).tolist()}, open(f"{D}/frozen.json", "w"))
real = os.replace


def run(*argv, stop=None):
    n = [0]
    def counted(a, b):
        real(a, b); n[0] += b.endswith("state.pt")
        if stop and n[0] == stop: raise KeyboardInterrupt
    os.replace = counted; sys.argv = ["x", *argv, "--root", D, "--data", D, "--heads", D, "--frozen", f"{D}/frozen.json", "--scale", "1", "1", "1", "1", "--forks", "12", "--update", "3", "--batch", "4", "--bubbles", "8", "--probe", "6"]
    try: return runpy.run_path(f"{ROOT}/scripts/fork_rl_v2.py", run_name="__main__")
    except KeyboardInterrupt: print("   (stopped on purpose)")
    finally: os.replace = real


import contextlib, io as _io
for s in ("train", "eval"): run("farm", "--split", s)
with contextlib.redirect_stdout(_io.StringIO()) as text: ns = run("preflight")
report = json.load(open(f"{D}/preflight/report_s0.json")); print("preflight:", {k: round(v["F30"], 2) for k, v in report["gains"].items()}, "action gate", report["action_gate"], f"{report['frames_per_s_serial_pair']:.1f} fr/s (fake)")
world, pool = ns["world"], ns["pool"]; q = pool[0]; target = [tuple(q[2][0])]; job = (ns["parents"][q[0]], q[1], target, 7); ns["args"].batch = 4
a, b, c = (w[0] for w in world.paths([job, job, (*job[:3], 8)], None, "static", None)); d = world.paths([job], None, "static", None, forced=2)[0][0]
assert np.array_equal(a["flux"], b["flux"]) and torch.equal(a["x"], b["x"]) and torch.equal(a["x"], d["x"]) and np.array_equal(a["flux"], d["flux"]) and not torch.equal(a["x"], c["x"]); print("same noise -> same path; gain 1 = static; other noise -> other path: ok")
pol0 = ns["GainPolicy"](); p1, p2 = (world.paths([job], pol0, "rl", torch.Generator().manual_seed(5))[0][0] for _ in range(2))
assert torch.equal(p1["a"], p2["a"]) and np.array_equal(p1["flux"], p2["flux"]) and p1["fate"] == p2["fate"]; print("fixed seed: same actions -> same trace: ok")
ctx = world.paths([job] * 4, pol0, "contextual", torch.Generator().manual_seed(6))
assert all((r[0]["a"][1:] == 2).all() and r[0]["live"][1:].sum() == 0 for r in ctx); print("contextual acts at the first decision only, and only it gets credit: ok")
try: world.paths([(job[0], job[1], [(job[2][0][0] + 3, job[2][0][1])], 7)], None, "static", None); raise SystemExit("a wrong target was accepted")
except RuntimeError: print("a target that is not exactly a bubble of its state is refused: ok")
pol = lambda arm: torch.load(f"{D}/runs/{arm}_s0/policy.pt", weights_only=False)
with contextlib.redirect_stdout(_io.StringIO()):
    for arm in ("rl", "sham", "contextual"): run("train", "--arm", arm)
whole = pol("rl"); shutil.rmtree(f"{D}/runs/rl_s0"); run("train", "--arm", "rl", stop=2)
with contextlib.redirect_stdout(_io.StringIO()): run("train", "--arm", "rl")
assert all(torch.equal(whole["policy"][k], v) for k, v in pol("rl")["policy"].items()); print("a stopped run continues to the same policy: ok")
assert any(not torch.equal(whole["policy"][k], v) for k, v in pol("sham")["policy"].items()); assert whole["log"][0]["rise"] == pol("sham")["log"][0]["rise"]; print("rl and sham: same first forks, different update: ok")
with contextlib.redirect_stdout(_io.StringIO()) as text:
    for arm in ("rl", "sham", "contextual", "static"): run("eval", "--arm", arm)
E = {arm: torch.load(f"{D}/eval/{arm}_s0.pt", weights_only=False)["rows"] for arm in ("rl", "sham", "contextual", "static")}
assert len({tuple((r["path"], r["column"]) for r in v) for v in E.values()}) == 1 and all(r["actions"] == [2] * 6 for r in E["static"]) and all(r["actions"][1:] == [2] * 5 for r in E["contextual"]); print(f"locked evaluation: same {len(E['rl'])} bubbles for all arms, static and contextual act as defined: ok")
with contextlib.redirect_stdout(_io.StringIO()): ns = run("preflight", "--action", "noise")
report = json.load(open(f"{D}/preflight/report_s0.json")); assert report["action"] == "noise" and report["gains"]["0.0"]["change"] == 0
ns["args"].batch = 4; world = ns["world"]; a, b = (w[0] for w in world.paths([job, job], None, "static", None)); c = world.paths([job], None, "static", None, forced=4)[0][0]
assert torch.equal(a["x"], b["x"]) and not torch.equal(a["x"], c["x"]); print("pivot (band-limited noise): shared by the pair, the anchor adds nothing, other levels act: ok")
shutil.rmtree(D); print("ALL OK")
