# Runs scripts/oracle_v2.py on a CPU with a toy simulation and a fake backbone: python tests/test_oracle.py
# Toy: every 20 frames a bubble grows on the wall for 8 frames, then detaches and rises 1 coarse row per frame. Checks: the catalog finds the departures at the right
# frame; on the simulation's own continuation T-A pinches within 10 frames and T-B rises; a backbone that freezes everything never pinches and never lifts.
import json, os, runpy, shutil, sys, tempfile
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{ROOT}/scripts"); os.chdir(ROOT)
import posttrain_common as pc, flow_matching_head as fm
torch.set_num_threads(4); D = tempfile.mkdtemp(); yy, xx = np.mgrid[:512, :512]; N, GROW, EVERY = 400, 8, 20


def disc(x, y, r): return (xx - x) ** 2 + (yy - y) ** 2 <= r ** 2


meta = dict(heater=dict(xMin=-5.25, xMax=5.25, wallTemp=97.0, nucWaitTime=1), x_min=-8, x_max=8, inv_reynolds=1, cpgas=1, mugas=1, rhogas=1, thcogas=1, stefan=1, prandtl=1)
detach = {}
for t in (97, 107):
    rng = np.random.default_rng(t); f = np.zeros((N, 4, 512, 512), np.float16); f[:, 0] = -1; detach[t] = []
    for s in range(0, N, EVERY):
        x = rng.integers(130, 380)
        for k in range(GROW): f[s + k, 0][disc(x, 0, 12 + 3 * k)] = 1                          # grows on the wall (row 0 touched)
        for k in range(GROW, min(N - s, 60)): f[s + k, 0][disc(x, 40 + 4 * (k - GROW), 34)] = 1   # detached: bottom above row 0, rises 4 fine rows (1 coarse row) per frame
        if s + GROW < N: detach[t].append(s + GROW)
    np.save(f"{D}/Twall_{t}_fields512.npy", f); json.dump(meta, open(f"{D}/Twall_{t}.json", "w"))


class Frozen:                                           # a model that repeats the last frame: no pinch, no lift
    def __init__(self, *a, **k): pass
    def __call__(self, frames, fluid): return frames[:, -1:].expand(-1, 5, -1, -1, -1).clone()


pc.Backbone, fm.sample_residual = Frozen, lambda head, condition, steps=8, noise=None: (noise, torch.zeros_like(noise))
torch.save({"head": fm.ResidualHead(8).state_dict(), "width": 8, "scales": dict(field_mean=[0.] * 4, field_std=[1.] * 4, residual_std=[1.] * 4, twall_mean=100., twall_std=7.)}, f"{D}/head_pretrained_s0.pt")


def run(*argv):
    sys.argv = ["x", *argv, "--root", D, "--data", D, "--heads", D, "--scale", "1", "1", "1", "1", "--batch", "4", "--per-wall", "6"]
    return runpy.run_path(f"{ROOT}/scripts/oracle_v2.py", run_name="__main__")


run("catalog"); cat = json.load(open(f"{D}/oracle/catalog.json"))
for t in (97, 107):
    found = sorted(c["detach"] for c in cat if c["twall"] == t); want = [d for d in detach[t] if 100 <= d - GROW and d < N - 45]
    assert set(want) <= set(found), (t, want, found)
print("catalog finds every departure at its detachment frame: ok")
run("run"); run("summary"); s = json.load(open(f"{D}/oracle/summary.json"))
for t in (97, 107):
    assert s[f"T-A/{t}/sim/pinch10"]["value"] == 1 and s[f"T-B/{t}/sim/rise30"]["value"] == 1 and s[f"T-B/{t}/sim/fallback10"]["value"] == 0
    assert s[f"T-A/{t}/model/pinch10"]["value"] == 0 and s[f"T-B/{t}/model/climb30"]["value"] == 0 and s[f"T-B/{t}/sim/climb30"]["value"] == 1
print("simulation pinches and lifts; a frozen model does neither: ok")
calls = []                                              # --arm: what the head is given, and separate output files
fm.sample_residual = lambda head, condition, steps=8, noise=None: (calls.append(bool((noise != 0).any())), (noise, torch.zeros_like(noise)))[1]
run("run", "--arm", "backbone"); assert calls == []
run("run", "--arm", "zero"); assert calls and not any(calls)
calls.clear(); os.remove(f"{D}/oracle/raw_s0.pt"); run("run"); assert calls and all(calls)
assert all(os.path.exists(f"{D}/oracle/raw_{a}s0.pt") for a in ("", "zero_", "backbone_"))
rows = [torch.load(f"{D}/oracle/raw_{a}s0.pt", weights_only=False)["rows"] for a in ("", "zero_", "backbone_")]
assert all([(r["event"], r["test"], r["j"]) for r in q] == [(r["event"], r["test"], r["j"]) for r in rows[0]] for q in rows)
print("arms: backbone never calls the head, zero gives it no noise, same events in every arm: ok")
class Seen(pc.Backbone):                                 # split arms: with a head that returns 1 everywhere, only the kept fields may change
    def __call__(self, frames, fluid): seen.append(frames.clone()); return super().__call__(frames, fluid)


pc.Backbone = Seen; fm.sample_residual = lambda head, condition, steps=8, noise=None: (noise, torch.ones_like(noise)); inputs = {}
for arm in ("backbone", "dfun", "tv"):
    seen = []; raw_file = f"{D}/oracle/raw_{arm}_s0.pt"
    if os.path.exists(raw_file): os.remove(raw_file)
    run("run", "--arm", arm); inputs[arm] = seen[1]          # the input of the second backbone call = the output of the first step
for arm, want in (("dfun", (1, 0, 0, 0)), ("tv", (0, 1, 1, 1))):
    change = (inputs[arm] - inputs["backbone"]).transpose(1, 2).flatten(2); assert all(torch.allclose(change[:, c], torch.tensor(float(w)), atol=1e-5) for c, w in enumerate(want)), arm
print("split arms: the residual reaches only the kept fields: ok")
shutil.rmtree(D); print("ALL OK")
