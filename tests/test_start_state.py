# Runs scripts/start_state_v2.py on a CPU with a fake backbone (as tests/test_fork_rl.py): python tests/test_start_state.py
# Checks: the true fork starts from the simulation's own frame; a start whose simulation ends too early is skipped for all sources; a stopped run resumes;
# the true fork follows the toy physics exactly until the simulation spawns a new bubble; summary runs.
import json, os, runpy, shutil, sys, tempfile
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{ROOT}/scripts"); os.chdir(ROOT)
import posttrain_common as pc, flow_matching_head as fm, lifecycle as lc
torch.set_num_threads(4); D = tempfile.mkdtemp(); yy, xx = np.mgrid[:512, :512]


def shifted(d, k):                                     # the "physics": vapor moves up 8 fine rows (2 coarse rows) per frame
    out = np.roll(d, 8 * k, axis=-2); out[..., :8 * k, :] = -1; return out


class Fake:                                             # exact backbone for this toy physics: the next 5 frames move the last one up 1..5 steps
    def __init__(self, *a, **k): pass
    def __call__(self, frames, fluid):
        last = frames[:, -1]
        return torch.stack([torch.from_numpy(shifted(last.numpy(), k)).float() for k in range(1, 6)], 1)


def residual(head, condition, steps=8, noise=None):    # the head adds nothing, but the noise is drawn (to check that the generators advance alike)
    return noise, torch.zeros_like(noise)


pc.Backbone, fm.sample_residual = Fake, residual
meta = dict(heater=dict(xMin=-5.25, xMax=5.25, wallTemp=97.0, nucWaitTime=1), x_min=-8, x_max=8, inv_reynolds=1, cpgas=1, mugas=1, rhogas=1, thcogas=1, stefan=1, prandtl=1)
for t in (97, 107): json.dump(meta, open(f"{D}/Twall_{t}.json", "w"))
torch.save({"head": fm.ResidualHead(8).state_dict(), "width": 8, "scales": dict(field_mean=[0.] * 4, field_std=[1.] * 4, residual_std=[1.] * 4, twall_mean=100., twall_std=7.)}, f"{D}/head_pretrained_s0.pt")
rng = np.random.default_rng(0); N = 260                 # simulation: N frames; a new wall bubble appears every 12 frames at a random column
sim = {}
for t in (97, 107):
    d = np.full((N, 512, 512), -1.0, np.float32)
    for f in range(0, N, 12):
        x = rng.integers(140, 370); d[f][(xx - x) ** 2 + (yy - 6) ** 2 <= 26 ** 2] = 1.0
    for f in range(1, N): d[f] = np.maximum(d[f], shifted(d[f - 1], 1))
    f4 = np.zeros((N, 4, 512, 512), np.float16); f4[:, 0] = d; np.save(f"{D}/Twall_{t}_fields512.npy", f4); sim[t] = f4
first = [3, 10, 20, 30, 5, 15, 25, 40]                  # 40 + 200 + 40 > N - 15: the last start's snapshot 40 must be skipped... and 30 + 240 > 260 too
np.savez(f"{D}/starts_eval.npz", frames=np.stack([sim[97 if i < 4 else 107][s:s + 5] for i, s in enumerate(first)]), twall=[97] * 4 + [107] * 4, first=first)
json.dump({"size_edges": [21, 36], "horizon": 30, "confirm": 3}, open(f"{D}/frozen.json", "w"))


def run(*argv):
    sys.argv = ["x", *argv, "--root", D, "--data", D, "--heads", D, "--frozen", f"{D}/frozen.json", "--scale", "1", "1", "1", "1", "--batch", "4"]
    return runpy.run_path(f"{ROOT}/scripts/start_state_v2.py", run_name="__main__")


ns = run("run", "--limit", "4"); raw = torch.load(f"{D}/start_state/raw_s0.pt", weights_only=False); assert raw["done"] == [0, 1, 2, 3]
ns = run("run"); raw = torch.load(f"{D}/start_state/raw_s0.pt", weights_only=False); rows = raw["rows"]; assert raw["done"] == list(range(8)); print("a stopped run resumes: ok")
keys = {s: {(r["start"], r["snapshot"]) for r in rows if r["source"] == s} for s in ("sim", "true", "model")}
assert keys["sim"] == keys["true"] == keys["model"]; skipped = {(q, k) for q in range(8) for k in (20, 30, 40)} - keys["sim"]
assert all(first[q] + 5 * k + 40 > N for q, k in skipped) and all(first[q] + 5 * k + 40 <= N for q, k in keys["sim"]) and skipped; print(f"{len(skipped)} pairs past the end of the simulation skipped for every source: ok")
by = {(r["start"], r["snapshot"], r["source"]): r for r in rows}
for (q, k) in keys["sim"]:
    a, b = (np.unpackbits(by[(q, k, s)]["vapor"]).reshape(36, 128, 128) for s in ("true", "sim"))
    assert np.array_equal(a[0], b[0]), (q, k)           # same state
    t0 = first[q] + 5 * k + 4; spawn = (12 - t0 % 12) % 12 or 12     # frames until the simulation adds its next bubble
    assert np.array_equal(a[:spawn], b[:spawn]), (q, k)  # exact backbone + zero residual: the forecast equals the simulation until then
print("true-state fork starts from the simulation and follows it exactly: ok")
assert any(len(r["bubbles"]) for r in rows) and all(set(f) == {"column", "size", "loose", "strict"} for r in rows for f in r["bubbles"]); print("fates written for", sum(len(r["bubbles"]) for r in rows), "bubbles: ok")
run("summary"); s = json.load(open(f"{D}/start_state/summary.json")); assert s and all(0 <= v["F30"] <= 1 for v in s.values()); print("summary: ok")
calls = []                                              # --arm: what the head is given, separate files, heat flux saved
fm.sample_residual = lambda head, condition, steps=8, noise=None: (calls.append(bool((noise != 0).any())), residual(head, condition, noise=noise))[1]
run("run", "--arm", "backbone", "--limit", "4"); assert calls == []
run("run", "--arm", "zero", "--limit", "4"); assert calls and not any(calls)
for arm in ("zero", "backbone"):
    other = {(r["start"], r["snapshot"], r["source"]): r for r in torch.load(f"{D}/start_state/raw_{arm}_s0.pt", weights_only=False)["rows"]}; assert other
    for key, r in other.items(): assert np.array_equal(r["vapor"], by[key]["vapor"]) and r["flux"].shape == (36,) and np.allclose(r["flux"], by[key]["flux"]), (arm, key)      # this toy head adds nothing, so every arm must agree
print("arms: backbone never calls the head, zero gives it no noise, same starts and flux: ok")
class Seen(pc.Backbone):                                 # split arms: with a head that returns 1 everywhere, only the kept fields may change
    def __call__(self, frames, fluid): seen.append(frames.clone()); return super().__call__(frames, fluid)


pc.Backbone = Seen; fm.sample_residual = lambda head, condition, steps=8, noise=None: (noise, torch.ones_like(noise)); inputs = {}
for arm in ("backbone", "dfun", "tv", "gate"):
    seen = []; raw_file = f"{D}/start_state/raw_{arm}_s0.pt"; extra = ("--gate-row", "32") if arm == "gate" else ()
    if os.path.exists(raw_file): os.remove(raw_file)
    run("run", "--arm", arm, "--limit", "4", *extra); inputs[arm] = seen[1]          # the input of the second backbone call = the output of the first step
for arm, want in (("dfun", (1, 0, 0, 0)), ("tv", (0, 1, 1, 1))):
    change = (inputs[arm] - inputs["backbone"]).transpose(1, 2).flatten(2); assert all(torch.allclose(change[:, c], torch.tensor(float(w)), atol=1e-5) for c, w in enumerate(want)), arm
print("split arms: the residual reaches only the kept fields: ok")
change = inputs["gate"] - inputs["backbone"]; shape = change[:, :, 0]; assert torch.allclose(change[:, :, 1:], torch.ones(()), atol=1e-5)
assert shape[..., :112, :].abs().max() < 1e-5 and torch.allclose(shape[..., 146:, :], torch.ones(()), atol=1e-5) and (shape[..., 112:146, :].diff(dim=-2) > -1e-5).all()      # 0 up to coarse row 28, 1 from row 36 (fine row 146 is the first one the bilinear enlargement leaves at 1)
assert os.path.exists(f"{D}/start_state/raw_gate32_s0.pt")
print("gate arm: no signed-distance residual near the wall, all of it higher up, other fields everywhere: ok")
TR = (90, 94, 98, 102, 106, 110)                         # --split train: the six training Twall, its own starts and output folder
for t in TR: np.save(f"{D}/Twall_{t}_fields512.npy", sim[97]); json.dump(meta, open(f"{D}/Twall_{t}.json", "w"))
np.savez(f"{D}/starts_train.npz", frames=np.stack([sim[97][3:8]] * 6), twall=TR, first=[3] * 6); run("run", "--split", "train", "--arm", "gate", "--gate-row", "16")
r = torch.load(f"{D}/start_state_train/raw_gate16_s0.pt", weights_only=False)["rows"]; assert {q["twall"] for q in r} == set(TR); print("training split: ok")
shutil.rmtree(D); print("ALL OK")
