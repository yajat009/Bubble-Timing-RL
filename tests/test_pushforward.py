# Runs scripts/pushforward_v2.py on a CPU with a toy model: python tests/test_pushforward.py
# Checks: A0 and A1 see the same Twall and target frames; A1's inputs are the model's own forecasts from the right earlier frames; no gradient through them; a stopped run ends with exactly the weights of an
# uninterrupted one (the toy has dropout); the loss and the Lion step match formulas written out here; 97 and 107 are refused; development starts are new and leave enough simulation.
import json, os, runpy, shutil, sys, tempfile
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{ROOT}/scripts"); os.chdir(ROOT); import bubbleformer_io as bio
torch.set_num_threads(2); D = tempfile.mkdtemp(); N = 700; meta = dict(heater=dict(wallTemp=97.0, nucWaitTime=1), inv_reynolds=1, cpgas=1, mugas=1, rhogas=1, thcogas=1, stefan=1, prandtl=1)
for t in (90, 94, 97, 98, 102, 106, 107, 110):
    json.dump(meta, open(f"{D}/Twall_{t}.json", "w")); rng = np.random.default_rng(t); a = np.zeros((N, 4, 16, 16), np.float16); a[:] = rng.normal(size=(1, 4, 16, 16)) + 2; a[:, 0] += (np.arange(N) / 100)[:, None, None]; np.save(f"{D}/Twall_{t}_fields512.npy", a)   # field 0 tells the frame


class Toy(torch.nn.Module):
    def __init__(self): super().__init__(); torch.manual_seed(0); self.a = torch.nn.Parameter(torch.ones(4)); self.b = torch.nn.Conv2d(20, 20, 3, padding=1); torch.nn.init.normal_(self.b.weight, std=1e-3); self.drop = torch.nn.Dropout(0.2)
    def forward(self, x, f): seen.append((self.training, torch.is_grad_enabled(), x.detach().clone())); step = torch.tensor([0.05, 0, 0, 0]).view(1, 1, 4, 1, 1); return x * self.a.view(1, 1, 4, 1, 1) + step + self.drop(self.b(x.flatten(1, 2))).view_as(x)


seen = []; bio.load_model = lambda path, dev: (Toy().to(dev).eval(), {k: 0.0 for k in bio.FIELDS}, {k: 1.0 for k in bio.FIELDS})


def run(*argv):
    seen.clear(); sys.argv = ["x", *argv, "--data", D, "--used-starts"]; return runpy.run_path(f"{ROOT}/scripts/pushforward_v2.py", run_name="__main__")


small = ("--steps", "40", "--warmup", "5", "--batch", "6", "--micro", "4", "--save-every", "10", "--lr", "1e-3", "--lr-min", "1e-4")
ns = run("train", "--arm", "A0", "--seed", "1", "--out", f"{D}/a0", *small); lengths = {t: N for t in (90, 98, 106)}; plan = ns["plan"]
A0 = [plan("A0", 1, s, 40, lengths) for s in range(40)]; A1 = [plan("A1", 1, s, 40, lengths) for s in range(40)]
assert [[j[:2] for j in b] for b in A0] == [[j[:2] for j in b] for b in A1] and all(j[2] == 0 for b in A0 for j in b)
late = np.mean([j[2] > 0 for s in range(2000, 2400) for j in plan("A1", 1, s, 4000, lengths)]); early = np.mean([j[2] > 0 for s in range(100) for j in plan("A1", 1, s, 4000, lengths)]); assert abs(late - .5) < .05 and early < .08 and {j[2] for b in A1 for j in b} == {0, 1, 2}
assert all(115 <= j[1] <= N - 5 for b in A1 for j in b); print("same targets in both arms, unrolled share 0 to 50%, frames in range: ok")

run("train", "--arm", "A1", "--seed", "1", "--out", f"{D}/a1", *small); s = 30; calls = {True: [], False: []}
model, shift, scale = ns["build"](); ns2 = run("train", "--arm", "A1", "--seed", "1", "--out", f"{D}/a1", *small); data = ns2["load_fields"]((90, 98, 106), True); model, shift, scale = ns2["build"](); seen.clear()
jobs = [(90, 200, 0), (98, 300, 1), (106, 400, 2)]; ns2["train_step"](model, shift, scale, ns2["Lion"](model.parameters(), 0.1), data, jobs, 0, 1, 1e-3); fresh = Toy().eval(); own = [c for c in seen if not c[0]]; final = [c for c in seen if c[0]]
assert all(not c[1] for c in own) and all(c[1] for c in final) and [len(c[2]) for c in own] == [2, 1]
w = lambda t, f: torch.from_numpy(np.load(f"{D}/Twall_{t}_fields512.npy")[f:f + 5].astype(np.float32)); seen.clear()
with torch.no_grad(): one = fresh(w(98, 290)[None], None); two = fresh(fresh(w(106, 385)[None], None), None)
x = final[0][2]; assert torch.equal(x[0], w(90, 195)) and torch.allclose(x[1], one[0], atol=1e-6) and torch.allclose(x[2], two[0], atol=1e-6); print("unrolled inputs are the model's own forecasts from 5 and 10 frames earlier, without gradient: ok")

y, z = torch.randn(3, 5, 4, 16, 16) + 1, torch.randn(3, 5, 4, 16, 16) + 1; hand = torch.stack([sum(np.mean([float(((y[b, i, c] - z[b, i, c]) ** 2).sum().sqrt() / (z[b, i, c] ** 2).sum().sqrt()) for i in range(5)]) * torch.ones(()) for c in range(4)) for b in range(3)])
assert torch.allclose(ns["loss_per_sample"](y, z), hand.float(), rtol=1e-4)
q = torch.nn.Parameter(torch.tensor([1.0, -2.0])); o = ns["Lion"]([q], 0.1); q.grad = torch.tensor([3.0, -1.0]); o.step(0.01); assert torch.allclose(q.data, torch.tensor([0.999 - 0.01, -2 * 0.999 + 0.01])); q.grad = torch.tensor([-0.1, -1.0]); before = q.data.clone(); o.step(0.01)
assert torch.allclose(q.data, before * 0.999 + torch.tensor([-0.01, 0.01])); print("loss and Lion step match the written-out formulas: ok")          # element 0: 0.9 * 0.03 - 0.1 * 0.1 > 0, so it still moves down

full = torch.load(f"{D}/a1/weights.pt", weights_only=True)["model"]; g = run("train", "--arm", "A1", "--seed", "1", "--out", f"{D}/unused", *small); g["run"]("A1", 1, 40, f"{D}/cut", g["data"], stop=17); run("train", "--arm", "A1", "--seed", "1", "--out", f"{D}/cut", *small)
cut = torch.load(f"{D}/cut/weights.pt", weights_only=True)["model"]; assert all(torch.equal(full[k], cut[k]) for k in full) and not torch.equal(full["a"], Toy().a.data); assert [l[0] for l in json.load(open(f"{D}/cut/log.json"))] == list(range(40)); print("stopped at 17 and continued: identical weights: ok")
try: run("train", "--arm", "A1", "--seed", "2", "--out", f"{D}/cut", *small); raise SystemExit("another run's state was accepted")
except AssertionError: pass
for t in (97, 107):
    try: ns["load_fields"]((t,), False); raise SystemExit("test Twall was read")
    except AssertionError: pass
print("another run's state and Twall 97 / 107 are refused: ok")
run("check", "--out", f"{D}/chk", *small[2:], "--check-steps", "12")
run("starts", "--out", D); z = np.load(f"{D}/starts_dev.npz"); sys.argv = []; assert len(z["first"]) == 72 and set(z["twall"]) == {94, 102, 110} and z["first"].max() + 5 + 240 <= N and z["first"].min() >= 100
g = runpy.run_path; first = set(zip(z["twall"].tolist(), z["first"].tolist())); np.savez(f"{D}/used.npz", twall=z["twall"], first=z["first"]); sys.argv = ["x", "starts", "--out", f"{D}/again", "--data", D, "--used-starts", f"{D}/used.npz"]; runpy.run_path(f"{ROOT}/scripts/pushforward_v2.py", run_name="__main__"); z2 = np.load(f"{D}/again/starts_dev.npz"); assert not first & set(zip(z2["twall"].tolist(), z2["first"].tolist()))
run("onestep", "--weights", f"{D}/a1/weights.pt", "--starts", f"{D}/starts_dev.npz", "--out", f"{D}/one.json"); r = json.load(open(f"{D}/one.json")); assert len(r["loss"]) == 216 and all(f >= 105 for _, f in r["windows"]) and not any(c[0] for c in seen); print("development starts and one-step loss: ok")
shutil.rmtree(D); print("ALL OK")
