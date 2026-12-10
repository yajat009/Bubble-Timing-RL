# Checks the Dec 10 fixes to the post-training code on a CPU (seconds, no data, no backbone): python tests/test_posttrain_fixes.py
# One check per audit item fixed (future_work/03_audit_claims_checked.md):
#   1. fresh NFT noise: in a linear-Gaussian flow, the regression target has the spread of fresh noise, not of the coupled pair;
#   2. beta and the other settings: the Dec 10 defaults, and --legacy restores every earlier setting;
#   3. native near-wall strip: the residual lands only in the bottom rows, at full resolution, and the coarse path is unchanged;
#   4. advantages: "std" is the old formula, "none" keeps the size of the reward difference;
#   5. reward shaping: "hard" is the old cap, "log" is smooth, concave and never ties;
#   6. ODE sampler: Euler with 8 steps is bit-identical to the old loop, and Heun/midpoint keep the sample spread.
import os, sys
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{ROOT}/scripts")
import flow_matching_head as fm, posttrain_common as pc
from posttrain_args import parse_args, LEGACY_DEFAULTS, DEFAULTS
torch.manual_seed(0); np.random.seed(0)


class GaussianVelocity(torch.nn.Module):
    """Exact flow-matching velocity for noise N(0, 1) and target N(0, s^2), with independent coupling:
    x_t = (1 - t) x0 + t x1, v(x, t) = E[x1 - x0 | x_t = x] = (s^2 t - (1 - t)) / ((1 - t)^2 + s^2 t^2) * x."""
    def __init__(self, s):
        super().__init__(); self.s = s; self.register_buffer("output_scale", torch.ones(1, 1, 1, 1))
    def forward(self, z, tau, condition):
        t = tau.view(-1, *([1] * (z.dim() - 1)))
        return (self.s ** 2 * t - (1 - t)) / ((1 - t) ** 2 + self.s ** 2 * t ** 2) * z


# 6. Sampler. -------------------------------------------------------------------------------------------------------
condition = torch.zeros(4096, 1, 1, 1)
noise = torch.randn(4096, 1, 1, 1, dtype=torch.float64)
for s in (1.0, 0.3):
    v = GaussianVelocity(s)
    ratio = {(m, n): float(fm.sample_residual(v, condition, n, noise=noise, method=m)[1].std() / (s * noise.std()))
             for m in fm.FLOW_METHODS for n in (8, 16)}
    print(f"s = {s}: std of samples / true std: " + ", ".join(f"{m} {n}: {r:.3f}" for (m, n), r in ratio.items()))
    assert ratio["euler", 8] < 0.9, "8 Euler steps should visibly shrink the spread (future_work/03, item 6)"
    for m in ("heun", "midpoint"):
        assert abs(ratio[m, 16] - 1) < 0.03, f"{m} with 16 steps should keep the spread"
        assert abs(ratio[m, 16] - 1) < abs(ratio["euler", 16] - 1), f"{m} should beat Euler at the same step count"

head = fm.ResidualHead(8); torch.nn.init.normal_(head.output_conv.weight, std=0.1); head.eval()
c, z = torch.randn(2, 25, 32, 32), torch.randn(2, 20, 32, 32)
with torch.no_grad():
    old = z
    for k in range(8):                                   # the loop of every run before Dec 10, copied verbatim
        old = old + head(old, torch.full((2,), k / 8), c) / 8
assert torch.equal(fm.sample_residual(head, c, noise=z)[1], old * head.output_scale)
print("6. sampler: Euler 8 is bit-identical to the old loop; Heun and midpoint keep the spread: ok")

# 1. NFT noise. -----------------------------------------------------------------------------------------------------
# The rollout's sample is the ODE image of its noise; for this flow the exact map is x1 = s * x0, so the coupled target
# x1 - x0 = (s - 1) x0 has variance (s - 1)^2, while fresh noise gives 1 + s^2 (the spread DiffusionNFT trains on).
for s in (1.0, 0.3):
    x0 = torch.randn(200_000, 1, 1, 1)
    x1 = s * x0
    tau = torch.rand(len(x0))
    _, coupled = pc.nft_interpolant(x0, x1, tau, "coupled")
    _, fresh = pc.nft_interpolant(x0, x1, tau, "fresh")
    print(f"s = {s}: target variance, coupled {coupled.var():.3f} (theory {(s - 1) ** 2:.3f}), fresh {fresh.var():.3f} (theory {1 + s * s:.3f})")
    assert abs(coupled.var() - (s - 1) ** 2) < 0.01 and abs(fresh.var() - (1 + s * s)) < 0.02
    z_tau, target = pc.nft_interpolant(x0, x1, tau, "coupled")
    t = tau.view(-1, 1, 1, 1)
    assert torch.equal(z_tau, (1 - t) * x0 + t * x1) and torch.equal(target, x1 - x0), "coupled must be the old formula"
    z_tau, target = pc.nft_interpolant(x0, x1, tau, "fresh")
    fresh_x0 = x1 - target
    assert abs(float(torch.corrcoef(torch.stack([fresh_x0.flatten(), x0.flatten()]))[0, 1])) < 0.01, "fresh noise must not reuse x0"
    assert torch.allclose(z_tau, (1 - t) * fresh_x0 + t * x1, atol=1e-6)
print("1. NFT noise: coupled = old formula with a shrunken target spread; fresh is independent: ok")

# 2. Settings. ------------------------------------------------------------------------------------------------------
base = ["--ckpt", "x", "--reward", "R3d"]
new, legacy = parse_args(base), parse_args(base + ["--legacy"])
assert all(getattr(new, k) == v for k, v in DEFAULTS.items()) and new.beta == 0.1
assert all(getattr(legacy, k) == v for k, v in LEGACY_DEFAULTS.items()) and legacy.beta == 0.5
assert parse_args(base + ["--legacy", "--beta", "0.1"]).beta == 0.1, "an explicit flag must win over the preset"
print("2. settings: beta 0.1 and the other fixes by default; --legacy restores beta 0.5, coupled noise, std, hard cap, Euler 8: ok")

# 4. Advantages. ----------------------------------------------------------------------------------------------------
r = np.array([-3.0, -2.0, -2.5, -1.0, -4.0, -2.2, -2.8, -3.1])
assert np.array_equal(pc.group_advantage(r, "std"), (r - r.mean()) / (r.std() + 1e-8))
assert np.allclose(pc.group_advantage(r, "none"), r - r.mean())
tiny = r * 1e-3                                           # a group whose rollouts barely differ
assert np.allclose(pc.group_advantage(tiny, "std"), pc.group_advantage(r, "std"), atol=1e-4), "std blows a tiny spread up"
assert np.abs(pc.group_advantage(tiny, "none")).max() < 0.01
print("4. advantages: std = old formula; none keeps a tiny spread tiny: ok")

# 5. Reward shaping. ------------------------------------------------------------------------------------------------
scales = {k: 1.0 for k in pc.REWARD_TERMS["R4"]}
far = [{k: d for k in scales} for d in (12.0, 40.0, 500.0)]     # all past the cap
hard = [pc.compute_reward("R3d", d, scales) for d in far]
log = [pc.compute_reward("R3d", d, scales, shaping="log") for d in far]
assert hard == [-20.0] * 3, "hard cap: these rollouts tie (the Exp 5 failure)"
assert log[0] > log[1] > log[2] > -2 * 10 * np.log1p(500 / 10) - 1e-9, "log: ordered, and bounded by the log growth"
x = np.linspace(0, 100, 1001); y = np.array([pc.shape_term(v, 10.0, "log") for v in x])
assert np.all(np.diff(y) > 0) and np.all(np.diff(y, 2) < 1e-12) and abs(pc.shape_term(0.1, 10.0, "log") - 0.1) < 1e-3
assert pc.shape_term(3.0) == 3.0 and pc.shape_term(30.0) == 10.0
print("5. reward shaping: hard = old cap (ties past it); log is increasing, concave, about x near 0: ok")

# 3. Native near-wall strip. ----------------------------------------------------------------------------------------
class FakeBackbone:                                       # the next 5 frames = the last frame, repeated
    def __call__(self, frames, fluid):
        return frames[:, -1:].expand(-1, 5, -1, -1, -1).clone()


scale_values = dict(field_mean=[0.] * 4, field_std=[1.] * 4, residual_std=[1.] * 4, twall_mean=100., twall_std=7.)
normalizer = fm.Normalizer(scale_values)
meta = dict(heater=dict(xMin=-5.0, xMax=5.0, wallTemp=100.0), x_min=-8.0, x_max=8.0)
frames = torch.zeros(2, 5, 4, 512, 512); frames[:, :, 0] = -1.0
walls = torch.full((2,), 100.0)


def one_step(head, **kw):
    torch.manual_seed(1)
    return pc.run_rollout(FakeBackbone(), head, normalizer, frames, None, walls, meta, 1, save_full_vapor=True, bundles_to_keep=1, **kw)


strip_head = fm.ResidualHead(8, "strip", 32); torch.nn.init.normal_(strip_head.output_conv.weight, std=0.5); strip_head.eval()
out = one_step(strip_head)
noise, sample, cond = out["kept_steps"][0]
assert sample.shape == (2, 20, 32, 512) and cond.shape == (2, 25, 32, 512), "the strip head works on (rows, 512)"
vapor = out["vapor_512"][:, -1]                           # the only change to dfun = -1 comes from the residual
changed_rows = np.flatnonzero(vapor.any(axis=(0, 2)))
assert len(changed_rows) and changed_rows.max() < 32, f"the residual must stay in the strip, changed rows {changed_rows}"
print(f"3. strip: residual only in rows < 32 (changed rows {changed_rows.min()}-{changed_rows.max()}), native resolution: ok")
try:
    fm.ResidualHead(8, "strip", 30); raise SystemExit("strip_rows not a multiple of 8 was accepted")
except ValueError:
    pass

coarse_head = fm.ResidualHead(8); torch.nn.init.normal_(coarse_head.output_conv.weight, std=0.5); coarse_head.eval()
out = one_step(coarse_head)
torch.manual_seed(1)                                      # the old coarse path, copied verbatim
with torch.no_grad():
    prediction = FakeBackbone()(frames, None)
    condition = normalizer.build_condition(fm.average_to_128(prediction), fm.average_to_128(frames[:, -1]), walls)
    _, old_sample = fm.sample_residual(coarse_head, condition, 8)
    residual = normalizer.to_physical_residual(old_sample)
    old_prediction = prediction + torch.nn.functional.interpolate(residual.flatten(0, 1), scale_factor=4, mode="bilinear",
                                                                  align_corners=False).view_as(prediction)
assert np.array_equal(out["vapor_512"], (old_prediction[:, :, 0] > 0).numpy())
assert torch.equal(out["kept_steps"][0][1], old_sample.half())
print("3. coarse: run_rollout is identical to the old upsampling path: ok")

import tempfile
with tempfile.TemporaryDirectory() as d:                   # grid and sampler survive a save and load_head
    torch.save({"head": strip_head.state_dict(), "width": 8, "scales": scale_values, "grid": "strip", "strip_rows": 32,
                "sampler": {"steps": 16, "method": "heun"}}, f"{d}/h.pt")
    loaded, _ = fm.load_head(f"{d}/h.pt", "cpu", None)
    assert (loaded.grid, loaded.strip_rows, loaded.flow_steps, loaded.flow_method) == ("strip", 32, 16, "heun")
    torch.save({"head": coarse_head.state_dict(), "width": 8, "scales": scale_values}, f"{d}/old.pt")
    loaded, _ = fm.load_head(f"{d}/old.pt", "cpu", None)
    assert (loaded.grid, loaded.flow_steps, loaded.flow_method) == ("coarse", 8, "euler"), "an old checkpoint is a coarse Euler-8 head"
print("load_head: grid and sampler round trip; old checkpoints stay coarse with 8 Euler steps: ok")
print("all checks passed")
