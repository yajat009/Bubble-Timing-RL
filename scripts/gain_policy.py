# Fork RL: the action (a bounded residual gain near one wall bubble), the policy, and the paired update. No GPU or data needed to import or test.
#
# MDP. State: the last frame around the target wall bubble (4 fields), its size, the wall temperature and the decisions left. Action, once per bundle of 5 frames: one of 5 gains on
# the head's residual inside a patch around the bubble. Transition: Bubbleformer-S + frozen head (with its tuned output_scale) + gained residual. Horizon: 6 decisions = 30 frames.
# Reward, delayed: the first passage wall -> rise of the target bubble (lifecycle.py), see credit().
import torch, torch.nn as nn
import numpy as np

GAINS = (0.5, 0.75, 1.0, 1.5, 2.0); ANCHOR = 2            # gain 1 = the static tuned baseline
DECISIONS, FRAMES = 6, 5
HALF_WIDTH, EDGE, TOP = 8, 4, 8                            # cells: full gain within +-8 columns and rows 0-7, then a linear edge of 4 cells


def gain_field(gain, column):
    """Multiplier for the residual, (B, 1, 1, 128, 128): gain inside the patch, 1 outside, linear in between."""
    grid = torch.arange(128, device=gain.device, dtype=torch.float32)
    across = (1 - ((grid[None] - column[:, None]).abs() - HALF_WIDTH) / EDGE).clamp(0, 1)
    up = (1 - (grid - (TOP - 1)) / EDGE).clamp(0, 1)
    patch = up[None, :, None] * across[:, None, :]
    return (1 + (gain[:, None, None] - 1) * patch)[:, None, None]


AMPLITUDES = (0.5, 1.0, 0.0, 1.5, 2.0)                     # pivot: size of added band-limited noise, in units of the tuned residual std; the anchor (index 2) adds nothing


def band_noise(white, low=4, high=16):
    """Pivot, if the gain does not change the fates: Gaussian noise with wavelengths of 4 to 16 cells only (a bubble is 5 to 10 cells wide), std 1. white: (..., 128, 128)."""
    f = torch.fft.fftfreq(128, device=white.device); k = (f[:, None] ** 2 + f[None] ** 2).sqrt(); keep = (k >= 1 / high) & (k <= 1 / low)
    return torch.fft.ifft2(torch.fft.fft2(white) * keep).real / keep.float().mean().sqrt()


class GainPolicy(nn.Module):
    """Small categorical policy. Starts at 40% anchor and 15% for each other gain, whatever the state."""

    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 * 4 * 8 + 3, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, len(GAINS)))
        nn.init.zeros_(self.net[-1].weight)
        prior = torch.full((len(GAINS),), 0.6 / (len(GAINS) - 1)); prior[ANCHOR] = 0.4
        self.net[-1].bias.data.copy_(prior.log())

    def forward(self, features):
        return torch.log_softmax(self.net(features), dim=-1)


def features(last_frame_128, normalizer, column, size, wall_temp, decision):
    """(B, 131). last_frame_128: (B, 4, 128, 128) physical units. Crop: rows 0-15, 32 columns around the bubble, averaged to 4 x 8."""
    z = (last_frame_128 - normalizer.field_mean[0]) / normalizer.field_std[0]
    left = (column.round().long() - 16).clamp(0, 96)
    crop = torch.stack([z[b, :, :16, left[b]:left[b] + 32] for b in range(len(z))])
    pooled = nn.functional.avg_pool2d(crop, 4).flatten(1).clamp(-5, 5)
    scalars = torch.stack([size.float().log() - 3.3, (wall_temp - normalizer.wall_temp_mean) / normalizer.wall_temp_std,
                           torch.full_like(wall_temp, decision / (DECISIONS - 1))], dim=1)
    return torch.cat([pooled, scalars], dim=1)


def credit(rise_frame, stratum, target, current, horizon=30):
    """Delayed credit of one path: sum over t >= rise_frame of (F_sim(t) - F_policy(t)) / horizon; 0 without a rise.

    This is the gradient of -0.5 * mean_t (F_policy - F_sim)^2 with respect to this path's contribution to F_policy. So a rise pays where the policy has too few risen bubbles of this
    stratum by frame t, and costs where it has too many: the target is the simulation's distribution, not "more is better".
    """
    if rise_frame is None:
        return 0.0
    return float((target[stratum][rise_frame - 1:] - current[stratum][rise_frame - 1:]).sum() / horizon)


def paired_loss(policy, feats, actions, live, rewards, entropy_bonus=0.01, scale=None):
    """REINFORCE on pairs with the same parent and the same noise.

    feats (M, 2, K, 131), actions (M, 2, K), live (M, 2, K) = 1 for the decisions made by the policy before the fate was decided, rewards (M, 2).
    The gradient of one pair is (R_a - R_b) / 2 * (grad log pi(a) - grad log pi(b)): each path is the other one's baseline.
    """
    logp = policy(feats); chosen = logp.gather(-1, actions[..., None])[..., 0]
    path = (chosen * live).sum(-1)
    advantage = (rewards[:, 0] - rewards[:, 1]) / 2 / (scale or 1.0)
    entropy = -((logp.exp() * logp).sum(-1) * live).sum() / live.sum().clamp(min=1)
    return -(advantage * (path[:, 0] - path[:, 1])).mean() - entropy_bonus * entropy, float(entropy.detach())


class Learner:
    """The update shared by the toy and the real run. arm: rl, sham or contextual (the arms differ only in who acts and in the shuffled pairs).

    Found with the toy on Dec 8, before any GPU run: the policy's own curve must forget old policies (window of about 60 paths per stratum), or the credit overshoots; the scale of the credit is fixed after
    10 updates, or the steps do not shrink as the error does; the policy that is used at the end is a running average (0.95).

    Options added Dec 10 (the defaults are the locked Fork RL run): scale_updates, the number of updates whose credit spread sets the scale (None = keep averaging over
    all updates); scale_floor, a lower bound on the scale. On the A100 the frozen scale was small (a reported 0.004-0.013, not re-checked here: the .pt files are off-repo),
    so credit differences that were mostly noise became O(1) advantages. A floor of the size of a meaningful credit difference keeps noise from driving the policy.
    """

    def __init__(self, arm, target, prior, lr=1.5e-3, window=60, ema=0.95, scale_updates=10, scale_floor=0.0):
        self.arm, self.target, self.window, self.ema = arm, target, window, ema
        self.scale_updates, self.scale_floor = scale_updates, scale_floor
        self.policy, self.average = GainPolicy(), GainPolicy(); self.average.load_state_dict(self.policy.state_dict())
        self.opt = torch.optim.Adam(self.policy.parameters(), lr)
        self.count = {s: 20.0 for s in target}; self.risen = {s: 20.0 * np.asarray(prior[s], float) for s in target}; self.var, self.updates = 0.0, 0

    def update(self, stratum, rise, feats, actions, live, rng):
        """stratum: list of M; rise: M pairs of rise frames (None = no rise); feats, actions, live: (M, 2, K, ...). Returns the credits (M, 2) and the entropy."""
        current = {s: self.risen[s] / self.count[s] for s in set(stratum)}
        R = np.array([[credit(r, s, self.target, current) for r in pair] for s, pair in zip(stratum, rise)])
        for s, pair in zip(stratum, rise):
            for r in pair:
                keep = 1 - 1 / self.window; self.count[s] = keep * self.count[s] + 1
                self.risen[s] = keep * self.risen[s] + ((np.arange(1, len(self.risen[s]) + 1) >= r) if r is not None else 0.0)
        used = R[rng.permutation(len(R))] if self.arm == "sham" else R
        if self.scale_updates is None or self.updates < self.scale_updates:
            self.var = (self.var * self.updates + float(np.mean((R[:, 0] - R[:, 1]) ** 2) / 4)) / (self.updates + 1)
        loss, entropy = paired_loss(self.policy, feats, actions, live, torch.tensor(used, dtype=torch.float32), scale=max(max(self.var, 1e-10) ** 0.5, self.scale_floor))
        self.opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0); self.opt.step(); self.updates += 1
        for a, b in zip(self.average.parameters(), self.policy.parameters()):
            a.data.mul_(self.ema).add_((1 - self.ema) * b.data)
        return R, entropy

    def state(self):
        return {"policy": self.policy.state_dict(), "average": self.average.state_dict(), "opt": self.opt.state_dict(), "count": self.count, "risen": self.risen, "var": self.var, "updates": self.updates}

    def load(self, s):
        self.policy.load_state_dict(s["policy"]); self.average.load_state_dict(s["average"]); self.opt.load_state_dict(s["opt"]); self.count, self.risen, self.var, self.updates = s["count"], s["risen"], s["var"], s["updates"]
