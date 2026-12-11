# CPU tests of the action and the paired update: PYTHONPATH=scripts python scripts/test_gain_policy.py
import itertools
import numpy as np, torch
from gain_policy import *
torch.manual_seed(0)
g = gain_field(torch.tensor([2.0, 1.0]), torch.tensor([60.0, 30.0]))
assert g.shape == (2, 1, 1, 128, 128) and g[0, 0, 0, 0, 60] == 2 and g[0, 0, 0, 7, 68] == 2 and g[0, 0, 0, 11, 60] == 1 and g[0, 0, 0, 0, 72] == 1 and 1 < g[0, 0, 0, 9, 60] < 2 and (g[1] == 1).all(); print("gain patch: ok")
n = band_noise(torch.randn(64, 128, 128)); spec = torch.fft.fft2(n).abs().mean(0); assert abs(n.std() - 1) < 0.02 and spec[0, 1] < 1e-3 * spec[0, 16] and spec[0, 60] < 1e-3 * spec[0, 16]; print("band-limited noise: ok")
p = GainPolicy()(torch.randn(3, 131)).exp(); assert torch.allclose(p[:, ANCHOR], torch.tensor(0.4)) and torch.allclose(p.sum(1), torch.ones(3)); print(f"initial policy: ok ({sum(x.numel() for x in GainPolicy().parameters())} parameters)")
T, C = {0: np.linspace(0.01, 0.3, 30)}, {0: np.linspace(0.005, 0.15, 30)}
assert credit(None, 0, T, C) == 0 and credit(5, 0, T, C) > credit(20, 0, T, C) > 0 and credit(5, 0, C, T) < 0; print("credit: early rise pays more when the policy is too slow, and costs when it is too fast: ok")
# The expected paired gradient equals the exact policy gradient (all action pairs of a 2-step problem enumerated).
pol = GainPolicy(4); torch.nn.init.normal_(pol.net[-1].weight, std=0.3); x = torch.randn(2, 131); pol.double(); x = x.double()
R = torch.randn(5, 5, dtype=torch.double); params = list(pol.parameters()); logp = pol(x)
exact = torch.autograd.grad((logp[0].exp()[:, None] * logp[1].exp()[None] * R).sum(), params)
total = [torch.zeros_like(q) for q in params]; P = (logp[0].exp()[:, None] * logp[1].exp()[None]).detach()
for a, b, c, d in itertools.product(range(5), repeat=4):
    loss, _ = paired_loss(pol, x[None, None].expand(1, 2, 2, 131), torch.tensor([[[a, b], [c, d]]]), torch.ones(1, 2, 2, dtype=torch.double), torch.stack([R[a, b], R[c, d]])[None], entropy_bonus=0)
    for t, q in zip(total, torch.autograd.grad(-loss, params)): t += P[a, b] * P[c, d] * q
assert all(torch.allclose(t, e, atol=1e-10) for t, e in zip(total, exact)); print("paired gradient is unbiased: ok")

# Learner: the sham uses the same credits, shuffled between the pairs of an update; with the identity shuffle it equals the RL arm.
class Same:
    def permutation(self, n): return np.arange(n)
target = {0: np.linspace(0.05, 0.5, 30)}; feats, acts, live = torch.randn(4, 2, 6, 131), torch.randint(0, 5, (4, 2, 6)), torch.ones(4, 2, 6)
rises = [[3, None], [None, 12], [5, 20], [None, None]]
def after(arm, rng):
    torch.manual_seed(0); L = Learner(arm, target, {0: np.linspace(0.02, 0.2, 30)}); L.update([0] * 4, rises, feats, acts, live, rng); return [p.detach().clone() for p in L.policy.parameters()]
assert all(torch.equal(a, b) for a, b in zip(after("rl", Same()), after("sham", Same()))); print("sham with no shuffle = rl: ok")
assert any(not torch.equal(a, b) for a, b in zip(after("rl", Same()), after("sham", np.random.default_rng(3)))); print("sham shuffles the credits between pairs: ok (a shuffle that leaves the order as it is, like default_rng(1) for 4 pairs, changes nothing)")

# Dec 10 options of the credit scale (defaults = the locked run): the floor bounds the scale from below, and scale_updates=None keeps averaging.
def scales(**kw):
    torch.manual_seed(0); L = Learner("rl", target, {0: np.linspace(0.02, 0.2, 30)}, **kw); rng = np.random.default_rng(0); out = []
    for k in range(14):
        L.update([0] * 4, rises if k % 2 == 0 else [[None, None]] * 4, feats, acts, live, rng); out.append(L.var)
    return out
default, running = scales(), scales(scale_updates=None)
assert default[9:] == [default[9]] * 5 and running[10:] != [running[9]] * 4, "default freezes after 10 updates; None keeps averaging"
torch.manual_seed(0); L = Learner("rl", target, {0: np.linspace(0.02, 0.2, 30)}, scale_floor=10.0)
before = [p.detach().clone() for p in L.policy.parameters()]; L.update([0] * 4, rises, feats, acts, live, Same())
assert L.scale_floor == 10.0 and any(not torch.equal(a, b) for a, b in zip(before, L.policy.parameters()))
print("credit scale: frozen after 10 updates by default, running with scale_updates=None, floor accepted: ok")
