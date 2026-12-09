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
