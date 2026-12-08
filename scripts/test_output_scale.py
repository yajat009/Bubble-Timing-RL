# Checks that output_scale survives every way a head is saved and loaded (CPU, seconds): python scripts/test_output_scale.py
import copy, os, tempfile
import torch
from flow_matching_head import ResidualHead, load_head, output_scale_tensor, sample_residual
torch.manual_seed(0)
F, SCALES = [2.76, 1.22, 1.57, 1.56], dict(field_mean=[0.] * 4, field_std=[1.] * 4, residual_std=[1.] * 4, twall_mean=100., twall_std=7.)
head = ResidualHead(8); torch.nn.init.normal_(head.output_conv.weight, std=0.1)
condition, noise = torch.randn(2, 25, 128, 128), torch.randn(2, 20, 128, 128)
sample = lambda h: sample_residual(h.eval(), condition, noise=noise)[1].detach()
plain = sample(head); scaled = copy.deepcopy(head); scaled.output_scale.copy_(output_scale_tensor(F, "cpu"))
assert torch.equal(sample(scaled), plain * output_scale_tensor(F, "cpu"))
assert "output_scale" in scaled.state_dict()
other = ResidualHead(8); other.load_state_dict(scaled.state_dict()); assert torch.equal(sample(other), sample(scaled)); print("state_dict round trip: ok")
old = {k: v for k, v in head.state_dict().items() if k != "output_scale"}
other = copy.deepcopy(scaled); other.load_state_dict(dict(old)); assert torch.equal(sample(other), plain); print("old checkpoint without the key -> factor 1: ok")
with tempfile.TemporaryDirectory() as d:
    def load(content, prefix=""):
        torch.save({"width": 8, "scales": SCALES, **content}, f"{d}/h.pt"); return load_head(f"{prefix}{d}/h.pt", "cpu", None)[0]
    assert torch.equal(sample(load({"head": old})), plain)
    assert torch.equal(sample(load({"head": old, "output_scale": F})), sample(scaled)); print("Exp 6/7 checkpoint with the side key: ok")
    assert torch.equal(sample(load({"head": scaled.state_dict()})), sample(scaled)); print("new checkpoint, no side key: ok")
    assert torch.equal(sample(load({"head": scaled.state_dict(), "output_scale": F})), sample(scaled))
    assert torch.equal(sample(load({"head": old}, "rescale:" + ",".join(map(str, F)) + ":")), sample(scaled)); print("rescale: ok")
    for bad, prefix in (({"head": scaled.state_dict(), "output_scale": [1., 1., 1., 2.]}, ""), ({"head": scaled.state_dict()}, "rescale:2,2,2,2:")):
        try: load(bad, prefix); raise SystemExit("a conflict was not refused")
        except ValueError: pass
    print("conflicting factors are refused: ok")
