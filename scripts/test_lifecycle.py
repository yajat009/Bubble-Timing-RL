# Drawn bubbles with known fates (CPU, seconds): PYTHONPATH=scripts python scripts/test_lifecycle.py
import numpy as np
from lifecycle import H, CONFIRM, Labels, follow, incidence, wall_bubbles
yy, xx = np.mgrid[:128, :128]
disk = lambda x, y, r: (xx - x) ** 2 + (yy - y) ** 2 <= r ** 2
N = H + CONFIRM + 2


def fate(draw, x=60):
    labels = Labels(np.array([draw(t) for t in range(N)]))
    b = min(wall_bubbles(labels[0]), key=lambda w: abs(w[2] - x))[0]
    return follow(labels, 0, b)


y_up = lambda t, t0, v=0.8: 3 if t < t0 else 6 + v * (t - t0)                       # on the wall, then free at t0 and rising
checks = {
    "stays on the wall": (lambda t: disk(60, 3, 5), ("wall", H, False)),
    "leaves at 10, center passes row 8 at 13": (lambda t: disk(60, y_up(t, 10), 5), ("rise", 13, False)),
    "leaves too late": (lambda t: disk(60, y_up(t, 29), 5), ("wall", H, False)),
    "collapses at 12": (lambda t: disk(60, 2, 5 * (1 - t / 13)) if t < 12 else np.zeros((128, 128), bool), ("collapsed", None, False)),
    "absorbed by a larger one": (lambda t: disk(60, 3, 4) | disk(75 - min(t, 8) * 0.8, 6, 9), ("absorbed", None, False)),
    "absorbs a smaller one, then rises": (lambda t: disk(60, y_up(t, 15), 6) | (disk(72 - t, 3, 3) if t < 8 else False), ("rise", None, 1)),
    "merges with one of similar size, then rises": (lambda t: disk(60, y_up(t, 15), 6) | (disk(74 - t, 3, 5) if t < 8 else False), ("rise", None, 2)),
    "a neighbour 10 cells away rises, the target stays": (lambda t: disk(60, 3, 5) | disk(72, y_up(t, 5), 4), ("wall", H, False)),
    "a floating bubble passes 3 cells above, the target stays": (lambda t: disk(60, 3, 5) | disk(40 + 2 * t, 16, 4), ("wall", H, False)),
    "bounce: up at 8, back on the wall at 12, gone at 20": (lambda t: disk(60, 9 if 8 <= t < 10 else y_up(t, 20) if t >= 20 else 3, 5), ("rise", 23, False)),
}
for name, (draw, (kind, when, ambiguous)) in checks.items():
    got = fate(draw); ok = got[0] == kind and (when is None or got[1] == when) and got[2] == ambiguous
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got}"); assert ok, name
F = incidence([("rise", 3, 0), ("rise", 10, 0), ("absorbed", 2, 0), ("wall", H, 0)])
assert F[1] == 0 and F[2] == 0.25 and F[9] == 0.5 and F[-1] == 0.5; print("ok   cumulative incidence with a competing event")

# strict=True (Dec 10, off by default and in the locked test): the rise must survive the CONFIRM frames.
def fate_strict(draw, strict, x=60):
    labels = Labels(np.array([draw(t) for t in range(N)]))
    b = min(wall_bubbles(labels[0]), key=lambda w: abs(w[2] - x))[0]
    return follow(labels, 0, b, strict=strict)


vanish = lambda t: disk(60, y_up(t, 10), 5) if t < 14 else np.zeros((128, 128), bool)
swallow = lambda t: disk(60, y_up(t, 10), 5) | disk(60, 40 if t < 14 else 22, 10)
for name, draw, default, strict in (("rises at 13, vanishes at 14", vanish, ("rise", 13), ("collapsed", 14)),
                                    ("rises at 13, absorbed by a larger floating blob at 14", swallow, ("rise", 13), ("absorbed", 14))):
    got_default, got_strict = fate_strict(draw, False)[:2], fate_strict(draw, True)[:2]
    ok = got_default == default and got_strict == strict
    print(f"{'ok  ' if ok else 'FAIL'} {name}: default {got_default}, strict {got_strict}"); assert ok, name
for name, (draw, (kind, when, ambiguous)) in checks.items():     # every check above gives the same answer with strict=True
    got = fate_strict(draw, True); assert got[0] == kind and (when is None or got[1] == when) and got[2] == ambiguous, f"strict: {name}"
print("ok   strict=True keeps every fate above")
