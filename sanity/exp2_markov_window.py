"""Check 2: can a timing reward teach timing to a model with a short input window?

The teacher's concern: a Markovian emulator sees only its last few frames.
If the frames do not show how long ago the last bubble left, the emulator
cannot know when the next bubble must leave. Then no reward can teach it the
correct waiting-time distribution.

Toy emulator. After each pulse, the emulator decides at every frame whether
the next departure starts now. It uses a hazard h = sigmoid(theta[bin]).
The bin is what the input window can tell about the elapsed time e since the
last pulse:
  - hidden clock, window w: the last pulse is in the window only if e < w.
    So bin = min(e, w). After w frames, all frames look the same.
  - visible clock, window 5: the baseline rises with e (like a growing
    bubble), so one frame shows e. Noise limits the resolution, so we use
    bins of 5 frames up to 60 frames.
  - memory model: a latent counter keeps e exactly (bin = min(e, 200)).
A table of hazards is the most flexible model for each bin choice. Thus its
result is the best that any network with the same input can do.

Real process: regular waits, gamma with mean 30 frames and shape 20.
Start of training: constant hazard 1/30. This gives the correct mean wait
(so the correct histogram) but memoryless, wrong timing.

Training: group-relative policy gradient, as in ReAl and GRPO. Each rollout
receives one scalar reward. Two rewards are compared:
  R2 (snapshot): minus the histogram distance of the heat-flux signal.
  R3 (timing):   minus the distance between waiting-time distributions.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

import toy

E_MAX = 300          # Longest wait that the sampler can produce, in frames.
GROUP = 16           # Rollouts per group.
N_EVENTS = 50        # Departures per rollout.
ITERS = 600
LR = 0.05
MEAN, SHAPE = 30, 20

rng = np.random.default_rng(1)
ref_waits = toy.gamma_waits(rng, 2000, MEAN, SHAPE)


def bins_hidden(w):
    return np.minimum(np.arange(E_MAX), w)


def bins_visible():
    return np.minimum(np.arange(E_MAX), 60) // 5


MODELS = {
    "hidden, window 5": (bins_hidden(5), False),
    "hidden, window 10": (bins_hidden(10), False),
    "hidden, window 20": (bins_hidden(20), False),
    "hidden, window 40": (bins_hidden(40), False),
    "visible clock, window 5": (bins_visible(), True),
    "memory (latent counter)": (bins_hidden(200), False),
}


class HazardModel:
    """A hazard table over input bins. It samples waits and log-prob gradients."""

    def __init__(self, bins):
        self.bins = bins
        self.n_bins = bins.max() + 1
        self.theta = np.full(self.n_bins, np.log(1 / (MEAN - 1)))
        # counts[d, b] = number of frames in bin b during a wait of d frames.
        onehot = np.eye(self.n_bins)[bins]
        self.counts = np.vstack([np.zeros(self.n_bins), np.cumsum(onehot, axis=0)])
        self.m = np.zeros(self.n_bins)
        self.v = np.zeros(self.n_bins)

    def hazard(self):
        return 1 / (1 + np.exp(-self.theta))

    def wait_pmf(self):
        """Return P(wait = d) for d = 1 .. E_MAX."""
        hz = self.hazard()[self.bins]
        survive = np.concatenate([[1.0], np.cumprod(1 - hz)[:-1]])
        pmf = hz * survive
        # Put the remaining mass on the longest wait. Rounding can make it negative.
        pmf[-1] += max(0.0, 1 - pmf.sum())
        return pmf / pmf.sum()

    def sample(self, size):
        return rng.choice(np.arange(1, E_MAX + 1), size=size, p=self.wait_pmf())

    def grad_logp(self, waits):
        """Return the gradient of the summed log-probability of the waits."""
        h = self.hazard()
        last_bin = self.bins[waits - 1]
        g = np.bincount(last_bin, minlength=self.n_bins).astype(float)
        return g - h * self.counts[waits].sum(axis=0)

    def adam_step(self, g, t):
        """Take one gradient-ascent step with the Adam rule."""
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g ** 2
        m_hat = self.m / (1 - 0.9 ** t)
        v_hat = self.v / (1 - 0.999 ** t)
        self.theta += LR * m_hat / (np.sqrt(v_hat) + 1e-8)


def mle_floor(bins):
    """Return the maximum-likelihood hazard table for these bins.

    For each bin, the hazard is (departures in the bin) / (frames in the bin).
    This fit shows what the input bins allow. It is not the minimum of the
    waiting-time distance, so R3 can be slightly lower.
    """
    model = HazardModel(bins)
    events = np.bincount(bins[ref_waits - 1], minlength=model.n_bins)
    exposure = model.counts[ref_waits].sum(axis=0)
    h = np.clip(events / np.maximum(exposure, 1), 1e-6, 1 - 1e-6)
    model.theta = np.log(h / (1 - h))
    return model


def reward(waits, kind, clock_visible, ref_signal):
    if kind == "R3":
        return -toy.w1(waits, ref_waits)
    x, _ = toy.signal_from_waits(rng, waits, clock_visible)
    return -toy.w1(x, ref_signal)


def train(bins, clock_visible, kind):
    model = HazardModel(bins)
    ref_signal, _ = toy.signal_from_waits(rng, ref_waits, clock_visible)
    for t in range(1, ITERS + 1):
        rollouts = [model.sample(N_EVENTS) for _ in range(GROUP)]
        r = np.array([reward(w, kind, clock_visible, ref_signal) for w in rollouts])
        adv = (r - r.mean()) / (r.std() + 1e-8)
        g = sum(a * model.grad_logp(w) for a, w in zip(adv, rollouts)) / (GROUP * N_EVENTS)
        model.adam_step(g, t)
    return model


def evaluate(model, clock_visible):
    """Compare a long rollout of the model with a new long reference sample."""
    waits = model.sample(20000)
    ref = toy.gamma_waits(rng, 20000, MEAN, SHAPE)
    x, _ = toy.signal_from_waits(rng, waits[:3000], clock_visible)
    x_ref, _ = toy.signal_from_waits(rng, ref[:3000], clock_visible)
    return {"wait_w1": toy.w1(waits, ref),
            "wait_cv": waits.std() / waits.mean(),
            "hist_w1": toy.w1(x, x_ref)}


results, pmfs = {}, {}
for name, (bins, vis) in MODELS.items():
    results[name] = {"start": evaluate(HazardModel(bins), vis),
                     "likelihood fit": evaluate(mle_floor(bins), vis)}
    pmfs[name] = {}
    for kind in ["R2", "R3"]:
        model = train(bins, vis, kind)
        results[name][kind] = evaluate(model, vis)
        pmfs[name][kind] = model.wait_pmf()
    print(name, json.dumps(results[name], default=float))

ref_cv = np.std(ref_waits) / np.mean(ref_waits)
noise = toy.w1(toy.gamma_waits(rng, 50, MEAN, SHAPE), ref_waits)
lines = [f"Reference: mean wait {MEAN}, CV {ref_cv:.2f}. "
         f"Noise of one 50-event rollout: wait W1 about {noise:.1f} frames.", "",
         "| Model | Wait W1, start | Wait W1, R2 | Wait W1, R3 | Wait W1, likelihood fit "
         "| Wait CV, R2 | Wait CV, R3 | Hist W1, R2 | Hist W1, R3 |",
         "|---|---|---|---|---|---|---|---|---|"]
for name, r in results.items():
    lines.append(f"| {name} | {r['start']['wait_w1']:.2f} | {r['R2']['wait_w1']:.2f} "
                 f"| {r['R3']['wait_w1']:.2f} | {r['likelihood fit']['wait_w1']:.2f} "
                 f"| {r['R2']['wait_cv']:.2f} | {r['R3']['wait_cv']:.2f} | {r['R2']['hist_w1']:.4f} "
                 f"| {r['R3']['hist_w1']:.4f} |")
table = "\n".join(lines)
print(table)
with open("../results/exp2_table.md", "w") as f:
    f.write(table + "\n")

# Figure: waiting-time distributions after training with R3, and after R2.
d = np.arange(1, E_MAX + 1)
ref_pmf = np.bincount(toy.gamma_waits(rng, 100000, MEAN, SHAPE), minlength=E_MAX + 1)[1:]
ref_pmf = ref_pmf / ref_pmf.sum()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for a, kind in zip(ax, ["R2", "R3"]):
    a.plot(d, ref_pmf, "k", lw=2, label="real")
    for name in MODELS:
        a.plot(d, pmfs[name][kind], label=name)
    a.set(xlim=(0, 90), xlabel="time between departures (frames)",
          title=f"After training with {kind}")
ax[0].set_ylabel("probability")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig("../results/exp2_markov_window.png", dpi=120)
