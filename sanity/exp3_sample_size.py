"""Check 3: how many departures are necessary for a reliable timing statistic?

A timing reward is only useful if its noise is smaller than the timing errors
that it must detect. This script measures both, as a function of the number
of departures n in one rollout.

Noise: the distance between two independent samples of the real process,
each with n departures. This is the distance that a perfect emulator gets.
Error to detect: the distance between the real process (gamma waits, shape
20, CV 0.22) and two wrong processes with the same mean wait of 30 frames:
  - "slightly wrong": gamma waits, shape 5 (CV 0.45)
  - "memoryless":     exponential waits (CV 1.0)
The script also measures the autocorrelation statistic for the same signals.

A statistic can separate a wrong process from the real one when the wrong
distance is clearly larger than the noise. We use the rule: the 90th
percentile of the noise is smaller than the median of the wrong distance.
"""
import matplotlib.pyplot as plt
import numpy as np

import toy

MEAN = 30
REPEATS = 100
N_LIST = [10, 20, 50, 100, 200, 500]
PROCESSES = {"real": 20, "slightly wrong": 5, "memoryless": 1}

rng = np.random.default_rng(2)


def sample(shape, n):
    waits = toy.gamma_waits(rng, n, MEAN, shape)
    x, starts = toy.signal_from_waits(rng, waits)
    return x, starts


# Use one large real sample as the reference, as the training data would give.
x_ref, s_ref = sample(PROCESSES["real"], 5000)

dist = {stat: {p: np.zeros((len(N_LIST), REPEATS)) for p in PROCESSES}
        for stat in ["waits", "acf"]}
for i, n in enumerate(N_LIST):
    for p, shape in PROCESSES.items():
        for r in range(REPEATS):
            x, s = sample(shape, n)
            d = toy.distances(x, s, x_ref, s_ref)
            for stat in dist:
                dist[stat][p][i, r] = d[stat]

lines = ["| Departures n | Wait W1 noise (p90) | slightly wrong (median) | memoryless (median) "
         "| ACF noise (p90) | slightly wrong (median) | memoryless (median) |",
         "|---|---|---|---|---|---|---|"]
for i, n in enumerate(N_LIST):
    row = [str(n)]
    for stat in ["waits", "acf"]:
        row += [f"{np.percentile(dist[stat]['real'][i], 90):.3f}",
                f"{np.median(dist[stat]['slightly wrong'][i]):.3f}",
                f"{np.median(dist[stat]['memoryless'][i]):.3f}"]
    lines.append("| " + " | ".join(row) + " |")
table = "\n".join(lines)
print(table)
with open("../results/exp3_table.md", "w") as f:
    f.write(table + "\n")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for a, stat, title in zip(ax, ["waits", "acf"], ["Waiting-time W1 (frames)", "Autocorrelation RMS"]):
    for p in PROCESSES:
        med = np.median(dist[stat][p], axis=1)
        lo, hi = np.percentile(dist[stat][p], [10, 90], axis=1)
        a.plot(N_LIST, med, "o-", label=p)
        a.fill_between(N_LIST, lo, hi, alpha=0.2)
    a.set(xscale="log", yscale="log", xlabel="departures per rollout", title=title)
ax[0].legend()
fig.tight_layout()
fig.savefig("../results/exp3_sample_size.png", dpi=120)
