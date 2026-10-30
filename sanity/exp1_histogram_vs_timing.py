"""Check 1: two signals can have the same histogram but different timing.

Signal A ("real"): regular departures, mean wait 30 frames.
Signal B ("emulator"): memoryless departures, mean wait 10 frames.
We then replace the values of B with the values of A in rank order. After
this step, B has exactly the same histogram as A, but B keeps its own order
in time. The pulses of B become smaller, as in the example in the proposal.

The script compares the distances A-B with the noise floor A-A', where A' is
a second, independent sample of the real process.
"""
import matplotlib.pyplot as plt
import numpy as np

import toy

N_EVENTS = 400
rng = np.random.default_rng(0)


def real_signal():
    return toy.signal_from_waits(rng, toy.gamma_waits(rng, N_EVENTS, 30, 20))


x_a, s_a = real_signal()
x_a2, s_a2 = real_signal()
x_b, s_b = toy.signal_from_waits(rng, toy.gamma_waits(rng, 3 * N_EVENTS, 10, 1))

# Use the same length for all signals, so that the rank mapping is exact.
T = min(x_a.size, x_a2.size, x_b.size)
x_a, x_a2, x_b = x_a[:T], x_a2[:T], x_b[:T]
s_a, s_a2, s_b = s_a[s_a < T], s_a2[s_a2 < T], s_b[s_b < T]

# Rank mapping: the k-th smallest value of B becomes the k-th smallest value of A.
x_b_matched = np.empty(T)
x_b_matched[np.argsort(x_b)] = np.sort(x_a)

floor = toy.distances(x_a2, s_a2, x_a, s_a)
fake = toy.distances(x_b_matched, s_b, x_a, s_a)

lines = ["| Statistic | A vs A' (noise floor) | A vs B (wrong rhythm) | Ratio |",
         "|---|---|---|---|"]
for k in floor:
    lines.append(f"| {k} | {floor[k]:.4f} | {fake[k]:.4f} | {fake[k] / floor[k]:.1f} |")
table = "\n".join(lines)
print(table)
with open("../results/exp1_table.md", "w") as f:
    f.write(table + "\n")

# Figure: signal, histogram, autocorrelation, waiting times.
fig, ax = plt.subplots(1, 4, figsize=(16, 3.2))
ax[0].plot(x_a[:300], label="A (real)")
ax[0].plot(x_b_matched[:300], label="B (matched histogram)", alpha=0.8)
ax[0].set(title="Heat flux", xlabel="frame")
ax[0].legend(fontsize=8)
bins = np.linspace(x_a.min(), x_a.max(), 50)
ax[1].hist(x_a, bins, histtype="step", density=True, label="A")
ax[1].hist(x_b_matched, bins, histtype="step", density=True, label="B")
ax[1].set(title="Histogram (identical)", yscale="log")
ax[2].plot(toy.acf(x_a), label="A")
ax[2].plot(toy.acf(x_b_matched), label="B")
ax[2].set(title="Autocorrelation", xlabel="lag (frames)")
ax[3].hist(np.diff(s_a), np.arange(0, 80, 2), histtype="step", density=True, label="A")
ax[3].hist(np.diff(s_b), np.arange(0, 80, 2), histtype="step", density=True, label="B")
ax[3].set(title="Time between departures", xlabel="frames")
fig.tight_layout()
fig.savefig("../results/exp1_histogram_vs_timing.png", dpi=120)
