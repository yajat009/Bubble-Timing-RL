"""Toy boiling signal and timing statistics for the sanity checks.

The toy signal is a 1D wall heat flux. A bubble departure starts a short
heat-flux pulse. Between two pulses, the signal waits at a baseline value.
The waiting time between pulses sets the rhythm of the signal.

All times are in frames.
"""
import numpy as np

BASELINE = 1.0
NOISE = 0.05
PULSE_LEN = 8
# Heat-flux pulse after a departure: a fast rise, then an exponential decay.
PULSE = 1.0 * np.exp(-np.arange(PULSE_LEN) / 2.5)
# Ramp height of the visible clock. The ramp is full after CLOCK_LEN frames.
CLOCK_HEIGHT = 0.3
CLOCK_LEN = 60


def gamma_waits(rng, n, mean, shape):
    """Sample n integer waiting times from a gamma distribution.

    A large shape gives regular waits. Shape 1 gives exponential
    (memoryless) waits. Each wait is at least 1 frame.
    """
    w = rng.gamma(shape, mean / shape, size=n)
    return np.maximum(1, np.round(w)).astype(int)


def signal_from_waits(rng, waits, clock_visible=False, pulse=PULSE):
    """Build the heat-flux signal from a list of waiting times.

    Each cycle is one wait followed by one pulse. If clock_visible is True,
    the baseline rises slowly during the wait. The current value then shows
    the time since the last pulse, like a bubble that grows before it leaves.

    Returns the signal and the frame index where each pulse starts.
    """
    parts, starts, t = [], [], 0
    for w in waits:
        base = np.full(w, BASELINE)
        if clock_visible:
            base += CLOCK_HEIGHT * np.minimum(np.arange(w) / CLOCK_LEN, 1.0)
        parts += [base, BASELINE + pulse]
        t += w
        starts.append(t)
        t += len(pulse)
    x = np.concatenate(parts)
    x += NOISE * rng.standard_normal(x.size)
    return x, np.array(starts)


def w1(a, b, n_q=200):
    """Return the 1-Wasserstein distance between two 1D samples.

    The function compares the samples at n_q fixed quantile levels.
    """
    q = (np.arange(n_q) + 0.5) / n_q
    return np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q)))


def acf(x, max_lag=60):
    """Return the autocorrelation of x for lags 0 to max_lag."""
    x = x - x.mean()
    var = np.dot(x, x) / x.size
    return np.array([np.dot(x[: x.size - k], x[k:]) / x.size / var
                     for k in range(max_lag + 1)])


def event_average(x, starts, before=10, after=30):
    """Return the mean signal in a window around each event.

    Events too near the start or the end of x are not used.
    """
    ok = starts[(starts >= before) & (starts + after < x.size)]
    return np.mean([x[s - before: s + after] for s in ok], axis=0)


def detect_events(x, threshold=1.5):
    """Find upward crossings of a threshold. This is a simple departure detector."""
    above = x > threshold
    return np.flatnonzero(above[1:] & ~above[:-1]) + 1


def distances(x, starts, x_ref, starts_ref):
    """Compute the snapshot and timing distances between two signals.

    Returns a dictionary:
      hist   - 1-Wasserstein distance between the value histograms (snapshot).
      acf    - root-mean-square difference of the autocorrelations (rhythm).
      waits  - 1-Wasserstein distance between waiting-time distributions (event timing).
      resp   - root-mean-square difference of the event averages (event response).
    """
    return {
        "hist": w1(x, x_ref),
        "acf": np.sqrt(np.mean((acf(x) - acf(x_ref)) ** 2)),
        "waits": w1(np.diff(starts), np.diff(starts_ref)),
        "resp": np.sqrt(np.mean((event_average(x, starts)
                                 - event_average(x_ref, starts_ref)) ** 2)),
    }
