# Bubble-Timing-RL

Small CPU sanity checks for the project "Aligning Generative PDE Emulators to
Temporal and Event Statistics". The checks use a 1D toy heat-flux signal, not
BubbleML data. They test three questions before we spend GPU time:

1. Can a snapshot statistic (a histogram) pass an emulator that has the wrong timing?
2. Can a timing reward teach timing to a Markovian emulator with a short input window?
3. How many bubble departures does one rollout need for a reliable timing statistic?

## Run

```bash
pip install -r requirements.txt
cd sanity
python exp1_histogram_vs_timing.py   # about 1 s
python exp2_markov_window.py         # about 2 min
python exp3_sample_size.py           # about 15 s
```

Each script writes a table and a figure to `results/`.

## Toy model

`sanity/toy.py` makes the signal. Each bubble departure starts a short
heat-flux pulse (8 frames). Between pulses, the signal stays at a baseline.
The time between pulses is the waiting time. The "real" process has regular
waits: a gamma distribution with a mean of 30 frames and a coefficient of
variation (CV, standard deviation divided by mean) of 0.22.

The timing statistics are the same as in the proposal:

- `acf`: autocorrelation of the heat flux (rhythm).
- `waits`: distribution of times between departures (event timing).
- `resp`: mean heat flux around each departure (event response).

`hist` is the snapshot statistic. All distribution distances are
1-Wasserstein (W1) distances.

## Results

### Check 1: same histogram, different timing

Signal B has memoryless departures every 10 frames on average. We then
give B exactly the values of the real signal A, in B's own time order. The
histograms are identical, but every timing statistic is far above the noise
floor (the distance between two samples of the real process).

| Statistic | Noise floor | Wrong rhythm | Ratio |
|---|---|---|---|
| hist | 0.0012 | 0.0000 | 0.0 |
| acf | 0.0077 | 0.1155 | 15 |
| waits | 0.2951 | 19.71 | 67 |
| resp | 0.0042 | 0.1060 | 25 |

Result: a histogram check cannot detect this error. The timing statistics detect it.

![check 1](results/exp1_histogram_vs_timing.png)

### Check 2: Markovian window and the timing reward

This check tests the teacher's concern. The toy emulator decides at each
frame whether the next departure starts. It uses a table of hazards (the
probability of a departure at this frame), indexed by what its input can
show about the time since the last pulse:

- **Hidden clock, window w:** the baseline does not change during the wait,
  so the model knows the elapsed time only while the last pulse is still in
  its window. After w frames, all inputs look the same.
- **Visible clock, window 5:** the baseline rises during the wait, like a
  bubble that grows before it leaves. One frame then shows the elapsed time.
- **Memory:** a latent counter keeps the elapsed time.

A table is the most flexible model for a given input. So the result shows
the best that any network with the same input can do. Training starts from a
memoryless model with the correct mean wait. Training uses group-relative
policy gradient (one scalar reward per rollout, as in ReAl and GRPO), 16
rollouts per group, 50 departures per rollout, and 600 updates.

| Model | Wait W1, start | Wait W1, R2 | Wait W1, R3 | Wait W1, likelihood fit | Hist W1, R3 |
|---|---|---|---|---|---|
| hidden, window 5 | 16.6 | 13.6 | 11.7 | 13.1 | 0.0121 |
| hidden, window 10 | 16.7 | 10.3 | 8.4 | 9.2 | 0.0128 |
| hidden, window 20 | 16.5 | 3.1 | 2.5 | 2.7 | 0.0005 |
| hidden, window 40 | 16.6 | 1.8 | 0.32 | 0.23 | 0.0006 |
| visible clock, window 5 | 16.3 | 2.4 | 0.32 | 0.19 | 0.0004 |
| memory (latent counter) | 16.5 | 2.8 | 0.41 | 0.18 | 0.0006 |

The noise of one 50-departure rollout is about 0.8 frames. The "likelihood
fit" column is the maximum-likelihood hazard table for each input. It shows
what the input allows. Full table: `results/exp2_table.md`.

Findings:

1. **The teacher's concern is correct for a hidden clock.** If the input
   window is shorter than the waiting time and the frames do not show the
   elapsed time, R3 cannot fix the timing. The error stays at 8 to 12
   frames, near the limit that the input allows.
2. **The concern does not apply when the state shows the clock.** With a
   visible clock, a window of 5 frames is enough. R3 then reaches the same
   result as the memory model. Thus the real question is not "Markovian or
   not". The question is whether the emulator's input frames contain the
   information that sets the next departure time.
3. **When the model cannot represent timing, R3 damages the histogram.** For
   windows 5 and 10, R3 increases the histogram error by about 10 times.
   This supports R4 (snapshot and timing together) and the never-rewarded
   metrics in the proposal.
4. **R2 gives some timing signal by accident.** A histogram computed on a
   short rollout is more stable for regular waits, so R2 rewards
   regularity. But R2 does not learn the correct shape: it makes the waits
   too peaked (see the left panel of the figure).

![check 2](results/exp2_markov_window.png)

### Check 3: number of departures per rollout

We compare the noise of each statistic (90th percentile of the distance for
a correct process) with the distance for two wrong processes that have the
same mean wait: "slightly wrong" (CV 0.45) and "memoryless" (CV 1.0).

| Departures | Wait noise | Slightly wrong | Memoryless | ACF noise | Slightly wrong | Memoryless |
|---|---|---|---|---|---|---|
| 10 | 3.5 | 5.0 | 14.2 | 0.073 | 0.089 | 0.110 |
| 20 | 2.8 | 4.8 | 15.0 | 0.052 | 0.075 | 0.100 |
| 50 | 1.8 | 5.1 | 15.7 | 0.036 | 0.071 | 0.098 |
| 100 | 1.2 | 4.9 | 16.3 | 0.025 | 0.066 | 0.095 |

Findings:

- The waiting-time statistic separates the slightly wrong process at about
  20 departures. The autocorrelation needs about 50.
- A large error (memoryless) is clear at 10 departures with both statistics.

![check 3](results/exp3_sample_size.png)

## What these checks do not show

- The toy is 1D and has one nucleation site. Real boiling has many sites,
  and their departures overlap.
- The checks do not tell whether Bubbleformer's 5-frame input shows the
  elapsed time. This depends on the data. After a departure, the thermal
  boundary layer regrows and the next bubble grows, which can act as a
  visible clock. But the simulator's preset nucleation wait time is a
  hidden timer.
- The toy pulse shape is fixed, so the event response cannot change
  independently of the timing.

## Next checks on real data

1. On one BubbleML 2.0 simulation, count the departures per rollout length.
   Check 3 says a rollout needs about 20 to 50 departures.
2. Fit a model that predicts the time to the next departure from the last 5
   frames. If this model is much worse than one that also gets the true
   elapsed time, the clock is hidden, and finding 1 of check 2 applies.
3. Check whether the measured waits mostly repeat the preset nucleation wait
   time.
