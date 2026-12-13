# Plan: train the Bubbleformer-S backbone against its own drift (pushforward)

> **Outcome (Dec 13): the pilot said stop, and the full run (exploratory) fails all four pass rules.** Training on the model's own forecasts made bubbles too large and did not raise the rise rate. Results: [04_step2_results.md](04_step2_results.md), sections 8 and 9. Everything ran on free HPC3 GPUs. The text below is the plan as written before the runs.

Written Dec 12, 2026. **Yajat approved the free pilot on Dec 12. The full run needs a separate OK.** **Scope change, Dec 12 (11:41 PM PT): Yajat's write-up is due Sunday, so there is no full run and no extension. The pilot finishes, is scored once by the rules below, and is reported as preliminary (2 seeds).** The cost table below was too low: the pilot ran at about 1.8–2.6 s per step without disk stalls, so a full run would be about 28 (4,000 steps) or 51 (8,000) A30-hours, or about $31–41 or $54–71 on Lambda. The binding rules are Block 3P in `future_work/plans/EXPERIMENT_PLAN.md`; this page explains them. Statement types as in 01: **[Measured]**, **[Literature]**, **[Inference]**.

## Why training, and why this kind

- Four changes of the noise head (zero noise, no head, shape correction off everywhere, off near the wall) improve short forecasts and leave the model's own rollouts 0.07–0.15 below the simulation in F(30) ([04_step2_results.md](04_step2_results.md)) **[Measured]**.
- On the locked F(t) error (computed from the files of 04, same formula; lower is better) the backbone alone scores 0.020 from true states and 0.073 from its own rollouts, at Twall 97 and 107. The simulation's own continuation of the same windows scores 0.016, which is the sampling floor. So nearly all of the backbone's remaining error is drift **[Measured]**. These are two held-out Twall that were already explored in 04.
- Bubbleformer-S was trained for 250,000 steps on one forecast from a true state only, with no unrolling and no input noise. It has never seen its own output as input **[Measured, checkpoint and training code]**.
- Pushforward trains on exactly that: run the model a few forecasts ahead without gradients, then train the next forecast from that state. In a controlled Kolmogorov-flow study it moved an event deficit from -60% to -44%; on another system it gave no gain (sources in 01). Expect a partial gain **[Literature]**.

## What is trained

| Choice | Value | Reason |
|---|---|---|
| Weights | All of Bubbleformer-S (28.9 M), from the public checkpoint | Small enough for one 24 GB GPU (to be confirmed by the speed check). LoRA saves memory that is not short here and adds a rank to tune |
| Noise head | None during training and in the main score | The head was fitted to the old backbone's errors. Adding it would mix two changes. A refitted head is a later, separate step |
| Near-wall or shape-correction change | None | Both variants failed the rollout rule in 04 |
| Loss | The original one: relative L2 per field and frame, summed over fields | Keeps "pushforward" the only difference between the arms |
| Unroll | 1 or 2 forecasts (5 or 10 frames) without gradient, then one with gradient, so the trained frames end at most 15 frames after the true state | Forecasts lose half of their excess overlap with the simulation after about 17 frames (gate_dev files, training Twall). Beyond that the target is no longer the right answer for the state the model is in, and the loss rewards blur **[Measured / Inference]** |
| Share of unrolled samples | Rises from 0 to 50% over the first quarter; the rest stay one-step | Keeps one-step accuracy anchored |
| Optimizer | Lion, weight decay 0.1 (as the original), learning rate up to 1e-5 over 200 steps, then down to 1e-6 (cosine) | A fifth of the original peak, because the weights are already trained; the warm-up avoids a jolt from Lion's fixed-size first steps |
| Batch | 8, in the pilot and the full run | The full run must repeat the pilot's recipe exactly |

Two arms, same number of gradient steps, and the same target frames in the same order (for an unrolled sample, A1 starts 5 or 10 frames earlier):
- **A0:** plain one-step training continued. Shows what extra training alone does.
- **A1:** pushforward as above.

Oversampling of departure windows and a near-wall loss stay in reserve. They would only be added as a third arm after A1 has been read.

## Data

- **Fine-tuning:** Twall 90, 98, 106. The 512 x 512 files are on HPC3.
- **Development (all choices and the go / no-go):** Twall 94, 102, 110, the project's development split. The public checkpoint saw them in its original training, the fine-tune does not.
- **Final test, once, with everything frozen:** Twall 97 and 107. They were explored in 04, so they are no longer clean. Twall 85 and 117 would be, but their 512 x 512 files (about 4.2 GB each) are not on HPC3 and need Yajat's OK to download.

## Step 1: pilot (free HPC3 GPUs)

Two training seeds per arm, 4,000 steps. Before it, two checks that can stop it: (a) speed and memory over 200 steps with every sample unrolled twice, the worst case; (b) kill a run at step 200, resume it, and get exactly the same weights as an uninterrupted run.

Scored without the head on 24 new starts per development Twall (216 start / time pairs), from true states and from own rollouts of 100, 150 and 200 frames, next to the untouched checkpoint S. Numbers are pooled over the three Twall, the three times and the two seeds, as in 04; each Twall, time and seed is also shown. All arms run on the same GPU type.

**Conditions** (own rollouts unless stated, point estimates):
1. A1 minus A0 in F(30), all wall bubbles, is at least 0.04, and positive for both seeds.
2. A1 closes at least a third of the gap between S and the simulation in F(30), and its F(t) error is below that of S and A0.
3. Vapor share, median blob size and heat flux are each within 10% of the simulation or at least as close to it as S, pooled and at Twall 110 alone (earlier variants failed at the hot end), and F(30) is at most 0.05 above the simulation.
4. Short forecasts stay intact: F(30) from true states is at most 0.02 below A0, and the one-step loss is at most 5% above A0. The comparison is with A0, not S, because S was trained on these three Twall and the fine-tune was not.

| Result | Decision |
|---|---|
| Condition 3 or 4 fails | **Stop** |
| A0 alone closes a third of the gap and beats S on F(t) error | **Pause:** S was under-trained. That is a finding of its own; redesign before spending more, whatever A1 does |
| All four hold | **Go** to the full run |
| A1 minus A0 below 0.02, or the two seeds disagree in sign | **Stop** |
| Anything else (3 and 4 hold) | **One** extension of both arms to 8,000 steps, scored once by this table; anything but a go is then a stop |

The table is read from the top. The pilot is a screen: with two seeds the interval on A1 minus A0 will still be several hundredths wide, so a go is a reason to run the full test, not a result.

## Step 2: full run (only after a go, the tracker labels, and a separate approval)

Exactly the pilot's recipe and number of steps. A0 and A1, **five new training seeds each**. Then one test at Twall 97 and 107, and at 85 and 117 if their data is approved.

**Pass** needs all of:
1. Locked F(t) error from own rollouts: A1's mean is at most 0.036 (static arm 0.0605 minus about 2 delta), and A1 is better than A0, than S without the head, and than the static arm on the same starts. Each difference has a 95% interval that excludes 0.
2. A1 above A0 in F(30) from own rollouts at both 97 and 107, 95% interval above 0.
3. Condition 3 of the pilot at both Twall.
4. At 85 and 117: the same direction as rule 2 at both, and F(30) at most 0.05 above the simulation. Without these two Twall a pass is called "supportive, on explored Twall", never "confirmed".

Intervals are paired t intervals over the five training seeds, with a bootstrap over starts shown next to them; both must exclude 0. Three seeds would be too few for this, which is why the number is five.

The 0.036 bar is the one set in 01 before any of this work. It asks for about two thirds of the possible improvement, more than the literature suggests is likely. A run that meets rules 2 and 3 but misses the bar is reported as a partial improvement, not a pass.

## Cost

Estimates, not measurements. The anchor is the original training (250,000 steps of batch 16 in about 48 h on four A30s, so 0.17 s per sample on one A30). Pushforward adds about 25%. An A100 is taken as 1.5 to 2 times an A30.

| Step | Work | Free HPC3 | Lambda A100 at $1.99/h |
|---|---|---|---|
| Pilot | 4 trainings of 4,000 steps, 5 models scored | about 8 GPU-hours, $0 | not needed (about 5–7 h, $10–14) |
| Full run, 4,000 steps | 10 trainings, 11 models scored | about 20 GPU-hours, $0 | about 12–15 h, **$24–30** |
| Full run, if extended to 8,000 steps | the same | about 37 GPU-hours, $0 | about 21–26 h, **$42–52**; hard cap $60 |

**Recommendation:** use free HPC3 GPUs for both. Several jobs run side by side there, so it may even finish sooner than one Lambda machine. The price is interruptions: the free queue cancels jobs when paid ones arrive, which is why the resume check comes first. If Lambda is used, all arms of that comparison run there, because GPU types give slightly different results. Spent so far on this plan: about $9 of the $100 limit.

## What could go wrong

- **Blur.** Unrolled training can smooth bubbles away. Rule 3 (size, vapor) and the one-step loss are there to catch it.
- **Too short to cure drift.** Drift was measured after 100–200 frames, the unroll covers 10 and trains up to frame 15. If A1 helps at 100 frames and not at 200, that is the likely reason; the three times are scored separately.
- **Overfitting to three Twall.** The development Twall are not used for fine-tuning.
- **The tracker.** It is still not checked against human labels (step 1 of the plan). The pilot can run before that, because its arms share the tracker, but a blurrier model could still fool it. The labels must be done before the full run; if they change the tracker, the pilot files are rescored first.

## Needs Yajat

1. OK to write the training code and run the pilot on free HPC3 GPUs ($0).
2. Later, after a go: OK for the full run, and where.
3. One to two hours of labeling (`results/tracker_labels/`), before the full run.
4. OK to download Twall 85 and 117 to HPC3 (about 8.5 GB in total, from the BubbleML 2.0 dataset on Hugging Face) for a clean final test.
