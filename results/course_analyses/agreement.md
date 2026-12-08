# 3. Detector against people, and people against people

## Method

- Exp 1 clips. Match within 3 frames and 10 px, closest first, one to one (the rule of `score_labels_v2.py`). Only rows marked `departure` count. F1 = 2 x matched / (events in A + events in B).
- 95% interval: bootstrap over clips. Detector: the frozen 512 x 512 detector, events from `answer_key.json`.
- The matched counts agree with `two_label_sets.md` (it gives precision and recall, not F1).
- Set 1: Yajat, a quick pass. Set 2: a person clicked through the clips, as reported by Yajat; it is not confirmed that they worked without seeing set 1 or the results.

| Clips | A vs B | Clips (n) | Events A | Events B | Matched | Matched / A | Matched / B | F1 | 95% (clips) |
|---|---|---|---|---|---|---|---|---|---|
| simulation | set 1 vs set 2 | 20 | 64 | 67 | 48 | 0.75 | 0.72 | **0.73** | [0.67, 0.79] |
| simulation | detector vs set 1 | 20 | 47 | 64 | 34 | 0.72 | 0.53 | **0.61** | [0.51, 0.71] |
| simulation | detector vs set 2 | 20 | 47 | 67 | 43 | 0.91 | 0.64 | **0.75** | [0.68, 0.82] |
| rollout | set 1 vs set 2 | 20 | 13 | 17 | 9 | 0.69 | 0.53 | **0.60** | [0.43, 0.79] |
| rollout | detector vs set 1 | 20 | 20 | 13 | 10 | 0.50 | 0.77 | **0.61** | [0.40, 0.77] |
| rollout | detector vs set 2 | 20 | 20 | 17 | 14 | 0.70 | 0.82 | **0.76** | [0.55, 0.92] |

## What it shows

- **Measured:** F1 between the detector and set 2 (0.75 simulation, 0.76 rollout) is about the same as, or higher than, F1 between the two label sets (0.73, 0.60). Difference, 95% over clips: simulation [-0.05, +0.09], rollout [-0.14, +0.36].
- **Measured:** against set 1 the detector is worse than set 2 is on simulation clips (0.61 against 0.73; difference [-0.21, -0.03]), and not distinguishable on rollout clips.
- **Interpretation:** the two label sets disagree with each other about as much as the detector disagrees with set 2. Part of the failed gate is therefore an unclear definition of a departure, not only detector error.
- **Limit:** this does not pass the gate (precision and recall of 0.85). Rollout clips hold only 13 to 20 events, and the independence of set 2 is not confirmed.
