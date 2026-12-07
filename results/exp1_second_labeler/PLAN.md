# Experiment 1, second labeler: plan written before their labels exist (2026-12-07)

Why: the first labeler (Yajat) says the first pass was fast and careless. That was said after seeing the failed score, so
both labelers are reported, and the second does not replace the first.

Labeler: someone who has not seen answer_key.json, the first labels, or the results. Same 40 clips. Their instructions
(INSTRUCTIONS.txt) keep the original rule and spell out cases it left open (any size, frame 0, joined bubbles, repeated lifts).

Scores to report, whatever they show:
1. Main: scripts/score_labels_v2.py unchanged (3 frames, 10 px, pass at 0.85 for precision and recall, for each kind).
2. Secondary: drop detector events the labeler could not see (frame 0, or x outside 88-424). Also drop labels of bubbles under
   200 pixels in the frame before lift-off, and labels within 10 frames and 10 px of an earlier one, because the detector
   excludes both by design. This tests the narrower claim "departures of larger bubbles, repeats merged". It was chosen
   after seeing the first result, so it is exploratory.
3. Agreement between the two labelers, with the same matching.

The detector and its thresholds stay as they are.
