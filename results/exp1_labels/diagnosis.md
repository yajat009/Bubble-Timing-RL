# Experiment 1: why the labels and the detector disagree (post hoc, 2026-12-07)

The result of record is score.md: FAIL for both kinds. Nothing here changes it. labels_blind_final.csv was frozen
before answer_key.json was copied to the Mac. Clips 00-03 were reviewed by an AI assistant after they were labeled, and their
labels were not changed (the review notes are not in this repository). Without those 4 clips the scores are almost the same.

| Clips | Matched | Detector only | Label only | Precision | Recall |
|---|---|---|---|---|---|
| simulation | 34 | 13 | 30 | 0.72 | 0.53 |
| rollout | 10 | 10 | 3 | 0.50 | 0.77 |

**Label only.** One simulation label is a double click (clip 23, frame 11, x 246). Rerunning the detector's lift-off
test on masks read back from the PNGs, with its size limit and repeat filter off, finds a lift-off at all 29 others:
- 19 are bubbles under the detector's 200-pixel minimum area. The labeling rule given to the labeler had no minimum size.
- 10 pass the size limit, so the likely cause is the repeat filter (same place within 10 frames).
For the rollouts: 1 small bubble, 1 likely repeat, 1 with no lift-off found.

**Detector only.** 3 events could not be labeled: two lie outside the columns shown (clip 00 x 7, clip 14 x 455) and one is
at frame 0 (clip 36). Without them precision is 0.74 (simulation) and 0.56 (rollout), still a fail.
An AI assistant looked at the other 20: all 12 simulation events look like real lift-offs that were not labeled; the 8 rollout
events are a mix of real lift-offs and noisy, ragged shapes. This look was not blind.

Limits: one labeler, about 35 minutes, no "unsure" marks. The PNG masks reproduce 54 of 62 visible detector events,
because the clips are cropped. Script: diagnose_disagreements.py (run from the repo root).
