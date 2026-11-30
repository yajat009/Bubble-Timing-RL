# Departure counts per Twall, counting every departure event (several in one frame count separately).
# Usage (from the repo root; CPU, seconds): python scripts/departure_table_v2.py
# Reads results/v2/departure_events_Twall_<T>.npy (frame, x pixel per departure, from detect_departures.py).
# Writes results/v2/departure_table.md. It replaces the table in section 1 of results/v2/RESULTS.md, which counted
# each frame once and so missed 0-7% of departures.
import glob, re
import numpy as np

START = 100   # Bubbleformer skips the first 100 frames
rows = []
for path in glob.glob("results/v2/departure_events_Twall_*.npy"):
    twall = int(re.search(r"Twall_(\d+)", path).group(1))
    events = np.load(path)
    events = events[events[:, 0] >= START]
    frames = np.sort(events[:, 0])
    gaps = np.diff(frames)
    rows.append((twall, len(frames), len(np.unique(frames)), gaps.mean(), gaps.std() / gaps.mean()))
lines = ["# Departures per Twall, frames 100-2000 (every event counted)", "",
         "| Twall | Departures | Distinct frames (old count) | Mean interval (frames) | CV |", "|---|---|---|---|---|"]
for twall, n, n_frames, mean, cv in sorted(rows):
    lines.append(f"| {twall} | {n} | {n_frames} | {mean:.1f} | {cv:.2f} |")
table = "\n".join(lines)
print(table)
open("results/v2/departure_table.md", "w").write(table + "\n")
