# Count bubbles that rise past a height above the wall, on the 128 x 128 vapor mask. Shared by bubble_crossings_v2.py and the rewards.
# A crossing is a bubble whose center is at or above the height at frame t, while its parent (largest overlap at t-1) had its
# center below it. Crossings at the same place (8 cells) within 10 frames count once. Bubbles of at least 4 cells (64 pixels).
import numpy as np
from scipy import ndimage


def crossing_frames(vapor, heights=(8,)):
    """{height in coarse rows: list of crossing frames}. 8 rows = 1 length unit. vapor: (T, 128, 128) bool."""
    found, seen, before = {h: [] for h in heights}, {h: [] for h in heights}, None
    for t, frame in enumerate(vapor):
        labels, k = ndimage.label(frame)
        centers = np.array([(0, 0)] + ndimage.center_of_mass(frame, labels, range(1, k + 1)), dtype=float)
        sizes = np.bincount(labels.ravel(), minlength=k + 1)
        if before is not None:
            for b in range(1, k + 1):
                if sizes[b] < 4 or centers[b][0] < min(heights):
                    continue
                parents = before[0][labels == b]; parents = parents[parents > 0]
                if len(parents) == 0:
                    continue
                parent = before[1][np.bincount(parents).argmax()]
                for h in heights:
                    if parent[0] < h <= centers[b][0]:
                        if not any(t - s <= 10 and abs(x - centers[b][1]) <= 8 for s, x in seen[h]):
                            found[h].append(t)
                        seen[h] = [(s, x) for s, x in seen[h] if t - s <= 10] + [(t, centers[b][1])]
        before = labels, centers
    return found
