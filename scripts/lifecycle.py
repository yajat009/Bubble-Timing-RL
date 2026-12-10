# Wall-to-rise first passage: follow one bubble from the wall until its fate is known. Used by the fork reward, the CPU gates and the locked evaluation.
# Works on the 128 x 128 vapor mask (row 0 = wall, 8 rows = 1 length unit). No departure detector is used.
#
# A wall bubble: a connected vapor blob that touches row 0 and has at least MIN_CELLS cells. It is followed frame by frame by largest overlap. Fates:
#   rise      - off the wall with its center at or above RISE_ROW, and still off the wall CONFIRM frames later (adjudication)
#   absorbed  - merged into a blob in which it is less than half of the area
#   collapsed - vanished, or shrank below 4 cells
#   wall      - none of these within H frames (administrative censoring at H; this is the only censoring when H + CONFIRM frames exist)
# absorbed and collapsed are competing events: after them, this bubble can no longer rise. With all fates known up to H, the conditional cumulative incidence of
# rising is the fraction of bubbles that rose by frame t (the Aalen-Johansen estimate without censoring).
# ambiguous: 2 if the identity was really uncertain on the way: it merged with blobs of 50-100% of its own area, or split into two pieces of which the smaller has at least
# half of the larger one's area; 1 if it only took in smaller blobs or lost a smaller piece of at least 30% of its area (it stays the main body); 0 otherwise.
# (The first version had one flag for 1 and 2. It was split on Dec 8 after the first development run: 44% of the simulation's bubbles take in some smaller blob within 30 frames.)
#
# strict (Dec 10, off by default; the locked Fork RL test and its score used strict=False): during the CONFIRM frames after a rise, the default keeps "rise" even if the
# bubble vanishes or is absorbed into a larger off-wall blob, because those checks are skipped there. With strict=True, a bubble that vanishes, shrinks below 4 cells or is
# absorbed within the confirmation frames gets "collapsed" or "absorbed" at that frame instead. Use it for new evaluations; it changes F(t), so never for re-scoring the locked test.
import numpy as np
from scipy import ndimage

H, CONFIRM, RISE_ROW, MIN_CELLS = 30, 3, 8, 13        # 13 cells = 208 pixels, the size limit of the old detector


class Labels:
    """Blob labels, sizes and centers per frame, computed once."""

    def __init__(self, vapor):
        self.vapor, self.cache = vapor, {}

    def __getitem__(self, t):
        if t not in self.cache:
            labels, n = ndimage.label(self.vapor[t])
            sizes = np.bincount(labels.ravel(), minlength=n + 1)
            rows, cols = np.indices(labels.shape)
            center = lambda a: np.bincount(labels.ravel(), a.ravel(), n + 1) / np.maximum(sizes, 1)
            self.cache[t] = labels, sizes, center(rows), center(cols), set(np.unique(labels[0])) - {0}
        return self.cache[t]


def wall_bubbles(frame):
    """(label, size, column of the center) of each wall bubble in one Labels frame."""
    labels, sizes, _, cols, wall = frame
    return [(b, int(sizes[b]), float(cols[b])) for b in sorted(wall) if sizes[b] >= MIN_CELLS]


def follow(labels, t0, b, horizon=H, strict=False):
    """Fate of blob b of frame t0. Returns (fate, frames until it, ambiguous 0/1/2). Needs frames up to t0 + horizon + CONFIRM. strict: see the top of this file."""
    current, ambiguous, rise_at = b, 0, None
    for k in range(1, horizon + CONFIRM + 1):
        before, sizes_before = labels[t0 + k - 1][:2]
        now, sizes, rows, _, wall = labels[t0 + k]
        mask = before == current
        hit = np.bincount(now[mask], minlength=len(sizes)); hit[0] = 0
        if hit.sum() == 0:                                    # a small bubble can move by its own size: allow 1 cell
            hit = np.bincount(now[ndimage.binary_dilation(mask)], minlength=len(sizes)); hit[0] = 0
        if rise_at is not None and (hit.sum() == 0 or hit.argmax() not in wall):
            if k - rise_at >= CONFIRM:
                return "rise", rise_at, ambiguous
            if strict:                                        # the rise must survive the confirmation frames as its own bubble
                if hit.sum() == 0 or sizes[hit.argmax()] < 4:
                    return "collapsed", k, ambiguous
                child = hit.argmax()
                others = np.bincount(before[now == child], minlength=len(sizes_before)); others[[0, current]] = 0
                joined = np.flatnonzero(others >= 4)
                if len(joined) and sizes_before[current] < sizes_before[joined].sum():
                    return "absorbed", k, ambiguous
                current = child; continue
            if hit.sum() == 0:                                # it rose, then condensed within the confirmation time: it still rose
                return "rise", rise_at, ambiguous
            current = hit.argmax(); continue
        rise_at = None                                        # back on the wall: not a rise, go on
        if k > horizon:
            break
        if hit.sum() == 0 or sizes[hit.argmax()] < 4:
            return "collapsed", k, ambiguous
        child = hit.argmax()
        others = np.bincount(before[now == child], minlength=len(sizes_before)); others[[0, current]] = 0
        joined = np.flatnonzero(others >= 4)
        if len(joined):
            if sizes_before[current] < sizes_before[joined].sum():
                return "absorbed", k, ambiguous
            ambiguous = max(ambiguous, 2 if sizes_before[joined].sum() >= 0.5 * sizes_before[current] else 1)
        pieces = np.flatnonzero(hit); pieces = pieces[pieces != child]
        if len(pieces) and sizes[pieces].max() >= 0.3 * sizes_before[current]:
            ambiguous = max(ambiguous, 2 if sizes[pieces].max() >= 0.5 * sizes[child] else 1)
        current = child
        if child not in wall and rows[child] >= RISE_ROW:
            rise_at = k
    return "wall", horizon, ambiguous


def incidence(fates, horizon=H):
    """Cumulative incidence of rising at frames 1 ... horizon, from a list of (fate, frame, ...)."""
    times = np.array([f[1] if f[0] == "rise" else horizon + 1 for f in fates])
    return np.array([(times <= t).mean() for t in range(1, horizon + 1)]) if len(times) else np.full(horizon, np.nan)


def table(vapor, stride=10, horizon=H, columns=(22, 106), strict=False):
    """Fates of all wall bubbles over the heater at frames 0, stride, 2 stride, ... Rows: (frame, column, size, fate, when, ambiguous)."""
    labels, out = Labels(vapor), []
    for t in range(0, len(vapor) - horizon - CONFIRM, stride):
        for b, size, col in wall_bubbles(labels[t]):
            if columns[0] <= col < columns[1]:
                out.append((t, col, size, *follow(labels, t, b, horizon, strict)))
        for old in [k for k in labels.cache if k < t]:
            del labels.cache[old]
    return out
