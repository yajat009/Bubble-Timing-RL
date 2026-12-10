# Find the frames where a bubble leaves the heater wall, using the vapor region of one BubbleML file.
# Usage (from the repo root): python scripts/detect_departures.py <path to .hdf5> [output folder]
# The .hdf5 file itself is not needed if <name>_vapor.npy exists next to it.
# Writes departure_frames_<name>.npy (one frame number per departure frame), departure_events_<name>.npy
# (frame and x pixel of each departure), and departure_plot_<name>.png
# to results/v2 for BubbleML 2.0 files (they have a .json) or results/v1 otherwise.
import os, sys, json, numpy as np   # h5py: imported below, only when an .hdf5 file is read
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

WALL_ROWS = 2    # a vapor blob that touches the bottom 2 pixel rows is attached to the heater
GROW = 6         # pixels. A bubble moves between frames, so we match it to the next frame with a grown (dilated) mask.
MIN_AREA = 200   # pixels. Smaller wall blobs are short-lived nucleation spots, not bubbles.
KEEP_FRAC = 0.3  # a detached blob counts as the same bubble only if it keeps at least this share of the area
DEBOUNCE_TIME = 1.0  # time units. A new event within this time of an earlier event at the same place is the same departure.
DEBOUNCE_PX = 10     # pixels. "The same place" means within this x distance.


def label_blobs(frame, wall_rows=WALL_ROWS):
    """Label each connected vapor region (blob). Return the label image and the labels of blobs on the wall."""
    labels, _ = ndimage.label(frame)
    wall_labels = np.unique(labels[:wall_rows][labels[:wall_rows] > 0])
    return labels, wall_labels


def find_departures(vapor, frame_dt, cell=1):
    """Find departures in a vapor mask of shape (T, Y, X).

    frame_dt is the time between frames, in time units. It sets the debounce window.
    cell is the size of one grid cell in 512 x 512 pixels: 1 for the full grid, 4 for a 128 x 128 grid.
    The pixel thresholds are scaled by cell, so a coarse grid gives a fast, approximate detector.
    Returns (departures, n_raw): a list of (frame, x pixel) after the debounce,
    and the number of raw events before the debounce. x is in cells of the given grid.
    """
    wall_rows = max(1, round(WALL_ROWS / cell))
    grow = max(1, round(GROW / cell))
    min_area = MIN_AREA / cell ** 2
    debounce_px = DEBOUNCE_PX / cell
    debounce_frames = round(DEBOUNCE_TIME / frame_dt)
    # A departure at frame t means: a bubble was attached to the wall at frame t-1,
    # and at frame t its main body is off the wall. The main body is the blob that overlaps
    # the old bubble the most.
    # - Small stubs left on the wall after the bubble lifts off do not count against the departure.
    # - If the main body is much smaller than the old bubble, the bubble collapsed or broke up.
    #   We do not count that as a departure.
    events = []  # (frame, x pixel)
    prev_labels, prev_wall_labels = label_blobs(vapor[0], wall_rows)
    for t in range(1, len(vapor)):
        labels, wall_labels = label_blobs(vapor[t], wall_rows)
        for blob_label in prev_wall_labels:
            blob = prev_labels == blob_label
            if blob.sum() < min_area:
                continue
            overlapping = labels[ndimage.binary_dilation(blob, iterations=grow) & (labels > 0)]
            if len(overlapping) == 0:
                continue
            main_body = np.bincount(overlapping).argmax()
            if main_body not in wall_labels and (labels == main_body).sum() >= KEEP_FRAC * blob.sum():
                events.append((t, int(np.nonzero(blob)[1].mean())))
        prev_labels, prev_wall_labels = labels, wall_labels

    # At fine frame spacing (0.1 time units) a bubble can hover at the wall: it touches, lifts by one row,
    # and touches again. Each lift looks like a departure. Keep only the first event of such a sequence.
    # An event is dropped if any earlier event (kept or dropped) is within DEBOUNCE_PX in x and
    # debounce_frames in time, so a bubble that bounces many times still gives one departure.
    kept, seen = [], []
    for t, x in sorted(events):
        if not any(t - seen_t <= debounce_frames and abs(x - seen_x) <= debounce_px for seen_t, seen_x in seen):
            kept.append((t, x))
        seen.append((t, x))
    return kept, len(events)


if __name__ == "__main__":
    PATH = sys.argv[1] if len(sys.argv) > 1 else "/pub/ynagaraj/bubbleml/PoolBoiling-SubCooled-FC72-2D/Twall-100.hdf5"
    NAME = os.path.basename(PATH).replace(".hdf5", "")
    VAPOR_CACHE = PATH.replace(".hdf5", "_vapor.npy")  # vapor mask, bool (T, Y, X). Saved because reading dfun from the HDF5 file is slow.
    if os.path.exists(VAPOR_CACHE):
        vapor = np.load(VAPOR_CACHE)
    else:
        import h5py
        with h5py.File(PATH) as f:
            vapor = f["dfun"][()] > 0
        np.save(VAPOR_CACHE, vapor)
    T = len(vapor)

    # Time between saved frames. BubbleML 2.0 files have a .json with the time range; BubbleML v1 files do not (1.0 per frame).
    meta = PATH.replace(".hdf5", ".json")
    FRAME_DT = 1.0
    if os.path.exists(meta):
        j = json.load(open(meta))
        FRAME_DT = (j["t_final"] - j["t_initial"]) / (T - 1)
    OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else ("results/v2" if os.path.exists(meta) else "results/v1")  # run from the repo root

    events, n_raw = find_departures(vapor, FRAME_DT)
    print(f"frame spacing {FRAME_DT} time units; debounce {round(DEBOUNCE_TIME / FRAME_DT)} frames: {n_raw} raw events -> {len(events)} departures")
    np.save(f"{OUT_DIR}/departure_events_{NAME}.npy", np.array(events))  # (frame, x pixel) per departure, for per-site analysis
    times = np.array(sorted({t for t, _ in events}))  # keep each frame once, even if several bubbles leave in it
    print(NAME)
    print(f"{len(events)} departure events in {len(times)} distinct frames, T={T}")
    print("frames:", times.tolist())
    intervals = np.diff(times)
    print("inter-departure intervals:", intervals.tolist())
    print(f"interval mean={intervals.mean():.2f} median={np.median(intervals):.1f} min={intervals.min()} max={intervals.max()}")
    np.save(f"{OUT_DIR}/departure_frames_{NAME}.npy", times)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].imshow(vapor[:, 0, :].T, origin="lower", aspect="auto", cmap="gray_r", extent=[0, T, 0, vapor.shape[2]])
    ax[0].vlines(times, 0, vapor.shape[2], colors="r", lw=0.6, alpha=0.6)
    ax[0].set(title="wall-row vapor (black) + departures (red)", xlabel="frame", ylabel="x pixel")
    ax[1].plot(vapor.mean(axis=(1, 2))); ax[1].vlines(times, 0, vapor.mean(), colors="r", lw=0.6)
    ax[1].set(title="vapor fraction", xlabel="frame")
    ax[2].hist(intervals, bins=range(1, intervals.max() + 2)); ax[2].set(title="inter-departure interval", xlabel="frames")
    plt.tight_layout(); plt.savefig(f"{OUT_DIR}/departure_plot_{NAME}.png", dpi=110)
