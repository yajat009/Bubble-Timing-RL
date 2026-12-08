# Step 1 (HPC3, CPU): read every saved 128 x 128 evaluation mask once and write all events to ../events.json.
# Run from the repo root with PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts (see extract.sbatch). Reads only; changes no existing file.
# Event definitions are the repo's own: both() = frozen, strict, loose (rescore_rollouts_v2.py), crossing_frames() = rising (rising_bubbles.py).
# Two measurements need the bubble itself, not only the frame. They repeat the repo's loops and are checked against them with assert:
#   crossing area  - cells of the bubble at the frame in which crossing_frames() counts it (height 8 rows = 1 length unit);
#   attached time  - for each departure of the frozen detector: consecutive frames, back from the last attached frame, in which the
#                    bubble touches the wall. Backward link: largest overlap with the frame before. The chain ends when there is no parent,
#                    the parent is off the wall, or the parent itself departed (then this bubble grew from the stub it left).
#                    None if the chain reaches the first frame (true length unknown).
import glob, hashlib, json, os, re, sys
from multiprocessing import Pool
import numpy as np
from scipy import ndimage
sys.argv = sys.argv[:1]
import detect_departures as dd
from rescore_rollouts_v2 import both
from rising_bubbles import crossing_frames
from posttrain_common import reference_statistics, wasserstein_distance, FRAME_DT
ROLL, OUT, CACHE = "/pub/ynagaraj/bubble_posttrain/eval_rollouts", "results/course_analyses/events.json", "results/course_analyses/code/cache"
METHODS = {"SchaosV100", "SchaosA30", "ensS", "head", "R2", "R3d", "R4", "event", "rescaledtuned", "tuned+R3d", "tuned+R4"}


def crossing_areas(vapor, h=8):
    """crossing_frames() for one height, also returning the area of each counted bubble."""
    out, seen, before = [], [], None
    for t, frame in enumerate(vapor):
        labels, k = ndimage.label(frame)
        centers = np.array([(0, 0)] + ndimage.center_of_mass(frame, labels, range(1, k + 1)), dtype=float)
        sizes = np.bincount(labels.ravel(), minlength=k + 1)
        if before is not None:
            for b in range(1, k + 1):
                if sizes[b] < 4 or centers[b][0] < h: continue
                parents = before[0][labels == b]; parents = parents[parents > 0]
                if len(parents) == 0: continue
                if before[1][np.bincount(parents).argmax()][0] < h:
                    if not any(t - s <= 10 and abs(x - centers[b][1]) <= 8 for s, x in seen): out.append((t, int(sizes[b])))
                    seen = [(s, x) for s, x in seen if t - s <= 10] + [(t, centers[b][1])]
        before = labels, centers
    return out


def attached_times(vapor, cell=4):
    """(frame, attached frames or None) for each departure that find_departures(cell=4) keeps."""
    wall_rows, grow = max(1, round(dd.WALL_ROWS / cell)), max(1, round(dd.GROW / cell))
    blobs = [dd.label_blobs(f, wall_rows) for f in vapor]
    left, raw = set(), []                                    # left: (frame, label) of a wall bubble whose main body leaves in the next frame
    for t in range(1, len(vapor)):
        (prev, prev_wall), (labels, wall) = blobs[t - 1], blobs[t]
        for b in prev_wall:
            blob = prev == b
            if blob.sum() < dd.MIN_AREA / cell ** 2: continue
            over = labels[ndimage.binary_dilation(blob, iterations=grow) & (labels > 0)]
            if len(over) == 0: continue
            body = np.bincount(over).argmax()
            if body not in wall and (labels == body).sum() >= dd.KEEP_FRAC * blob.sum():
                left.add((t - 1, int(b))); raw.append((t, int(np.nonzero(blob)[1].mean()), int(b)))
    kept, seen = [], []
    for t, x, b in sorted(raw):
        if not any(t - s <= round(dd.DEBOUNCE_TIME / FRAME_DT) and abs(x - y) <= dd.DEBOUNCE_PX / cell for s, y in seen): kept.append((t, x, b))
        seen.append((t, x))
    assert [(t, x) for t, x, _ in kept] == [tuple(e) for e in dd.find_departures(vapor, FRAME_DT, cell=cell)[0]]
    out = []
    for t, _, b in kept:
        n, s, cur = 1, t - 1, b
        while True:
            if s == 0: n = None; break
            parents = blobs[s - 1][0][blobs[s][0] == cur]; parents = parents[parents > 0]
            if len(parents) == 0: break
            parent = int(np.bincount(parents).argmax())
            if parent not in blobs[s - 1][1] or (s - 1, parent) in left: break
            n, s, cur = n + 1, s - 1, parent
        out.append((t, n))
    return out


def run(item):
    twall, path = item
    cache = f"{CACHE}/{twall}_" + ("sim" if path is None else path[len(ROLL) + 1:].replace("/", "__")) + ".json"
    if os.path.exists(cache): return json.load(open(cache))
    ref = REF[twall]
    if path is None:
        vapor, flux, digest = ref["vapor_128"], ref["heat_flux"], "sim"
    else:
        z = np.load(path); bits = z["vapor_bits"]; digest = hashlib.sha1(bits.tobytes()).hexdigest()
        vapor, flux = np.unpackbits(bits)[:np.prod(z["shape"])].reshape(z["shape"]).astype(bool), z["heat_flux"]
    events, n = both(vapor)
    areas = crossing_areas(vapor)
    assert [t for t, _ in areas] == list(crossing_frames(vapor)[8])
    r = {"twall": twall, "path": path and path[len(ROLL) + 1:], "n": n, "sha1": digest, **{k: [int(t) for t in v] for k, v in events.items()},
         "rising": [int(t) for t, _ in areas], "crossing_area": [a for _, a in areas], "attached": attached_times(vapor),
         "heat_flux_w1": wasserstein_distance(flux, ref["heat_flux"]), "vapor_fraction": float(vapor.mean())}
    json.dump(r, open(cache + ".tmp", "w")); os.replace(cache + ".tmp", cache)
    print(cache, {k: len(r[k]) for k in ("frozen", "strict", "loose", "rising")}, flush=True)
    return r


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    for t in (97, 107): assert os.path.exists(f"/pub/ynagaraj/bubble_posttrain/reference_cache_v1/Twall_{t}_1895_1_0.pkl")   # only read it
    REF = {t: reference_statistics(t, 1895, n_samples=1) for t in (97, 107)}
    items = [(97, None), (107, None)]
    for f in sorted(glob.glob(f"{ROLL}/*/Twall_*.npz")):
        m = re.match(r"Twall_(97|107)_(.+)_eval\d+\.npz", os.path.basename(f))
        if m and "/alpha_" not in f and re.sub(r"_s\d$", "", m[2]) in METHODS: items.append((int(m[1]), f))
    out, bad = [], []
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as pool:
        jobs = [(i, pool.apply_async(run, (i,))) for i in items]
        for i, j in jobs:
            try: out.append(j.get())
            except Exception as e: bad.append((i, repr(e))); print("FAILED", i, repr(e), flush=True)
    json.dump(out, open(OUT, "w")); print(len(out), "done", len(bad), "failed")
