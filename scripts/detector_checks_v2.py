# Checks of the departure detector that need no hand labels (CPU only). They support Experiment 1; they do not replace it.
# Usage (from the repo root): PYTHONPATH=scripts python scripts/detector_checks_v2.py --workers 16
#                             PYTHONPATH=scripts python scripts/detector_checks_v2.py --only synthetic      (no data needed)
#
# 1. synthetic   - drawn bubbles with known departure frames, one scenario per known difficulty. Precision and recall.
#                  This tests the code against its own definition on simple shapes. Real bubbles are less regular.
# 2. second      - a second detector, written differently: it starts from each detached bubble, finds its parent in the
#                  frame before (overlap without growing the mask), and accepts it only if the bubble is still off the
#                  wall and higher CONFIRM frames later. It has no debounce. Agreement with the frozen detector on the
#                  simulations and on the rollouts. Both detectors read the same vapor mask and use the same definition
#                  of a departure, so agreement does not show that the definition matches what a person sees.
# 3. coarse      - the 128 x 128 detector (used by the rewards and by the Exp 5 tables) against the 512 x 512 one,
#                  event by event.
# 4. thresholds  - change one threshold at a time. The question is whether the rollout / simulation rate ratio changes,
#                  because that ratio carries the claims.
# Matching is the same as in score_labels_v2.py: within 3 frames and 10 pixels, closest first, one to one.
# This script never reads results/exp1_labels/.
# Output: results/diagnostics/detector_checks.md and .json
import argparse, json, os
from multiprocessing import Pool
import numpy as np
from scipy import ndimage
import detect_departures as dd

p = argparse.ArgumentParser()
p.add_argument("--data", default="/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D")
p.add_argument("--rollouts", nargs="+", default=["97:", "97:_L", "97:_head", "97:_R2s0", "97:_R3s0",
                                                 "107:_S", "107:_L", "107:_head", "107:_R2s0", "107:_R3s0"])
p.add_argument("--workers", type=int, default=4)
p.add_argument("--only", choices=["synthetic"], default=None)
p.add_argument("--out", default="results/diagnostics")
p.add_argument("--name", default="detector_checks")
args = p.parse_args()

FIRST, FRAME_DT, MAX_FRAMES, MAX_PX, CONFIRM = 105, 0.1, 3, 10, 5
DEFAULTS = {k: getattr(dd, k) for k in ("WALL_ROWS", "GROW", "MIN_AREA", "KEEP_FRAC", "DEBOUNCE_TIME")}
VARIANTS = {"frozen": {}, "WALL_ROWS 1": {"WALL_ROWS": 1}, "WALL_ROWS 4": {"WALL_ROWS": 4}, "GROW 3": {"GROW": 3},
            "GROW 9": {"GROW": 9}, "MIN_AREA 100": {"MIN_AREA": 100}, "MIN_AREA 400": {"MIN_AREA": 400},
            "KEEP_FRAC 0.15": {"KEEP_FRAC": 0.15}, "KEEP_FRAC 0.5": {"KEEP_FRAC": 0.5},
            "DEBOUNCE 0.5": {"DEBOUNCE_TIME": 0.5}, "DEBOUNCE 2": {"DEBOUNCE_TIME": 2.0}}


def to_coarse(vapor):
    """(T, Y, X) -> (T, Y/4, X/4): a coarse cell is vapor if more than half of it is vapor (as in posttrain_common.py)."""
    T, Y, X = vapor.shape
    return np.stack([f.reshape(Y // 4, 4, X // 4, 4).mean(axis=(1, 3)) > 0.5 for f in vapor])


def match(detected, truth):
    """Number of one-to-one matches within MAX_FRAMES and MAX_PX, and the signed frame errors (detected - truth)."""
    pairs = sorted((abs(a[0] - b[0]), abs(a[1] - b[1]), i, j) for i, a in enumerate(detected) for j, b in enumerate(truth)
                   if abs(a[0] - b[0]) <= MAX_FRAMES and abs(a[1] - b[1]) <= MAX_PX)
    used_i, used_j, errors = set(), set(), []
    for _, _, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i); used_j.add(j); errors.append(detected[i][0] - truth[j][0])
    return len(errors), errors


def coarse_events(vapor):
    return [(t, 4 * x + 1.5) for t, x in dd.find_departures(to_coarse(vapor), FRAME_DT, cell=4)[0]]


def second_detector(vapor):
    """Departures found backward from the detached bubble and confirmed by its rise. See the header."""
    def blobs(frame):
        labels, n = ndimage.label(frame)
        return labels, set(np.unique(labels[:dd.WALL_ROWS])) - {0}, np.bincount(labels.ravel(), minlength=n + 1)
    frames = [blobs(f) for f in vapor]
    events = []
    for t in range(1, len(frames) - CONFIRM):
        labels, wall, area = frames[t]
        before, wall_before, area_before = frames[t - 1]
        for b in range(1, len(area)):
            if b in wall or area[b] < dd.KEEP_FRAC * dd.MIN_AREA:
                continue
            mask = labels == b
            parents = before[mask]; parents = parents[parents > 0]
            if len(parents) == 0:
                continue
            parent = np.bincount(parents).argmax()
            if parent not in wall_before or area_before[parent] < dd.MIN_AREA or area[b] < dd.KEEP_FRAC * area_before[parent]:
                continue
            # Follow the bubble forward. If it vanishes (condenses) after leaving, it still left.
            height, current, ok = np.nonzero(mask)[0].mean(), mask, True
            for k in range(1, CONFIRM + 1):
                next_labels, next_wall, _ = frames[t + k]
                children = next_labels[current]; children = children[children > 0]
                if len(children) == 0:
                    break
                child = np.bincount(children).argmax()
                if child in next_wall:
                    ok = False; break
                current = next_labels == child
            else:
                ok = np.nonzero(current)[0].mean() > height
            if ok:
                events.append((t, float(np.nonzero(before == parent)[1].mean())))
    return events


# ---------------------------------------------------------------- 1. synthetic bubbles
def synthetic(scenario, seed, n_events=40, shape=(192, 256)):
    """Vapor mask with one bubble cycle after another at random places, and the list of true (frame, x)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    disk = lambda x, y, r: (xx - x) ** 2 + (yy - y) ** 2 <= r ** 2
    frames, truth = [], []
    for _ in range(n_events):
        r, x, grow, speed = rng.uniform(11, 24), rng.uniform(60, 196), rng.integers(8, 16), rng.uniform(2, 4)
        for k in range(grow):                                        # growth: a disk that sits on the wall
            size = r * (0.4 + 0.6 * (k + 1) / grow)
            f = disk(x, 0.8 * size, size)
            if scenario == "passing bubble":                         # a detached bubble rises past the wall bubble
                f = f | disk(x + size + 12, 16 + 5 * k, 9)
            if scenario == "merged pair":
                f = f | disk(x + 1.6 * size, 0.8 * size * 0.7, size * 0.7)
            frames.append(f)
        if scenario == "collapse at wall":                           # shrinks on the wall: no departure
            frames += [disk(x, 0.8 * r * s, r * s) for s in np.linspace(0.9, 0.1, 8)]
        else:
            truth.append((len(frames), x))
            bounce = int(rng.integers(1, 4)) if scenario == "bounce" else 0
            for k in range(30):
                y = r + 3 + speed * k
                if scenario == "bounce":                             # lifts, touches the wall again, then leaves
                    y = r + 3 if k == 0 else (0.95 * r if k <= bounce else r + 3 + speed * (k - bounce))
                size = r * (1 - 0.01 * k)
                f = disk(x, y, size)
                if scenario == "stub left":
                    f = f | (disk(x, 0, 0.4 * r) if k < 10 else False)   # about 8% of the area stays on the wall
                if scenario == "thin neck" and k == 0:               # one more frame joined to the wall by a 2-pixel neck
                    f = f | ((abs(xx - x) <= 1) & (yy <= y))
                if scenario == "merged pair":                        # the smaller partner stays on the wall and collapses
                    f = f | (disk(x + 1.6 * r, 0.56 * r * (1 - k / 12), 0.7 * r * (1 - k / 12)) if k < 12 else False)
                frames.append(f)
            if scenario == "thin neck":
                truth[-1] = (truth[-1][0] + 1, x)
        frames += [np.zeros(shape, bool)] * 12
    return np.array(frames), truth


SCENARIOS = ["clean", "stub left", "thin neck", "bounce", "passing bubble", "merged pair", "collapse at wall"]


def run_synthetic(scenario):
    vapor, truth = synthetic(scenario, seed=SCENARIOS.index(scenario))
    found = {"512 grid": dd.find_departures(vapor, FRAME_DT)[0], "128 grid": coarse_events(vapor), "second": second_detector(vapor)}
    return scenario, {"true": len(truth), **{k: {"found": len(v), "matched": match(v, truth)[0]} for k, v in found.items()}}


# ---------------------------------------------------------------- 2-4. real files
def load(source):
    twall, tag = source
    if tag == "simulation":
        return np.load(f"{args.data}/Twall_{twall}_vapor.npy", mmap_mode="r")[FIRST:]
    return np.load(f"{args.data}/Twall_{twall}_rollout{tag}_vapor.npy", mmap_mode="r")


def run_real(job):
    source, what = job
    vapor = np.asarray(load(source))
    if what == "coarse":
        events = coarse_events(vapor)
    elif what == "second":
        events = second_detector(vapor)
    else:
        for k, v in {**DEFAULTS, **VARIANTS[what]}.items():
            setattr(dd, k, v)
        events = dd.find_departures(vapor, FRAME_DT)[0]
        for k, v in DEFAULTS.items():
            setattr(dd, k, v)
    print(source, what, len(events), flush=True)
    return source, what, [(int(t), float(x)) for t, x in events], len(vapor)


if __name__ == "__main__":
    ratio = lambda a, b: f"{a / b:.2f}" if b else "-"
    lines = ["# Detector checks that need no hand labels", "",
             "**Status: Experiment 1 (hand labels) is pending.** These checks support the detector; they do not replace the labels.",
             f"Matches: within {MAX_FRAMES} frames and {MAX_PX} px, one to one.", "",
             "## 1. Drawn bubbles with known departure frames", "",
             "Cells: precision / recall (departures found).", "",
             "| Scenario | True departures | 512 grid | 128 grid | Second detector |", "|---|---|---|---|---|"]
    with Pool(args.workers) as pool:
        synth = dict(pool.map(run_synthetic, SCENARIOS, chunksize=1))
        for s, r in synth.items():
            cells = [f"{ratio(r[k]['matched'], r[k]['found'])} / {ratio(r[k]['matched'], r['true'])} ({r[k]['found']})"
                     for k in ("512 grid", "128 grid", "second")]
            lines.append(f"| {s} | {r['true']} | " + " | ".join(cells) + " |")
        output = {"synthetic": synth}
        if args.only != "synthetic":
            rolls = [(int(s.split(":", 1)[0]), s.split(":", 1)[1]) for s in args.rollouts]
            sources = [(t, "simulation") for t in sorted({t for t, _ in rolls})] + rolls
            events, n_frames = {}, {}
            for source, what, ev, n in pool.imap_unordered(run_real, [(s, w) for w in ["second", "coarse", *VARIANTS] for s in sources]):
                events[source, what], n_frames[source] = ev, n
            label = lambda s: f"{s[0]} {s[1].strip('_') or 'S'}"
            lines += ["", "## 2 and 3. Agreement with the frozen 512 x 512 detector on real files", "",
                      "Precision: share of the frozen detector's events that the other detector also finds. Recall: share of the "
                      "other detector's events that the frozen detector finds.", "",
                      "| Source | Frozen | Second detector | Precision | Recall | 128 grid | Precision | Recall |", "|---" * 8 + "|"]
            pooled = {}
            for s in sources:
                frozen, row = events[s, "frozen"], []
                for other in ("second", "coarse"):
                    m, n_f, n_o = match(frozen, events[s, other])[0], len(frozen), len(events[s, other])
                    row += [str(n_o), ratio(m, n_f), ratio(m, n_o)]
                    kind = "simulation" if s[1] == "simulation" else "rollout"
                    pooled.setdefault((kind, other), np.zeros(3, int)); pooled[kind, other] += [m, n_f, n_o]
                lines.append(f"| {label(s)} | {len(frozen)} | " + " | ".join(row) + " |")
            for kind in ("simulation", "rollout"):
                a, b = pooled[kind, "second"], pooled[kind, "coarse"]
                lines.append(f"| **all {kind}s** | {a[1]} | {a[2]} | {ratio(a[0], a[1])} | {ratio(a[0], a[2])} | "
                             f"{b[2]} | {ratio(b[0], b[1])} | {ratio(b[0], b[2])} |")
            lines += ["", "## 4. One threshold changed at a time", "",
                      "Simulation columns: departures per 100 frames. Rollout columns: rate divided by the simulation's rate with the same thresholds.", "",
                      "| Setting | " + " | ".join(label(s) for s in sources) + " |", "|---" * (len(sources) + 1) + "|"]
            rate = lambda s, w: 100 * len(events[s, w]) / n_frames[s]
            for w in [*VARIANTS, "second", "coarse"]:
                cells = [f"{rate(s, w):.2f}" if s[1] == "simulation" else f"{rate(s, w) / rate((s[0], 'simulation'), w):.2f}" for s in sources]
                lines.append(f"| {w} | " + " | ".join(cells) + " |")
            output["events"] = {f"{label(s)} / {w}": ev for (s, w), ev in events.items()}
    table = "\n".join(lines)
    print(table)
    os.makedirs(args.out, exist_ok=True)
    open(f"{args.out}/{args.name}.md", "w").write(table + "\n")
    json.dump(output, open(f"{args.out}/{args.name}.json", "w"))
