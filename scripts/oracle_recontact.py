# Wall re-contact in oracle test T-B: does a just-detached bubble fall back by itself, or does a bubble on the wall grow into it? CPU, about a minute, no model run.
#   python scripts/oracle_recontact.py            reads results/oracle/oracle/raw_s*.pt (model masks), catalog events and results/oracle/recontact/sim_vapor128.npz
#                                                  (simulation masks, 4 x 4 block mean of dfun > 0, packed bits) -> results/oracle/recontact/summary.json and table.txt
# Same start, target and tracker as oracle_v2.py T-B. At the FIRST frame k <= 10 where the target's blob touches row 0, with "before" = frame k - 1:
#   merge       a separate blob that touched the wall at k - 1 (any size) lies under the target's blob at k: a wall bubble joined it
#   fall_back   no such blob, and the target's center moved down from k - 1 to k
#   unclear     no such blob, and its center did not move down: a bubble born under it within one frame, or a neck growing down, cannot be told apart at this frame spacing
# Every stored fallback10 flag (simulation and model) must be reproduced, or the script stops.
import glob, json, os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lifecycle as lc
KINDS, LIFT = ("fall_back", "merge", "unclear"), 10


def target(frame, column):
    """oracle_v2.pick(..., on_wall=False): the lowest off-wall blob within 6 columns."""
    _, sizes, rows, cols, wall = frame
    cand = [b for b in range(1, len(sizes)) if sizes[b] >= 4 and b not in wall and abs(cols[b] - column) <= 6]
    return min(cand, key=lambda b: rows[b]) if cand else None


def recontact(vapor, column, steps=LIFT):
    """None if there is no target; else {"kind": None or one of KINDS, "k": first contact frame, "wall_size": cells of the joining wall blobs, "gap": target's lowest row at k - 1, "down": center shift at k}."""
    labels = lc.Labels(vapor); current = target(labels[0], column)
    if current is None: return None
    for k in range(1, steps + 1):
        before, sizes_before, rows_before, _, wall_before = labels[k - 1]; now, sizes, rows, _, wall = labels[k]; mask = before == current
        hit = np.bincount(now[mask], minlength=len(sizes)); hit[0] = 0
        if hit.sum() == 0: hit = np.bincount(now[ndimage.binary_dilation(mask)], minlength=len(sizes)); hit[0] = 0
        if hit.sum() == 0 or sizes[hit.argmax()] < 4: break
        child = hit.argmax()
        if child in wall:
            joined = [b for b in set(np.unique(before[now == child])) - {0, current} if b in wall_before]
            down = float(rows[child] - rows_before[current])
            return {"kind": "merge" if joined else "fall_back" if down < 0 else "unclear", "k": k, "wall_size": int(sum(sizes_before[b] for b in joined)),
                    "gap": int(np.nonzero(mask)[0].min()), "down": down, "size": int(sizes_before[current])}
        current = child
    return {"kind": None, "k": None}


def main(folder="results/oracle"):
    import torch
    z = np.load(f"{folder}/recontact/sim_vapor128.npz"); sim = {t: np.unpackbits(z[f"v{t}"], axis=-1).astype(bool) for t in (97, 107)}; per, bad, checked = {}, 0, 0
    for path in sorted(glob.glob(f"{folder}/oracle/raw_s*.pt")):
        run = torch.load(path, weights_only=False)
        for r in run["rows"]:
            if r["test"] != "B" or r["sim"] is None or r["model"] is None: continue
            end = run["events"][r["event"]]["detach"] - 1 + r["j"]
            s = recontact(sim[r["twall"]][end:end + 36], r["column"]); m = recontact(np.unpackbits(r["vapor"])[:36 * 128 * 128].reshape(36, 128, 128).astype(bool), r["column"])
            for got, want in ((s, r["sim"]), (m, r["model"])): checked += 1; bad += got is None or (got["kind"] is not None) != want["fallback10"]
            per.setdefault((r["twall"], r["event"]), []).append((s, m, r["sim"], r["model"]))
    print(f"stored re-contact flags checked: {checked}, not reproduced: {bad}")
    if bad: sys.exit("STOP: masks or tracker differ from the GPU run")
    rng, summary = np.random.default_rng(0), {}
    for t in (97, 107):
        ev = [v for (w, _), v in per.items() if w == t]; ix = rng.integers(len(ev), size=(4000, len(ev)))
        for kind in ("any",) + KINDS + ("merge_at_1",):                # merge_at_1: merges already in the first predicted frame (added after seeing the first table)
            f = lambda q: float(q["kind"] is not None if kind == "any" else q["kind"] == "merge" and q["k"] == 1 if kind == "merge_at_1" else q["kind"] == kind)
            S = np.array([f(v[0][0]) for v in ev]); M = np.array([np.mean([f(x[1]) for x in v]) for v in ev]); ci = lambda a: [float(np.percentile(a[ix].mean(1), q)) for q in (2.5, 97.5)]
            summary[f"{t}/{kind}"] = {"events": len(ev), "sim": S.mean(), "sim_ci": ci(S), "model": M.mean(), "model_ci": ci(M), "diff": (M - S).mean(), "diff_ci": ci(M - S)}
            q = summary[f"{t}/{kind}"]; print(f"{t} {kind:10s} sim {q['sim']:.3f}  model {q['model']:.3f}  diff {q['diff']:+.3f} [{q['diff_ci'][0]:+.3f}, {q['diff_ci'][1]:+.3f}]  events {len(ev)}")
        for name, i in (("sim", 0), ("model", 1)):                     # descriptive: simulation counted once per event, model once per fork
            rows = [(x[i], x[i + 2]) for v in ev for x in (v[:1] if i == 0 else v)]
            for kind in (None,) + KINDS:
                g = [q for q in rows if q[0]["kind"] == kind]
                if g: print(f"    {name:5s} {str(kind):10s} n {len(g):3d}  rises within 30: {np.mean([c['rise30'] for _, c in g]):.2f}" + (f"  median frame {np.median([a['k'] for a, _ in g]):.0f}, lowest row before contact {np.median([a['gap'] for a, _ in g]):.0f}, center shift {np.median([a['down'] for a, _ in g]):+.2f} rows, joining wall blob {np.median([a['wall_size'] for a, _ in g]):.0f} cells" if kind else ""))
    json.dump(summary, open(f"{folder}/recontact/summary.json", "w"), indent=1, default=float)


if __name__ == "__main__": main()
