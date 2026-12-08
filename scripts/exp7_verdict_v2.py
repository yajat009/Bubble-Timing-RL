# Exp 7 (and Exp 6) verdict with the rules of analysis/NEXT_RUNS.md (CPU only, saved rollouts).
# Usage (from the repo root): PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts python scripts/exp7_verdict_v2.py --workers 8
# Each seed: mean over 4 rollouts per Twall, minus the tuned noise size without a reward (same pretrained head), averaged over Twall 97 and 107.
# Output: results/posttrain/exp7/verdict.md and .json
import argparse, glob, itertools, json, os, sys
from multiprocessing import Pool
import numpy as np
p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=8); args = p.parse_args()
sys.argv = sys.argv[:1]
import detect_departures as dd
from detector_checks_v2 import second_detector
from posttrain_common import DATA, reference_statistics, wasserstein_distance
from rising_bubbles import crossing_frames
W = "/pub/ynagaraj/bubble_posttrain/eval_rollouts"
MEASURES = ["strict", "height 2", "height 1", "frozen", "heat-flux W1"]
ARMS = {"shuffled": "eval_tuned_shuffled_s{}", "rise": "eval_tuned_rise_s{}", "riselocal": "eval_tuned_riselocal_s{}", "R3d (Exp 6)": "eval_tuned_R3d_s{}",
        "search (Exp 8B)": "eval_search_s{}", "search, shuffled": "eval_search_shuffled_s{}"}


def counts(vapor):
    rising = crossing_frames(vapor, (8, 16)); frozen = len(dd.find_departures(vapor, 0.1, cell=4)[0])
    saved = dd.WALL_ROWS, dd.MIN_AREA; dd.WALL_ROWS, dd.MIN_AREA = 1, saved[1] / 16      # as in rescore_rollouts_v2.py
    strict = len(second_detector(vapor)); dd.WALL_ROWS, dd.MIN_AREA = saved
    return np.array([strict, len(rising[16]), len(rising[8]), frozen]) / len(vapor)


def run(path):
    if isinstance(path, int):
        ref = reference_statistics(path, 1895, DATA, 1); return path, (counts(ref["vapor_128"]), ref["heat_flux"])
    z = np.load(path); return path, (counts(np.unpackbits(z["vapor_bits"])[:np.prod(z["shape"])].reshape(z["shape"]).astype(bool)), z["heat_flux"])


def baseline(seed, twall):
    return glob.glob(f"{W}/eval_rescaledtuned/Twall_{twall}_*_s{seed}_eval*.npz" if seed < 3 else f"{W}/eval_confirm_tuned_s{seed}/Twall_{twall}_*.npz")


if __name__ == "__main__":
    files = {}
    for s in range(6):
        for t in (97, 107):
            files["tuned", s, t] = baseline(s, t)
            for arm, folder in ARMS.items(): files[arm, s, t] = glob.glob(f"{W}/{folder.format(s)}/Twall_{t}_*.npz")
    with Pool(args.workers) as pool:
        got = dict(pool.imap_unordered(run, [97, 107] + sorted({f for v in files.values() for f in v})))

    def value(arm, s):                         # 5 measures, averaged over both Twall; None if the 8 rollouts are not all there
        rows = []
        for t in (97, 107):
            if len(files[arm, s, t]) != 4: return None
            sim, flux = got[t]
            rows.append(np.mean([np.append(got[f][0] / sim, wasserstein_distance(got[f][1], flux)) for f in files[arm, s, t]], axis=0))
        return np.mean(rows, axis=0)

    base = {s: value("tuned", s) for s in range(6)}
    lines = ["# Exp 7 verdict", "", "Change against the tuned noise size without a reward, as a ratio to the simulation's count (+0.10 = 10% of the simulation's count more). "
             "Interval: 95%, bootstrap over seeds (all resamples). Baseline means: " + ", ".join(f"{m} {np.mean([b[k] for b in base.values()]):.3g}" for k, m in enumerate(MEASURES)) + ".", "",
             "| Arm | Seeds | Strict | Height 2 | Height 1 | Frozen | Heat-flux W1 / baseline |", "|---|---|---|---|---|---|---|"]
    stats, out = {}, {}
    for arm in ARMS:
        seeds = [s for s in range(6) if value(arm, s) is not None]
        if not seeds: continue
        v = np.array([value(arm, s) for s in seeds]); d = v - np.array([base[s] for s in seeds])
        means = np.array([d[list(c)].mean(axis=0) for c in itertools.product(range(len(seeds)), repeat=len(seeds))])
        lo, hi = np.quantile(means, [.025, .975], axis=0); flux = v[:, 4].mean() / np.mean([base[s][4] for s in seeds])
        stats[arm] = d, lo, hi, flux; out[arm] = {"seeds": seeds, "change": d.tolist(), "low": lo.tolist(), "high": hi.tolist(), "flux": flux}
        lines.append(f"| {arm} | {','.join(map(str, seeds))} | " + " | ".join(f"{d[:, k].mean():+.3f} ({lo[k]:+.3f} to {hi[k]:+.3f})" for k in range(4)) + f" | {flux:.2f} |")
    lines += ["", "Per seed (strict / height 2):"] + [f"- {a}: " + ", ".join(f"s{s} {x[0]:+.3f} / {x[1]:+.3f}" for s, x in zip(out[a]["seeds"], out[a]["change"])) for a in out]
    lines += ["", "## Rules", ""]
    for arm in ("rise", "riselocal"):
        if arm not in stats or "shuffled" not in stats: continue
        (d, lo, hi, flux), control = stats[arm], stats["shuffled"][0]
        beats = all(d[:, k].mean() > control[:, k].mean() for k in (0, 1))
        lines.append(f"- {arm}, main rule ({len(d)} seeds{'' if len(d) == 6 and len(control) == 6 else ', NOT COMPLETE'}): {'helps' if lo[0] > 0 and lo[1] > 0 and beats and flux <= 1.5 else 'does not pass'} "
                     f"(intervals above 0: {lo[0] > 0}, {lo[1] > 0}; larger than shuffled: {beats}; heat flux ok: {flux <= 1.5})")
        if set(out[arm]["seeds"]) >= {0, 1, 2} and set(out["shuffled"]["seeds"]) >= {0, 1, 2}:
            f3 = np.mean([value(arm, s)[4] for s in range(3)]) / np.mean([base[s][4] for s in range(3)])
            ok = (d[:3, :2] > 0).all() and (d[:3, :2].mean(axis=0) > control[:3, :2].mean(axis=0)).all() and f3 <= 1.5
            lines.append(f"- {arm}, first rule (seeds 0-2): {'helps' if ok else 'does not pass'}")
    a, b = out.get("search (Exp 8B)"), out.get("search, shuffled")
    if a and b:
        both = [s for s in a["seeds"] if s in b["seeds"]]
        x = np.array([np.array(a["change"][a["seeds"].index(s)]) - np.array(b["change"][b["seeds"].index(s)]) for s in both])
        means = np.array([x[list(c)].mean(axis=0) for c in itertools.product(range(len(both)), repeat=len(both))]); lo = np.quantile(means, .025, axis=0); hi = np.quantile(means, .975, axis=0)
        better = all(np.mean([c[k] for c in a["change"]]) > 0 for k in (0, 1))
        lines.append(f"- Exp 8B, search minus shuffled search ({len(both)} seeds{'' if len(both) == 6 else ', NOT COMPLETE'}): strict {x[:, 0].mean():+.3f} ({lo[0]:+.3f} to {hi[0]:+.3f}), height 2 "
                     f"{x[:, 1].mean():+.3f} ({lo[1]:+.3f} to {hi[1]:+.3f}): {'the reward helps' if lo[0] > 0 and lo[1] > 0 and better and a['flux'] <= 1.5 else 'does not pass'} "
                     f"(better than the tuned noise size: {better}; heat flux ok: {a['flux'] <= 1.5})")
    print("\n".join(lines)); open("results/posttrain/exp7/verdict.md", "w").write("\n".join(lines) + "\n"); json.dump(out, open("results/posttrain/exp7/verdict.json", "w"), indent=1)
