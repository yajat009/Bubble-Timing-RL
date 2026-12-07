# Experiment 5, step 4: one table and one figure for the matched comparison (CPU, seconds).
# Usage (from the repo root, after all exp5 jobs): python scripts/summarize_exp5_v2.py
# Reads results/posttrain/exp5/eval_*/eval_seeds.json.
# For each method: per training seed, the mean over its 4 evaluation rollouts; then mean +- std over training seeds.
# (Baselines: the 3 pretrained heads count as 3 seeds of "head", and the 3 rescaled heads as 3 seeds of "rescaled"; S alone and the noise baselines have one entry,
# so their spread is over evaluation rollouts only.)
# Win rule (fixed in the Nov 26 plan): a reward beats every baseline by more than 2 std on departure rate error and
# waiting-time W1 at both Twall 97 and 107, with a heat-flux histogram W1 at most 1.5 times the pretrained head's.
# Output: results/posttrain/exp5/summary.md and pareto.png
import glob, json, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/posttrain/exp5"
TWALLS = (97, 107)
per_seed = {}                     # method -> twall -> list of per-seed dicts (mean over evaluation rollouts)
simulation_rate = {}
for path in sorted(glob.glob(f"{OUT}/eval_*/eval_seeds.json")):
    data = json.load(open(path))
    for key, rows in data.items():
        twall, name = key.split("/", 1)
        if name == "simulation_rate":
            simulation_rate[int(twall)] = rows
            continue
        method = re.sub(r"_s\d$", "", name)          # head_s0, head_s1, head_s2 -> head
        means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        if len(rows) == 1 or method.startswith(("S", "noise")):
            means["_eval_std"] = {k: float(np.std([r[k] for r in rows])) for k in rows[0]}
        per_seed.setdefault(method, {}).setdefault(int(twall), []).append(means)

STATS = ["departure_rate", "waiting_times", "quiet_periods", "heat_flux_histogram", "vapor_fraction"]


def summary(method, twall, stat):
    seeds = per_seed[method][twall]
    values = [s[stat] if stat != "rate_error" else abs(s["departure_rate"] - simulation_rate[twall]) for s in seeds]
    if len(values) > 1:
        return float(np.mean(values)), float(np.std(values, ddof=1)), len(values)
    eval_std = seeds[0].get("_eval_std", {})
    return values[0], eval_std.get(stat if stat != "rate_error" else "departure_rate", float("nan")), 1


# Gate status. score.md exists only after the hand labels are scored (score_labels_v2.py); one row per kind of clip.
score_path = "results/exp1_labels/score.md"
if os.path.exists(score_path):
    passed = [line.rstrip(" |").endswith("yes") for line in open(score_path) if line.startswith(("| simulation", "| rollout"))]
    gate = "**Experiment 1 gate: " + ("passed.**" if len(passed) == 2 and all(passed) else
           "FAILED. The departure columns below are not valid until the detector is fixed.**")
else:
    gate = ("**Experiment 1 gate: PENDING (no hand labels yet). Every departure-rate and waiting-time number below, and the win "
            "rule, is provisional.** The heat-flux, quiet-period and vapor-fraction columns do not use the detector.")
lines = ["# Experiment 5: matched comparison", "", gate, "",
         "Mean +- std over training seeds (n = number of seeds; n = 1 shows the spread over evaluation rollouts).", ""]
for twall in TWALLS:
    lines += [f"## Twall {twall} (simulation: {simulation_rate.get(twall, float('nan')):.2f} departures per 100 frames)", "",
              "| Method | n | rate error | " + " | ".join(STATS) + " |", "|---" * (len(STATS) + 3) + "|"]
    for method in per_seed:
        if twall not in per_seed[method]:
            continue
        cells = [summary(method, twall, s) for s in ["rate_error"] + STATS]
        lines.append(f"| {method} | {cells[0][2]} | " + " | ".join(f"{m:.3g} +- {s:.2g}" for m, s, _ in cells) + " |")
    lines.append("")

# Baselines need no reward training: S alone, the pretrained heads, Gaussian noise and the rescaled heads.
baselines = [m for m in per_seed if m in ("S", "head", "rescaled") or m.startswith("noise")]
# Added on Dec 7, after the rule was fixed: one noise size tuned on the training files, and the event-weighted supervised head.
later = [m for m in per_seed if m in ("rescaledtuned", "event")]
lines += ["## Win rule", "", "Baselines of the fixed rule: " + ", ".join(baselines) + ". Stricter rule, added Dec 7: also "
          + (", ".join(later) or "(not run yet)") + ".", ""]
for reward, compare_with, rule in [(m, b, n) for m in per_seed if m not in baselines + later
                                   for b, n in ((baselines, "fixed rule"), (baselines + later, "stricter rule"))]:
    verdicts = []
    for twall in TWALLS:
        for stat in ("rate_error", "waiting_times"):
            m, s, _ = summary(reward, twall, stat)
            for b in compare_with:
                mb, sb, _ = summary(b, twall, stat)
                verdicts.append(m + 2 * max(s, sb) < mb)
        if "head" in per_seed:
            verdicts.append(summary(reward, twall, "heat_flux_histogram")[0] <= 1.5 * summary("head", twall, "heat_flux_histogram")[0])
    lines.append(f"- {reward}, {rule}: {'WIN' if all(verdicts) else 'no win'} ({sum(verdicts)} of {len(verdicts)} conditions met)")
table = "\n".join(lines)
print(table)
open(f"{OUT}/summary.md", "w").write(table + "\n")

fig, axes = plt.subplots(1, len(TWALLS), figsize=(6 * len(TWALLS), 4.5))
for ax, twall in zip(np.atleast_1d(axes), TWALLS):
    for method in per_seed:
        if twall in per_seed[method]:
            (x, xs, _), (y, ys, _) = summary(method, twall, "heat_flux_histogram"), summary(method, twall, "waiting_times")
            ax.errorbar(x, y, xerr=xs, yerr=ys, fmt="o", capsize=3, label=method)
    ax.set(title=f"Twall {twall}: lower left is better", xlabel="heat-flux histogram W1 (snapshot)",
           ylabel="waiting-time W1 (frames, timing)")
    ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/pareto.png", dpi=110)
