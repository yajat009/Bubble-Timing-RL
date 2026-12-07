# X7: does the pretrained head ever produce the right departure rate? (CPU, seconds)
# Usage (from the repo root): python scripts/reward_support_v2.py
# A reward can mostly reweight rollouts that the head already produces. If no pretrained rollout comes near the simulation's
# rate, the reward has little to select. Reads the evaluation rollouts of Exp 5 (1,895 frames; 3 heads x 4 rollouts per Twall).
# "Near" = within 20% of the simulation's rate. z = (simulation - mean) / std over rollouts: how far out the target lies.
# Caveats: 12 rollouts per Twall; training uses other wall temperatures and 1,000-frame rollouts; the frozen detector.
# Output: results/diagnostics/reward_support.md
import glob, json, re
import numpy as np
lines = ["# How often do rollouts land near the simulation's departure rate?", "",
         open("results/posttrain/GATE_STATUS.md").read().strip(), "", "Rates are divided by the simulation's rate (1 = right).", "",
         "| Twall | Method | Rollouts | Mean | Std | Lowest | Highest | Within 20% | z of the simulation |", "|---" * 9 + "|"]
rows, sim = {}, {}
for path in sorted(glob.glob("results/posttrain/exp5/eval_*/eval_seeds.json")):
    for key, value in json.load(open(path)).items():
        twall, name = key.split("/", 1)
        if name == "simulation_rate":
            sim[twall] = value
        else:
            rows.setdefault((int(twall), re.sub(r"_s\d$", "", name)), []).extend(r["departure_rate"] for r in value)
for (twall, method), rates in sorted(rows.items()):
    x = np.array(rates) / sim[str(twall)]
    if len(x) > 1:
        lines.append(f"| {twall} | {method} | {len(x)} | {x.mean():.2f} | {x.std(ddof=1):.2f} | {x.min():.2f} | {x.max():.2f} | "
                     f"{(abs(x - 1) <= 0.2).sum()} of {len(x)} | {(1 - x.mean()) / x.std(ddof=1):.1f} |")
print("\n".join(lines)); open("results/diagnostics/reward_support.md", "w").write("\n".join(lines) + "\n")
