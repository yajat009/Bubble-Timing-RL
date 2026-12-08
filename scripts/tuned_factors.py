# Print the tuned noise factors (dfun, temperature, velx, vely): exp5_tuned_rescale.sbatch with the chosen alpha 0.75.
import json
import numpy as np
r = {int(k): v for k, v in json.load(open("results/diagnostics/heldout_residuals.json")).items()}
ratio = np.mean([np.array(r[t]["head_rms"]) / np.array(r[t]["true_rms"]) for t in (90, 98, 106)], axis=0)
print(" ".join(f"{(1 / x) ** 0.75:.4f}" for x in ratio))
