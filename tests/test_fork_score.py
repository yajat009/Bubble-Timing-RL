# Synthetic evaluation files with a known answer (CPU, a minute): python tests/test_fork_score.py
import json, os, subprocess, sys, tempfile
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); F = np.linspace(0.01, 0.4, 30)


def case(p_rl, p_sham, flux=0.0):
    d = tempfile.mkdtemp(); os.makedirs(f"{d}/eval"); rng = np.random.default_rng(0)
    np.savez(f"{d}/reference_eval.npz", **{f"F_{t}_{k}": F for t in (97, 107) for k in range(3)}, **{f"n_{t}_{k}": 100 for t in (97, 107) for k in range(3)}, **{f"flux_{t}": np.linspace(0, 1, 500) for t in (97, 107)}, **{f"vapor_{t}": 0.03 for t in (97, 107)}, **{f"rate_{t}": 6.0 for t in (97, 107)})
    json.dump({"delta": 0.012, "size_edges": [21, 36], "margins": {"heat_flux_w1": 0.2, "vapor_fraction": 0.01, "rising_rate": 1.0}}, open(f"{d}/z.json", "w"))
    for s in range(6):
        for arm, p in (("rl", p_rl), ("sham", p_sham), ("contextual", 0.6), ("static", 0.5)):
            rows = []
            for i in range(1500):
                u = rng.random(); when = int(np.searchsorted(p * F, u)) + 1; rows.append({"path": i, "column": 50.0, "twall": (97, 107)[i % 2], "size": (15, 30, 60)[i % 3], "fate": "rise" if when <= 30 else "wall", "when": min(when, 30), "ambiguous": 0, "flux": rng.random(30) + (flux if arm == "rl" else 0), "vapor": np.full(30, 0.03), "rising": 1.8})
            torch.save({"rows": rows}, f"{d}/eval/{arm}_s{s}.pt")
    out = subprocess.run([sys.executable, "scripts/fork_score.py", "--root", d, "--frozen", f"{d}/z.json", "--out", f"{d}/score.md"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "scripts"}); assert out.returncode == 0, out.stderr
    return "**PASS**" in out.stdout


assert case(1.0, 0.6); print("RL fixes the curve: PASS, as it should")
assert not case(0.6, 0.6); print("RL equals contextual: no pass, as it should")
assert not case(1.0, 1.0); print("sham is as good as RL: no pass, as it should")
assert not case(1.0, 0.6, flux=1.0); print("RL breaks the heat flux: no pass, as it should")
