# Bubble-Timing-RL: rules for Claude Code and ARIS

This repo measures when Bubbleformer-S lets wall bubbles depart and rise in pool boiling (BubbleML 2.0, FC-72, subcooled), compared with the simulation. ARIS skills (`tools/setup_aris.sh`) run the next-steps plan in `future_work/` as a review loop. Read `future_work/README.md` and `refine-logs/FINAL_PROPOSAL.md` before starting any ARIS skill.

## Hard rules (every skill, every loop)

1. **The locked Fork RL result stays as it is.** Do not edit, re-run or re-score anything under `results/fork_rl/`, `scripts/fork_score.py`, `results/fork_rl/frozen.json` or the locked F(t) defaults in `scripts/lifecycle.py`. The result is: no pass, RL 0.0052 worse than the one-decision arm. New work may *read* these files and must report against the same metric (static F(t) error 0.0605, δ = 0.0119).
2. **Twall 97 and 107 are locked test data.** Calibrate thresholds (neck width, size gates) on training Twall (90, 94, 98, 102, 106, 110) only. `scripts/fork_dev_gates.py` refuses the test Twall; keep that guard.
3. **No paper rewriting.** The v4 report (Dec 10) is final. Do not run `paper-write`, `auto-paper-improvement-loop` or any skill that edits a report. Results go to `refine-logs/` and `results/<new folder>/`.
4. **GPU spending needs Yajat's go-ahead per run.** Approved provider: Lambda (1x A100 40 GB, about $1.99/hour in Dec 2026). Before starting an instance, state the run, the expected hours and the cost. The whole plan must stay under $100. Terminate (not just stop) the instance after each job: billing is per minute, and the Fork RL run idled for 4.5 of its 19.5 hours.
5. **New behavior goes behind a flag.** Existing scripts must reproduce Exp 5–8 and the locked test byte-for-byte with default arguments.
6. **Thresholds are proposals.** Every pass/kill rule in `refine-logs/EXPERIMENT_PLAN.md` is written down before its run and is not changed after seeing results.
7. **The reviewer must be a different model family from the executor.** If no external reviewer (Codex, Gemini via Antigravity, or `manual`) is reachable, stop and say so. Do not let Claude review its own work.

## ARIS settings

- executor: Claude Code
- reviewer: agy (Gemini via Antigravity; MCP `gemini-review` with `GEMINI_REVIEW_BACKEND=agy`, registered on Yajat's Mac Dec 11). Pass `— reviewer: agy` to every loop: without the MCP, ARIS falls back to Codex, which is not set up. Alternatives: `— reviewer: codex` once codex-cli ≥ 0.153 is on PATH, or `— reviewer: manual`.
- difficulty: hard
- MAX_ROUNDS: 4
- human checkpoint: true for any step that spends GPU money
- code_sync: git
- wandb: false

## Remote Server

- gpu: remote
- Provider: Lambda Cloud, 1x A100 40 GB PCIe. Launch from the Mac with the API key in `~/.lambda_api_key` (never print or commit it) and SSH key `yajat-mac` (`~/.ssh/id_ed25519`). The Mac has no GPU; it only launches and syncs. Terminate the instance when each job ends. Fill in when an instance is up, then delete again after termination:
  - SSH: `ssh ubuntu@<instance-ip>` (key-based)
  - Code directory: `~/Bubble-Timing-RL` (git clone of this repo, branch of the run)
  - Environment: `uv venv --python 3.11 ~/envs/bubble && uv pip install --python ~/envs/bubble/bin/python -r requirements.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple`
  - Locked-test inputs: upload `~/Desktop/fork_rl_lambda/fork_pack.tar` (1.7 GB, has a sha256 file: checkpoint, starts_*.npz, reference_*.npz, head_pretrained_s0–s5) and verify the checksum on the instance
  - Data: `python scripts/download_fullres_v2.py` (BubbleML 2.0 from Hugging Face, 512 x 512 fields); checkpoint `Bubbleformer-S-PB-Subcooled.ckpt` from the HPCForge Hugging Face model zoo (record the revision; the "live checkpoints" caveat cited in `future_work/02` is not on the current model card, so don't quote it)
  - Use `tmux new -d -s <run> '...'` for jobs; copy results back with `rsync` before terminating.
- Earlier runs used UCI HPC3 paths under `/pub/ynagaraj/`; those paths do not exist on Lambda.

## Data and metric facts that are easy to get wrong

- The backbone runs at 512 x 512. Tracking uses a 128 x 128 vapor mask (4 x 4 majority vote). Row 0 is the heated wall; 8 rows = 1 length unit; frames are 0.1 time units apart.
- The locked test started from the model's own states 100, 150 and 200 frames into a rollout (`fork_rl_v2.py farm`, `SNAPSHOTS = (20, 30, 40)`), not from simulation states.
- `lifecycle.table(..., strict=False)` is the locked default. New tracker validation uses `strict=True`.
- The departure detector never passed its labeling gate (best precision 0.70 on rollouts). Use the rising count and the lifecycle tracker, not the detector.
