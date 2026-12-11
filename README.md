# Bubble-Timing-RL

Final project for UCI EECS 195/221 (ML for Science, Fall 2026).

## Goal

We want to post-train a boiling emulator with a reward, so that its long rollouts have the right bubble-departure timing.

- **Emulator**: Bubbleformer-S, a transformer that predicts the next 5 frames of a boiling simulation from the previous 5 frames.
- **Data**: BubbleML 2.0, subcooled pool boiling, FC-72 fluid.
- **Departure**: the frame where a vapor bubble leaves the heater wall.
- **Main claim to test**: a timing-based reward lowers timing errors at a held-out wall temperature, with no loss in short-term accuracy.

This repository holds the feasibility checks, the post-training experiments (Exp 5-7), and the locked Fork RL test (no pass; `results/fork_rl/`).

## Layout

| Folder | Contents |
|---|---|
| `scripts/` | All code. Run every script from the repository root. |
| `results/v1/` | First results, on **BubbleML v1** (1.0 time units per frame). Kept for the record. They do not transfer directly to BubbleML 2.0. |
| `results/v2/` | Results on **BubbleML 2.0**, the project's data (0.1 time units per frame). See `results/v2/RESULTS.md`. |
| `analysis/` | Write-ups: what the results show, and the plan for the next tests. |

## Scripts

| Script | Dataset | Purpose |
|---|---|---|
| `scripts/download_bubbleml_v2.py` | 2.0 | Reads the 4 Bubbleformer fields of chosen files from Hugging Face. Saves a vapor mask and a 128 x 128 copy of the fields. |
| `scripts/detect_departures.py` | both | Finds the frames where bubbles leave the wall. |
| `scripts/download_bubbleml_v1.py` | v1 | Downloads the first N files of the BubbleML v1 archive. |
| `scripts/inspect_file_v1.py` | v1 | Prints the fields and key parameters of one v1 file. |
| `scripts/departure_probe_v1.py` | v1 | Tests whether 5 frames predict the time to the next departure. |
| `scripts/departure_probe_v2.py` | 2.0 | T3 probe: the same test with Bubbleformer's 4 fields and train/test split. |
| `scripts/departure_probe_median_baseline_v2.py` | 2.0 | Median baseline for the T3 probe. |
| `scripts/accuracy_check_v2.py` | 2.0 | Checks Bubbleformer's 1-10 frame accuracy against persistence, to rule out a setup error. |
| `scripts/bubbleformer_io.py` | 2.0 | Shared helpers: load the Bubbleformer checkpoint, conditioning values, read frames. |
| `scripts/run_gpu_tests_v2.sbatch` | 2.0 | One Slurm job that runs tests A-D below in order. |
| `scripts/rollout_starts_v2.py` | 2.0 | Test D: Bubbleformer rollouts from 4 more start frames, departures against the simulation. |
| `scripts/dwell_times_v2.py` | 2.0 | Test B: how long the simulation and the rollouts stay quiet or active, and a Markov check. |
| `scripts/window_sweep_v2.py` | 2.0 | Test C: does a window longer than 5 frames help predict the next departure? |
| `scripts/flow_matching_head.py` | 2.0 | Post-training: the flow-matching head (a small U-Net on the 128 x 128 grid) and its sampler. |
| `scripts/posttrain_common.py` | 2.0 | Post-training: rollouts with backbone and head, coarse statistics, reference statistics, rewards R2/R3/R4. |
| `scripts/download_fullres_v2.py` | 2.0 | Post-training: downloads full-resolution frames of the head-training files. |
| `scripts/prepare_head_data_v2.py` | 2.0 | Post-training: backbone predictions for the head-training windows, and the head scales. |
| `scripts/pretrain_head_v2.py` | 2.0 | Post-training: pretrains the head with flow matching on true frames. |
| `scripts/posttrain_v2.py` | 2.0 | Post-training: DiffusionNFT-style reward post-training of the head (R2, R3 or R4). |
| `scripts/eval_posttrain_v2.py` | 2.0 | Post-training: long evaluation rollout with a head, saved for `compare_rollout_timing_v2.py`. |
| `scripts/eval_seeds_v2.py` | 2.0 | Post-training: spread of the evaluation numbers over random seeds of the same head. |
| `scripts/posttrain_*.sbatch` | 2.0 | Post-training: Slurm jobs for download, data and pretraining, and one reward run with its evaluation. |
| `scripts/compare_rollout_timing_v2.py` | 2.0 | Rolls out the published Bubbleformer-S and compares its departure timing and heat flux with the simulation. |

## Result file names

| Pattern | Contents |
|---|---|
| `departure_frames_<file>.npy` | Frame numbers where at least one bubble departed. |
| `departure_events_<file>.npy` | Frame and x pixel of each departure (BubbleML 2.0 only). |
| `departure_plot_<file>.png` | Plot of the departures in one file. |
| `departure_probe_v2.*` | Results of the T3 departure probe. |
| `rollout_timing_<file>.*` | Comparison of a Bubbleformer rollout with the simulation. |

Raw `.log` files keep the labels that were printed when they ran, so they may use older names.

## Documents

| File | Contents |
|---|---|
| `analysis/CURRENT_RESULTS.md` | Check of every result and method risk, as of the BubbleML v1 results. |
| `analysis/TEST_PLAN.md` | What each upcoming test (T0-T7) must show, with pass criteria set before running. |
| `analysis/T0_DATA_ALIGNMENT.md` | BubbleML v1 vs 2.0, Bubbleformer's inputs, and first departure results on 2.0. |
| `results/v1/RESULTS.md` | The BubbleML v1 observability probe. |
| `results/v2/RESULTS.md` | Departures on all 17 BubbleML 2.0 files and the T3 probe. |

## Data

Data files are not in this repository.

- BubbleML 2.0: `/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D/` (source: `huggingface.co/datasets/hpcforge/BubbleML_2`).
- BubbleML v1: `/pub/ynagaraj/bubbleml/PoolBoiling-SubCooled-FC72-2D/` (source: S3 bucket `bubble-ml-simulations`).

## Setup

The node's V100 GPU needs the CUDA 12.6 build of PyTorch:

```
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
```

## Current work (Dec 10, 2026)

Results of the post-training experiments: `results/posttrain/RESULTS_EXP5_EXP6.md`. Audit of Bubbleformer-S and L: `results/posttrain/audit/audit_table.md`.
Fork RL (local policy with paired forks): plan in `analysis/FORK_RL.md`; it ran on an A100 and the locked test did not pass (`results/fork_rl/RESULTS.md`, `results/fork_rl/score.md`).
Next steps and the checked external audit: `future_work/`. Tests: `python tests/test_fork_rl.py`, `python tests/test_fork_score.py`, `python tests/test_posttrain_fixes.py`, and `scripts/test_*.py`.
Post-training (`scripts/posttrain_v2.py`): since Dec 10 its defaults fix five bugs from the external audit (`future_work/03_audit_claims_checked.md`); `--legacy` reproduces the calibration run and Exp 5-8. The table is in `scripts/posttrain_args.py`.

## Auto research with ARIS (Dec 11, 2026)

The next-steps plan in `future_work/` is set up to run with [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) skills in Claude Code, with a second model family as reviewer.

1. `bash tools/setup_aris.sh` links the experiment and review skills into `.claude/skills/` (not committed).
2. Register a reviewer once per machine: `codex login`, then `claude mcp add codex -s user -- python3 "$HOME/aris_repo/mcp-servers/codex-exec/server.py"`. Without Codex, use `manual-review` (see the script header).
3. Read `CLAUDE.md` (hard rules: locked result untouched, no report rewriting, GPU runs approved one by one), then `refine-logs/EXPERIMENT_PLAN.md`.
4. In Claude Code: `/experiment-bridge "refine-logs/EXPERIMENT_PLAN.md — human checkpoint: true"` for one milestone at a time, and `/auto-review-loop "<milestone> results — difficulty: hard"` after it.
