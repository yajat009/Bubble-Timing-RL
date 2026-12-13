# Bubble-Timing-RL

Final project for UCI ML for Science (Fall 2026): **an event-rate audit of a neural boiling emulator, and attempts to repair it.**

Bubbleformer-S, a published transformer emulator of pool boiling, is about 3 times more accurate than persistence over the first frames, and at Twall 97 its heat-flux histogram is not distinguishable from the simulation. But in long rollouts it produces only 0.29-0.30 of the simulation's rising bubbles at Twall 97 and 0.54-0.63 at Twall 107. Reward post-training of a stochastic head (Experiments 5-7) and a pre-registered sequential RL test (Fork RL) did not restore the rises. Follow-up diagnostics place the deficit in the head's one-step shape correction (re-merging right after pinch-off) and in backbone drift.

- Report: see the course submission (PDF). Talk: `Rising bubbles audit talk` (PPTX).
- Everything is on `main`: the audit, Experiments 1-7, the locked Fork RL test, and the follow-up diagnostics (start-state and oracle tests, head ablations, pushforward fine-tuning). The one-page summary of the diagnostics is `future_work/06_summary_for_writeup.md`; their pre-registered rules are in `future_work/plans/EXPERIMENT_PLAN.md`.

## Setup

Python 3.11 and one NVIDIA GPU (V100, A30 or A100 were used). From the repository root:

```
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
git clone https://github.com/HPCForge/Bubbleformer <BUBBLEFORMER>      # model code; its pip install fails, so use PYTHONPATH
export PYTHONPATH=<BUBBLEFORMER>:scripts
```

Run every script from the repository root. CPU tests: `python tests/test_fork_rl.py`, `python tests/test_fork_score.py`, `python tests/test_posttrain_fixes.py`, and `python scripts/test_lifecycle.py` (also `test_gain_policy.py`, `test_output_scale.py`).

## Data and checkpoints (not in this repository)

- **Data:** BubbleML 2.0, `PoolBoiling-Subcooled-FC72-2D`, from Hugging Face `hpcforge/BubbleML_2` (one HDF5 file per wall temperature; 2,001 frames, 0.1 time units apart, 512 x 512). `python scripts/download_bubbleml_v2.py` reads the needed fields and saves a 128 x 128 copy and the vapor mask; `python scripts/download_fullres_v2.py` gets the full-resolution frames for head training.
- **Checkpoints:** Hugging Face `hpcforge/Bubbleformer`, files `Bubbleformer-S-PB-Subcooled.ckpt` and `Bubbleformer-L-PB-Subcooled.ckpt`.
- **Splits (by wall temperature):** test 97 (Bubbleformer's validation file) and 107 (unseen by Bubbleformer); development and head training 94, 102, 110; extrapolation 85 and 117.

The Slurm scripts have the paths of the UCI HPC3 cluster (`/pub/ynagaraj/...`) at the top. Change `DATA`, `WORK`, the checkpoint path and the Python path there, or run the `python` lines inside them directly.

## How to run the main experiments

| Step | Command | Output |
|---|---|---|
| Setup check: 1-10 frame accuracy vs persistence | `python scripts/accuracy_check_v2.py --ckpt <ckpt>/Bubbleformer-S-PB-Subcooled.ckpt --twall 97` | printed table |
| **Audit** (Result 1): 8-rollout ensemble per model and Twall | `sbatch scripts/audit_ensemble.sbatch S 97` (model S or L; Twall 85, 97, 107, 117) | `results/posttrain/audit/audit_<M>_<T>/` |
| Audit table and rising-bubble counts | `python scripts/audit_table_v2.py`, `python scripts/bubble_crossings_v2.py` | `results/posttrain/audit/audit_table.md`, `results/posttrain/crossings.md` |
| Detector validation (Exp 1) | clips: `python scripts/make_label_clips_v2.py`; label: `python scripts/label_viewer_v2.py`; score: `python scripts/score_labels_v2.py` | `results/exp1_labels/score.md` |
| Head data and pretraining | `sbatch scripts/posttrain_download.sbatch`, then `sbatch scripts/posttrain_prepare.sbatch`, then `sbatch --array=0-2 scripts/exp5_pretrain.sbatch` | pretrained heads |
| **Reward post-training** (Exp 5) | `for R in R2 R3d R4; do for S in 0 1 2; do sbatch scripts/exp5_run.sbatch $R $S; done; done` | `results/posttrain/exp5/` |
| Tuned noise and Exp 6 | `sbatch scripts/exp5_tuned_rescale.sbatch`, then `sbatch scripts/exp6_run.sbatch R3d <seed>` | `results/posttrain/RESULTS_EXP5_EXP6.md` |
| Shuffled-reward control (Exp 7) | `sbatch scripts/exp7_run.sbatch <shuffled|rise|riselocal> <seed>`, then `python scripts/exp7_verdict_v2.py` | `results/posttrain/` |
| **Locked Fork RL test** (Result 3) | `bash scripts/fork_lambda.sh setup`, then `preflight`, `train`, `eval` (one GPU; see the header of the script) | evaluation files |
| Locked score (run once) | `python scripts/fork_score.py --root <folder with eval/ and reference_eval.npz>` (uses `results/fork_rl/frozen.json`) | `results/fork_rl/score.md` |
| Start-state test (deficit from true vs own states) | `python scripts/start_state_v2.py` (Lambda: `bash scripts/start_state_lambda.sh`) | `results/start_state/` |
| Oracle pinch-off and lift tests | `python scripts/oracle_v2.py`, then `python scripts/oracle_paired.py` and `python scripts/oracle_recontact.py` | `results/oracle/` |
| Head ablations (split head, fresh seeds, near-wall gate) | `sbatch scripts/split_head.sbatch`, `sbatch scripts/tv_seeds.sbatch`, `sbatch scripts/gate_dev.sbatch` then `sbatch scripts/gate_confirm.sbatch` | `results/oracle/`, `results/tv_seeds/`, `results/gate_dev/` |
| Pushforward fine-tuning (pilot, full run, final test) | `sbatch scripts/pushforward_pilot.sbatch`, `sbatch scripts/pushforward_full.sbatch`, `sbatch scripts/pushforward_final.sbatch`; scores: `python scripts/pushforward_score.py`, `python scripts/pushforward_final_score.py` | `results/pushforward/` |
| Tracker check against blind labels | label: `python3 scripts/label_fates_v2.py`; score: `python scripts/score_fate_labels_v2.py` | `results/tracker_labels/` |
| Kolmogorov flow control audit | run separately; its code is not in this repository (summary in the report, Section 9) | |

Since Dec 10 the post-training defaults fix five bugs found in a code review (`future_work/03_audit_claims_checked.md`); `--legacy` reproduces Experiments 5-8 exactly as they ran. The flag table is in `scripts/posttrain_args.py`.

The large evaluation archives of the locked test (`fork_results.tar`, `fork_pack.tar`) are too large for git; their SHA-256 hashes are in `results/fork_rl/RESULTS.md`.

## Main results files

| File | Contents |
|---|---|
| `results/posttrain/audit/audit_table.md` | Audit of Bubbleformer-S and -L (rising count, heat flux, vapor fraction, bubble size) |
| `results/posttrain/RESULTS_EXP5_EXP6.md` | Experiments 5-7 |
| `results/fork_rl/RESULTS.md`, `results/fork_rl/score.md` | Locked Fork RL test (no pass), with the full results PDF |
| `analysis/FORK_RL.md` | The frozen plan of the locked test |
| `future_work/` | Literature review, checked outside audit, follow-up diagnostics (`04_step2_results.md`, `06_summary_for_writeup.md`) and their plans (`plans/`) |

## Repository layout

| Folder | Contents |
|---|---|
| `scripts/` | All code |
| `tests/` | CPU tests |
| `results/v1/`, `results/v2/` | Early feasibility checks on BubbleML v1 and 2.0 |
| `results/posttrain/` | Audit and Experiments 5-7 |
| `results/fork_rl/` | Locked RL test: frozen thresholds, preflight, logs, score |
| `results/exp1_labels/`, `results/exp1_second_labeler/` | Detector validation (failed) |
| `analysis/` | Plans and write-ups |

### All scripts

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


Raw `.log` files keep the labels that were printed when they ran, so they may use older names.
