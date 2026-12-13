# Bubble-Timing-RL

Code and results for **an event-rate audit of a neural boiling emulator, and attempts to repair it.**

Bubbleformer-S, a published transformer emulator of pool boiling, is about 3 times more accurate than persistence over the first frames, and at Twall 97 its heat-flux histogram is not distinguishable from the simulation. But in long rollouts it produces only 0.29-0.30 of the simulation's rising bubbles at Twall 97 and 0.54-0.63 at Twall 107. Reward post-training of a stochastic head (Experiments 5-7) and a pre-registered sequential RL test (Fork RL) did not restore the rises. Follow-up diagnostics place the deficit in the head's one-step shape correction (re-merging right after pinch-off) and in backbone drift.


## Setup

Python 3.11 and one NVIDIA GPU (V100, A30 or A100 were used). From the repository root:

```
pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
git clone https://github.com/HPCForge/Bubbleformer <BUBBLEFORMER>      # model code; its pip install fails, so use PYTHONPATH
export PYTHONPATH=<BUBBLEFORMER>:scripts
```

Run every script from the repository root (one exception: `oracle_paired.py`, see below).

CPU tests (no GPU, data or checkpoint needed; a CPU build of PyTorch is enough: `pip install numpy scipy h5py matplotlib torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple`):

```
export PYTHONPATH=scripts
python tests/test_fork_rl.py          # about 6 minutes on 4 CPU cores
python tests/test_fork_score.py
python tests/test_oracle.py
python tests/test_oracle_recontact.py
python tests/test_posttrain_fixes.py
python tests/test_pushforward.py
python tests/test_start_state.py      # needs more than 15 GB of RAM
python scripts/test_lifecycle.py
python scripts/test_gain_policy.py
python scripts/test_output_scale.py
```

## Data and checkpoints (not in this repository)

- **Data:** BubbleML 2.0, `PoolBoiling-Subcooled-FC72-2D`, from Hugging Face [`hpcforge/BubbleML_2`](https://huggingface.co/datasets/hpcforge/BubbleML_2) (one HDF5 file per wall temperature; 2,001 frames, 0.1 time units apart, 512 x 512). `python scripts/download_bubbleml_v2.py 97 107` (wall temperatures as arguments) reads the needed fields and saves a 128 x 128 copy and the vapor mask; `python scripts/download_fullres_v2.py 90 94 98 102 106 110` gets the full-resolution frames for head training (about 4.2 GB per file). Both write to the `OUT_DIR` set at the top of the script.
- **Checkpoints:** Hugging Face [`hpcforge/Bubbleformer`](https://huggingface.co/hpcforge/Bubbleformer), files `Bubbleformer-S-PB-Subcooled.ckpt` and `Bubbleformer-L-PB-Subcooled.ckpt`.
- **Splits (by wall temperature):** test 97 (Bubbleformer's validation file) and 107 (unseen by Bubbleformer); head training 90, 94, 98, 102, 106, 110 (development choices such as the tuned noise size use 94, 102, 110); extrapolation 85 and 117.

The Slurm scripts have the paths of the UCI HPC3 cluster (`/pub/ynagaraj/...`) at the top. Change `DATA`, `WORK`, the checkpoint path and the Python path there, or run the `python` lines inside them directly. Many Python scripts also default to these paths (`--data`, `--root`, `--ckpt`, `OUT_DIR`); pass your own.

## How to run the main experiments

| Step | Command | Output |
|---|---|---|
| Setup check: 1-10 frame accuracy vs persistence | `python scripts/accuracy_check_v2.py --ckpt <ckpt>/Bubbleformer-S-PB-Subcooled.ckpt --twall 97` | printed table |
| **Audit** (Result 1): 8-rollout ensemble per model and Twall | `sbatch scripts/audit_ensemble.sbatch S 97` (model S or L; Twall 85, 97, 107, 117) | `results/posttrain/audit/audit_<M>_<T>/` |
| Audit table and rising-bubble counts | `python scripts/audit_table_v2.py`, `python scripts/bubble_crossings_v2.py` | `results/posttrain/audit/audit_table.md`, `results/posttrain/crossings.md` |
| Detector validation (Exp 1) | clips: `python scripts/make_label_clips_v2.py --rollouts <Twall>:<tag> ...`; label: `python scripts/label_viewer_v2.py`; score: `python scripts/score_labels_v2.py` | `results/exp1_labels/score.md` |
| Head data and pretraining | `sbatch scripts/posttrain_download.sbatch`, then `sbatch scripts/posttrain_prepare.sbatch`, then `sbatch --array=0-2 scripts/exp5_pretrain.sbatch` | pretrained heads |
| **Reward post-training** (Exp 5) | `for R in R2 R3d R4; do for S in 0 1 2; do sbatch scripts/exp5_run.sbatch $R $S; done; done` | `results/posttrain/exp5/` |
| Tuned noise and Exp 6 | `sbatch scripts/exp5_tuned_rescale.sbatch`, then `sbatch scripts/exp6_run.sbatch R3d <seed>` | `results/posttrain/RESULTS_EXP5_EXP6.md` |
| Shuffled-reward control (Exp 7) | `sbatch scripts/exp7_run.sbatch <shuffled|rise|riselocal> <seed>`, then `python scripts/exp7_verdict_v2.py` | `results/posttrain/exp7/` |
| **Locked Fork RL test** (Result 3) | `bash scripts/fork_lambda.sh setup`, then `preflight`, `train`, `eval` (one GPU; see the header of the script) | evaluation files |
| Locked score (run once) | `python scripts/fork_score.py --root <folder with eval/ and reference_eval.npz>` (uses `results/fork_rl/frozen.json`) | `results/fork_rl/score.md` |
| Start-state test (deficit from true vs own states) | `python scripts/start_state_v2.py run --seed <s>`, then `python scripts/start_state_v2.py summary` (Lambda: `bash scripts/start_state_lambda.sh`) | `results/start_state/` |
| Oracle pinch-off and lift tests | `python scripts/oracle_v2.py catalog`, `run --seed <s>`, `summary`; then `cd results/oracle && python ../../scripts/oracle_paired.py > paired.txt` and, from the root, `python scripts/oracle_recontact.py` | `results/oracle/` |
| Head ablations (split head, fresh seeds, near-wall gate) | `sbatch scripts/split_head.sbatch`, `sbatch scripts/tv_seeds.sbatch`, `sbatch scripts/gate_dev.sbatch` then `sbatch scripts/gate_confirm.sbatch` | `results/split_head/`, `results/tv_seeds/`, `results/gate_dev/`, `results/gate_seeds/` |
| Pushforward fine-tuning (pilot, full run, final test) | `sbatch scripts/pushforward_pilot.sbatch`, `sbatch scripts/pushforward_full.sbatch`, `sbatch scripts/pushforward_final.sbatch`; scores: `python scripts/pushforward_score.py`, `python scripts/pushforward_final_score.py` | `results/pushforward/` |
| Tracker check against blind labels | clips: `python scripts/make_fate_clips_v2.py`; label: `python scripts/label_fates_v2.py`; score: `python scripts/score_fate_labels_v2.py` (needs `answer_key.json`, which is git-ignored and written by the clip step) | `results/tracker_labels/` |
| Kolmogorov flow control audit | run separately; its code is not in this repository (summary in the report, Section 9) | |

Since Dec 10 the post-training defaults fix five bugs found in a code review; `--legacy` reproduces Experiments 5-8 exactly as they ran. The flag table is in `scripts/posttrain_args.py`.

The large evaluation archives of the locked test (`fork_results.tar`, `fork_pack.tar`) are too large for git; the first digits of their SHA-256 hashes are in `results/fork_rl/RESULTS.md`.

## Where the results are

| Folder | Contents |
|---|---|
| `results/posttrain/` | Audit table (`audit/audit_table.md`), rising-bubble counts (`crossings.md`), Experiments 5-7 (`RESULTS_EXP5_EXP6.md`) |
| `results/exp1_labels/`, `results/exp1_second_labeler/` | Detector check against hand labels (failed) |
| `results/fork_rl/` | Locked Fork RL test: frozen rules, score (`score.md`), results PDF |
| `results/start_state/`, `results/oracle/` | Start-state and oracle pinch-off/lift tests |
| `results/split_head/`, `results/tv_seeds/`, `results/gate_dev/`, `results/gate_seeds/` | Head ablations |
| `results/pushforward/` | Training on own forecasts |
| `results/tracker_labels/` | Tracker check against blind labels |
| `results/diagnostics/`, `results/course_analyses/` | Detector, reward and ranking diagnostics |
| `results/v2/` | 1-10 frame accuracy check and the detector events used for head training |

Code is in `scripts/` (each script describes itself in its first lines) and CPU tests are in `tests/`. Slurm jobs write their logs as `slurm-*.out` in the folder they are submitted from.
