# Experiment Tracker

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| R000 | M0 | archive | locked results + SHA-256 manifest | — | checksums | MUST | TODO | CPU; files on HPC3 or old Lambda disk |
| R001 | M1 | tracker validation | `lifecycle` strict=True vs blind human labels | model + sim clips | P, R within 3 frames | MUST | TODO | Human labels only |
| R002 | M1 | noise crossings | same starts with / without noise | dev Twall | real departures vs fragments | MUST | TODO | CPU |
| R003 | M2 | departure catalog | simulation departures, neck and size trajectories | train Twall (calibration); 97/107 for start windows only | size, neck width, rise velocity | MUST | TODO | CPU; needs 512 x 512 data |
| R010 | M2 | start state | S from true windows | 97, 107 | F(30) by size | MUST | RUNNING | GPU; `scripts/start_state_v2.py`, head seeds 0–2 |
| R011 | M2 | start state | S from model parents (100/150/200) | 97, 107 | F(30) by size | MUST | RUNNING | GPU; same starts, times and fork noise as R010; parents rebuilt with the farm noise formula |
| R012 | M2 | oracle T-A | start 1–5 frames before pinch-off | 97, 107 | pinch within 10 frames | MUST | TODO | GPU |
| R013 | M2 | oracle T-B | start 1–3 frames after departure | 97, 107 | rise to 1 l_c, velocity | MUST | TODO | GPU; gate |
| R020 | M3 | control | no correction | 97, 107, 85 | locked F(t), size, heat flux | MUST | TODO | GPU |
| R021 | M3 | control | redistance only | 97, 107, 85 | same | MUST | TODO | GPU |
| R022–R024 | M3 | correction | neck rule h_c = 1, 1.5, 2 | 97, 107, 85 | same | MUST | TODO | GPU |
| R025–R026 | M3 | correction | size gate p75 / p90 / p95 | 97, 107, 85 | same | MUST | TODO | GPU |
| R030 | M4 | confirm | best rule, 3 head seeds | 97, 107, 85, 117 | same | MUST if R02x passes | TODO | GPU |
| R040 | M5 | RL preflight | timing choice changes F(30)? | dev | action gate | NICE | TODO | GPU |
| R041 | M5 | RL timing | when-to-correct policy vs fixed rule | 97, 107 | locked F(t) | NICE | TODO | GPU |
