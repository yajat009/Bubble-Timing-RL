# Exp 7 verdict

Change against the tuned noise size without a reward, as a ratio to the simulation's count (+0.10 = 10% of the simulation's count more). Interval: 95%, bootstrap over seeds (all resamples). Baseline means: strict 0.631, height 2 0.729, height 1 0.658, frozen 0.987, heat-flux W1 4.71e+03.

| Arm | Seeds | Strict | Height 2 | Height 1 | Frozen | Heat-flux W1 / baseline |
|---|---|---|---|---|---|---|
| shuffled | 0,1,2 | +0.071 (-0.017 to +0.164) | +0.096 (+0.014 to +0.181) | +0.080 (-0.005 to +0.159) | +0.031 (-0.090 to +0.187) | 1.26 |
| rise | 0,1,2 | +0.054 (+0.039 to +0.067) | +0.038 (+0.004 to +0.067) | +0.036 (+0.006 to +0.063) | +0.167 (+0.052 to +0.269) | 1.02 |
| riselocal | 0,1,2 | -0.083 (-0.135 to -0.030) | -0.046 (-0.101 to +0.013) | -0.051 (-0.091 to -0.006) | -0.172 (-0.269 to -0.056) | 1.41 |
| R3d (Exp 6) | 0,1,2,3,4,5 | +0.026 (-0.075 to +0.121) | +0.019 (-0.105 to +0.110) | +0.036 (-0.067 to +0.111) | +0.135 (-0.104 to +0.375) | 1.35 |

Per seed (strict / height 2):
- shuffled: s0 +0.193 / +0.207, s1 +0.059 / +0.086, s2 -0.038 / -0.006
- rise: s0 +0.056 / +0.056, s1 +0.070 / -0.011, s2 +0.035 / +0.069
- riselocal: s0 -0.085 / -0.113, s1 -0.149 / -0.059, s2 -0.015 / +0.033
- R3d (Exp 6): s0 +0.075 / +0.132, s1 +0.021 / +0.130, s2 +0.019 / -0.010, s3 -0.181 / -0.247, s4 -0.001 / -0.028, s5 +0.222 / +0.137

## Rules

- rise, main rule (3 seeds, NOT COMPLETE): does not pass (intervals above 0: True, True; larger than shuffled: False; heat flux ok: True)
- rise, first rule (seeds 0-2): does not pass
- riselocal, main rule (3 seeds, NOT COMPLETE): does not pass (intervals above 0: False, False; larger than shuffled: False; heat flux ok: True)
- riselocal, first rule (seeds 0-2): does not pass
