# Exp 7 verdict

Change against the tuned noise size without a reward, as a ratio to the simulation's count (+0.10 = 10% of the simulation's count more). Interval: 95%, bootstrap over seeds (all resamples). Baseline means: strict 0.631, height 2 0.729, height 1 0.658, frozen 0.987, heat-flux W1 4.71e+03.

| Arm | Seeds | Strict | Height 2 | Height 1 | Frozen | Heat-flux W1 / baseline |
|---|---|---|---|---|---|---|
| shuffled | 0,1,2,3,4,5 | +0.087 (+0.007 to +0.174) | +0.076 (-0.004 to +0.158) | +0.078 (+0.001 to +0.156) | +0.211 (+0.001 to +0.474) | 1.19 |
| rise | 0,1,2,3,4,5 | -0.014 (-0.091 to +0.049) | -0.027 (-0.103 to +0.036) | -0.011 (-0.088 to +0.043) | +0.069 (-0.071 to +0.197) | 3.99 |
| riselocal | 0,1,2,3,4,5 | +0.029 (-0.070 to +0.124) | +0.045 (-0.040 to +0.122) | +0.049 (-0.036 to +0.129) | +0.147 (-0.124 to +0.419) | 1.19 |
| R3d (Exp 6) | 0,1,2,3,4,5 | +0.026 (-0.075 to +0.121) | +0.019 (-0.105 to +0.110) | +0.036 (-0.067 to +0.111) | +0.135 (-0.104 to +0.375) | 1.35 |

Per seed (strict / height 2):
- shuffled: s0 +0.193 / +0.207, s1 +0.059 / +0.086, s2 -0.038 / -0.006, s3 +0.079 / -0.003, s4 -0.020 / -0.048, s5 +0.251 / +0.219
- rise: s0 +0.056 / +0.056, s1 +0.070 / -0.011, s2 +0.035 / +0.069, s3 +0.014 / -0.050, s4 -0.076 / -0.026, s5 -0.182 / -0.199
- riselocal: s0 -0.085 / -0.113, s1 -0.149 / -0.059, s2 -0.015 / +0.033, s3 +0.090 / +0.122, s4 +0.128 / +0.125, s5 +0.203 / +0.164
- R3d (Exp 6): s0 +0.075 / +0.132, s1 +0.021 / +0.130, s2 +0.019 / -0.010, s3 -0.181 / -0.247, s4 -0.001 / -0.028, s5 +0.222 / +0.137

## Rules

- rise, main rule (6 seeds): does not pass (intervals above 0: False, False; larger than shuffled: False; heat flux ok: False)
- rise, first rule (seeds 0-2): does not pass
- riselocal, main rule (6 seeds): does not pass (intervals above 0: False, False; larger than shuffled: False; heat flux ok: True)
- riselocal, first rule (seeds 0-2): does not pass
