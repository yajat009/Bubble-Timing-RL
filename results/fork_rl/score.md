# Fork RL: locked score

**NO PASS**

- 1. RL better than contextual by at least delta = 0.0119: NO
- 2. paired 95% interval above 0: NO
- 3. sham does not beat contextual by the same rule: yes
- 4. guards within the margins: yes

| Contrast (positive = the second arm is better) | Error difference, paired 95% interval |
|---|---|
| contextual - RL (primary) | -0.0052 (-0.0112 to +0.0007) |
| contextual - sham | -0.0107 (-0.0164 to -0.0049) |
| sham - RL | +0.0054 (-0.0027 to +0.0135) |
| static - RL | -0.0049 (-0.0095 to -0.0004) |
| contextual - RL, without uncertain identities | +0.0031 (+0.0001 to +0.0061) |

| Arm | Primary error per seed | Rise within 30 frames | Uncertain identity | Heat-flux W1 | Vapor fraction error | Rising rate error |
|---|---|---|---|---|---|---|
| rl | 0.0708, 0.0793, 0.0566, 0.0462, 0.0740, 0.0660 | 0.219 | 0.45 | 2408 | 0.00511 | 1.409 |
| sham | 0.0791, 0.0945, 0.0683, 0.0492, 0.0730, 0.0612 | 0.208 | 0.52 | 2437 | 0.00543 | 0.974 |
| contextual | 0.0672, 0.0773, 0.0541, 0.0473, 0.0610, 0.0545 | 0.226 | 0.38 | 2651 | 0.00506 | 1.638 |
| static | 0.0695, 0.0784, 0.0534, 0.0423, 0.0627, 0.0568 | 0.226 | 0.28 | 2324 | 0.00455 | 2.031 |
