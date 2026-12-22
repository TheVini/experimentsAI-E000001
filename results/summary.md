| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| dense | 10 | 89.65 ± 0.23 | [89.49, 89.81] | 67 | 0 | 88.20 / 84.73 |
| hybrid | 10 | 87.71 ± 0.27 | [87.51, 87.90] | 73 | 0 | 84.36 / 76.24 |
| tropical | 10 | 85.75 ± 0.52 | [85.38, 86.12] | 86 | 0 | 80.96 / 73.27 |
| tropical_nonorm | 10 | 84.15 ± 0.45 | [83.83, 84.47] | 86 | 0 | 80.50 / 69.12 |

Difference vs `dense` (accuracy points; Welch; Holm over 3 comparisons; TOST margin ±1.0 pp)

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| tropical | -3.89 | [-4.28, -3.51] | -9.76 | 0.0000 | 0.0000 | 1.0000 | no |
| tropical_nonorm | -5.50 | [-5.84, -5.15] | -15.43 | 0.0000 | 0.0000 | 1.0000 | no |
| hybrid | -1.94 | [-2.18, -1.71] | -7.83 | 0.0000 | 0.0000 | 1.0000 | no |
