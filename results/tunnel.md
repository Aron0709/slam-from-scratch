# Degenerate tunnel: 10 seeds

80 m × 3 m tunnel between two 12 m halls, 360-beam lidar, 12 m range, σ_r = 2 cm; 160 of 194 poses inside the tunnel.
Degeneracy threshold on λ_min(JᵀJ): 10.0.

Mean ± std over seeds (|·| = absolute value per seed first).

| Method | ATE [m] | RPE 10 steps [m] | \|axial err\| at tunnel exit [m] | max \|axial err\| in tunnel [m] | reported σ_axial at exit [m] | \|axial err\| / σ | final pos. err [m] |
|---|---|---|---|---|---|---|---|
| Wheel odometry only | 1.730 ± 1.384 | 0.084 ± 0.007 | 0.356 ± 0.216 | 0.420 ± 0.207 | – | – | 3.240 ± 3.215 |
| Naive ICP fusion | 0.505 ± 0.198 | 0.154 ± 0.017 | 0.736 ± 0.496 | 0.890 ± 0.399 | 0.119 ± 0.000 | 6.186 ± 4.182 | 0.867 ± 0.492 |
| Degeneracy-aware, round 1 (eigenvector remap) | 0.419 ± 0.102 | 0.059 ± 0.008 | 0.222 ± 0.160 | 0.322 ± 0.158 | 0.247 ± 0.000 | 0.899 ± 0.648 | 0.750 ± 0.190 |
| Degeneracy-aware, round 2 (axial-translation remap) | 0.275 ± 0.122 | 0.059 ± 0.008 | 0.221 ± 0.160 | 0.320 ± 0.158 | 0.247 ± 0.000 | 0.896 ± 0.649 | 0.466 ± 0.290 |

## Lateral / longitudinal / heading error (round-1 vs round-2 degeneracy handling)

| Method | \|lateral err\| at exit [m] | signed lateral at exit [m] | lateral RMSE in tunnel [m] | \|axial err\| at exit [m] | \|heading err\| at exit [°] | heading RMSE in tunnel [°] |
|---|---|---|---|---|---|---|
| Wheel odometry only | 2.773 ± 2.715 | -0.526 ± 3.846 | 1.576 ± 1.212 | 0.356 ± 0.216 | 3.232 ± 3.372 | 2.758 ± 2.025 |
| Naive ICP fusion | 0.333 ± 0.213 | 0.123 ± 0.376 | 0.185 ± 0.094 | 0.736 ± 0.496 | 0.374 ± 0.355 | 0.307 ± 0.189 |
| Degeneracy-aware, round 1 (eigenvector remap) | 0.629 ± 0.188 | 0.500 ± 0.425 | 0.346 ± 0.107 | 0.222 ± 0.160 | 0.393 ± 0.360 | 0.509 ± 0.138 |
| Degeneracy-aware, round 2 (axial-translation remap) | 0.343 ± 0.216 | 0.128 ± 0.385 | 0.189 ± 0.100 | 0.221 ± 0.160 | 0.374 ± 0.355 | 0.307 ± 0.189 |

Steps flagged degenerate (aware): 148.0 ± 0.0 per run.
Seed 0: λ_min median 142.6 in the halls vs 2.31 in the tunnel interior (min 98.1 / max 3.74).
