# Degenerate tunnel: 10 seeds

80 m × 3 m tunnel between two 12 m halls, 360-beam lidar, 12 m range, σ_r = 2 cm; 160 of 194 poses inside the tunnel.
Degeneracy threshold on λ_min(JᵀJ): 10.0.

Mean ± std over seeds (|·| = absolute value per seed first).

| Method | ATE [m] | RPE 10 steps [m] | \|axial err\| at tunnel exit [m] | max \|axial err\| in tunnel [m] | reported σ_axial at exit [m] | \|axial err\| / σ | final pos. err [m] |
|---|---|---|---|---|---|---|---|
| Wheel odometry only | 1.730 ± 1.384 | 0.084 ± 0.007 | 0.356 ± 0.216 | 0.420 ± 0.207 | – | – | 3.240 ± 3.215 |
| Naive ICP fusion | 0.505 ± 0.198 | 0.154 ± 0.017 | 0.736 ± 0.496 | 0.890 ± 0.399 | 0.119 ± 0.000 | 6.186 ± 4.182 | 0.867 ± 0.492 |
| Degeneracy-aware | 0.419 ± 0.102 | 0.059 ± 0.008 | 0.222 ± 0.160 | 0.322 ± 0.158 | 0.247 ± 0.000 | 0.899 ± 0.648 | 0.750 ± 0.190 |

Steps flagged degenerate (aware): 148.0 ± 0.0 per run.
Seed 0: λ_min median 142.6 in the halls vs 2.25 in the tunnel interior (min 98.1 / max 3.74).
