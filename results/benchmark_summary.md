Monte-Carlo runs: 30 seeds (0..29), mean ± std (median in brackets)

| Method | ATE RMSE [m] | ATE aligned [m] | Final pos. err [m] | Landmark RMSE [m] | #landmarks | DA accuracy | CPU time / run [ms] |
|---|---|---|---|---|---|---|---|
| Dead reckoning | 3.85 ± 1.55 (3.66) | 2.09 ± 0.97 (1.67) | 5.79 ± 3.20 (5.55) | 3.62 ± 1.56 (3.36) | 60.0 | – | 1 |
| EKF-SLAM | 1.04 ± 0.54 (0.90) | 0.54 ± 0.23 (0.47) | 0.59 ± 0.33 (0.54) | 0.50 ± 0.23 (0.45) | 60.0 | 100.0 % | 210 |
| EKF-SLAM (NN) | 1.63 ± 0.94 (1.59) | 1.01 ± 0.61 (0.96) | 1.53 ± 1.68 (0.85) | 1.51 ± 1.26 (0.77) | 69.4 | 96.1 % | 458 |
| EKF-SLAM (JCBB) | 1.76 ± 1.13 (1.58) | 1.09 ± 0.79 (0.90) | 2.07 ± 2.52 (0.87) | 1.57 ± 1.44 (0.89) | 67.3 | 95.1 % | 898 |
| Graph-SLAM | 0.40 ± 0.19 (0.36) | 0.14 ± 0.03 (0.14) | 0.48 ± 0.27 (0.48) | 0.44 ± 0.21 (0.38) | 60.0 | – | 100 |
| Pose graph (loop closures) | 0.65 ± 0.33 (0.55) | 0.30 ± 0.08 (0.29) | 0.84 ± 0.51 (0.77) | – | 0.0 | – | 34 |

Pose NEES (3 DoF), averaged over runs and time; 95% band for the run-average: [2.19, 3.94]
- EKF-SLAM: mean NEES 4.08, time steps inside band 52 %
- EKF-SLAM (NN): mean NEES 93.03, time steps inside band 38 %
- EKF-SLAM (JCBB): mean NEES 102.92, time steps inside band 36 %
- Graph-SLAM: mean NEES 3.19, time steps inside band 99 %

Graph-SLAM LM iterations: mean 5.4, max 7
Loop-closure edges per run: mean 40.0
