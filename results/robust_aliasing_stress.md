# Perceptual aliasing: 10 seeds per outlier ratio

Ladder building with 4 identical 40 m corridors, 2 laps, false loop closures between look-alike places. Odometry noise per 1 m step: σ = (3 cm, 2 cm, 0.3°).

## ATE RMSE [m], median (max) over seeds

| Method | 60 % | 70 % | 80 % |
|---|---|---|---|
| Odometry only | 1.74 (4.62) | 1.74 (4.62) | 1.74 (4.62) |
| LM (plain least squares) | 16.17 (16.88) | 16.09 (16.70) | 15.70 (16.02) |
| Huber | 14.25 (14.90) | 14.29 (14.63) | 14.17 (14.36) |
| DCS | 0.59 (14.79) | 14.79 (15.41) | 15.08 (15.44) |
| GNC-GM | 17.80 (18.21) | 17.90 (18.23) | 18.00 (18.20) |
| GNC-TLS (LS start) | 16.17 (18.24) | 17.78 (18.23) | 17.95 (18.20) |
| GNC-TLS (odometry start) | 0.41 (0.76) | 0.41 (0.76) | 18.05 (18.20) |

## RPE (10 steps) translation RMSE [m], median over seeds

| Method | 60 % | 70 % | 80 % |
|---|---|---|---|
| Odometry only | 0.142 | 0.142 | 0.142 |
| LM (plain least squares) | 2.187 | 2.224 | 2.291 |
| Huber | 1.654 | 1.756 | 1.864 |
| DCS | 0.125 | 0.374 | 0.381 |
| GNC-GM | 0.453 | 0.453 | 0.455 |
| GNC-TLS (LS start) | 0.441 | 0.444 | 0.456 |
| GNC-TLS (odometry start) | 0.110 | 0.110 | 0.457 |

## Runs with ATE < 1 m (success rate)

| Method | 60 % | 70 % | 80 % |
|---|---|---|---|
| Odometry only | 1/10 | 1/10 | 1/10 |
| LM (plain least squares) | 0/10 | 0/10 | 0/10 |
| Huber | 0/10 | 0/10 | 0/10 |
| DCS | 6/10 | 0/10 | 0/10 |
| GNC-GM | 0/10 | 0/10 | 0/10 |
| GNC-TLS (LS start) | 0/10 | 0/10 | 0/10 |
| GNC-TLS (odometry start) | 10/10 | 10/10 | 0/10 |

## Closures kept (weight ≥ 0.5): inliers kept / false kept, summed over seeds

| Method | 60 % | 70 % | 80 % |
|---|---|---|---|
| LM (plain least squares) | 990/990 · 1480/1480 | 990/990 · 2310/2310 | 990/990 · 3960/3960 |
| Huber | 905/990 · 1273/1480 | 901/990 · 2120/2310 | 908/990 · 3790/3960 |
| DCS | 393/990 · 45/1480 | 197/990 · 390/2310 | 171/990 · 799/3960 |
| GNC-GM | 591/990 · 818/1480 | 569/990 · 1366/2310 | 565/990 · 2370/3960 |
| GNC-TLS (LS start) | 648/990 · 691/1480 | 592/990 · 1456/2310 | 657/990 · 2775/3960 |
| GNC-TLS (odometry start) | 985/990 · 0/1480 | 985/990 · 0/2310 | 669/990 · 2857/3960 |

## CPU time per solve [s], median

| Method | 60 % | 70 % | 80 % |
|---|---|---|---|
| LM (plain least squares) | 0.08 | 0.07 | 0.08 |
| Huber | 0.49 | 0.46 | 0.54 |
| DCS | 0.81 | 0.77 | 1.07 |
| GNC-GM | 0.94 | 0.81 | 1.20 |
| GNC-TLS (LS start) | 0.53 | 0.51 | 0.70 |
| GNC-TLS (odometry start) | 0.52 | 0.52 | 0.87 |
