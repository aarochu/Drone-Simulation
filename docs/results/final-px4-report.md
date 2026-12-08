# Ball-catch benchmark: suite `final` on `px4`

Suite hash `006d044140515e30`, 250 cases. Plant fit `5f6364d86e25`, forecast checkpoint `5cae5fca3150a411`.

## Catch rate by condition

| Controller | All | clean | delay | dropout | shifted_drag | combined |
|---|---|---|---|---|---|---|
| ballistic | 18.0% | 36.0% | 26.0% | 28.0% | 0.0% | 0.0% |
| ppo-plain-s3 | 8.4% | 12.0% | 16.0% | 14.0% | 0.0% | 0.0% |
| ppo-plain-s7 | 7.2% | 10.0% | 12.0% | 14.0% | 0.0% | 0.0% |
| ppo-plain-s19 | 7.2% | 12.0% | 10.0% | 14.0% | 0.0% | 0.0% |
| ppo-forecast-s3 | 10.0% | 22.0% | 14.0% | 14.0% | 0.0% | 0.0% |
| ppo-forecast-s7 | 8.0% | 14.0% | 16.0% | 10.0% | 0.0% | 0.0% |
| ppo-forecast-s19 | 7.2% | 12.0% | 12.0% | 12.0% | 0.0% | 0.0% |
| **ppo-plain (seed mean)** | 7.6% | 11.3% | 12.7% | 14.0% | 0.0% | 0.0% |
| **ppo-forecast (seed mean)** | 8.4% | 16.0% | 14.0% | 12.0% | 0.0% | 0.0% |

## Paired catch-rate differences

Percentage points, 95% bootstrap interval over pitch groups (2,000 resamples, seed 6001), conditional on the evaluated model seeds. PPO models are paired by seed.

| Comparison | All | clean | delay | dropout | shifted_drag | combined |
|---|---|---|---|---|---|---|
| ppo-forecast − ppo-plain | +0.8 pp [-0.9, +2.7] | +4.7 pp [+0.7, +10.0] | +1.3 pp [-2.7, +5.3] | -2.0 pp [-6.7, +2.7] | +0.0 pp [+0.0, +0.0] | +0.0 pp [+0.0, +0.0] |
| ppo-plain − ballistic | -10.4 pp [-16.3, -5.1] | -24.7 pp [-36.0, -14.0] | -13.3 pp [-23.3, -4.0] | -14.0 pp [-25.3, -4.7] | +0.0 pp [+0.0, +0.0] | +0.0 pp [+0.0, +0.0] |
| ppo-forecast − ballistic | -9.6 pp [-15.7, -4.3] | -20.0 pp [-32.0, -8.7] | -12.0 pp [-22.7, -2.0] | -16.0 pp [-27.3, -6.0] | +0.0 pp [+0.0, +0.0] | +0.0 pp [+0.0, +0.0] |

Per seed (all conditions):

| Comparison | seed 3 | seed 7 | seed 19 |
|---|---|---|---|
| ppo-forecast − ppo-plain | +1.6 pp [-2.8, +5.6] | +0.8 pp [-1.6, +3.2] | +0.0 pp [-2.0, +2.0] |
| ppo-plain − ballistic | -9.6 pp [-15.6, -4.8] | -10.8 pp [-18.0, -4.0] | -10.8 pp [-17.6, -4.4] |
| ppo-forecast − ballistic | -8.0 pp [-14.0, -2.8] | -10.0 pp [-16.8, -4.0] | -10.8 pp [-17.6, -4.8] |

## Crossing error, travel and inference

| Controller | Crossings | Error mean / median (m) | Commanded / actual travel (m) | Inference p50 / p95 (ms) | Deadline misses |
|---|---|---|---|---|---|
| ballistic | 250 | 1.39 / 1.16 | 0.86 / 0.24 | 0.16 / 0.21 | 0/5913 |
| ppo-plain-s3 | 250 | 1.56 / 1.36 | 0.66 / 0.24 | 0.76 / 1.03 | 0/5910 |
| ppo-plain-s7 | 250 | 1.47 / 1.22 | 0.80 / 0.31 | 0.76 / 1.02 | 0/5913 |
| ppo-plain-s19 | 250 | 1.50 / 1.29 | 0.89 / 0.30 | 0.75 / 1.03 | 0/5914 |
| ppo-forecast-s3 | 250 | 1.43 / 1.18 | 0.85 / 0.30 | 1.02 / 1.30 | 0/5917 |
| ppo-forecast-s7 | 250 | 1.46 / 1.21 | 0.64 / 0.26 | 1.02 / 1.31 | 0/5916 |
| ppo-forecast-s19 | 250 | 1.47 / 1.21 | 0.91 / 0.30 | 1.02 / 1.31 | 0/5916 |

## Coverage and infrastructure

| Controller | Resolved | Coverage |
|---|---|---|
| ballistic | 250/250 | 100.0% |
| ppo-plain-s3 | 250/250 | 100.0% |
| ppo-plain-s7 | 250/250 | 100.0% |
| ppo-plain-s19 | 250/250 | 100.0% |
| ppo-forecast-s3 | 250/250 | 100.0% |
| ppo-forecast-s7 | 250/250 | 100.0% |
| ppo-forecast-s19 | 250/250 | 100.0% |

Infrastructure failures: 0 attempt(s); 0 unresolved after retry.

## Forecast accuracy on the suite's pitches

Displacement RMSE (m) at 0.25 / 0.50 / 0.75 s over the same input windows and labeled horizons, windows with a valid ballistic fit.

| Condition | Windows | Learned | Ballistic |
|---|---|---|---|
| all | 5062 | 0.12 / 0.22 / 0.36 | 0.24 / 0.46 / 0.71 |
| clean | 1170 | 0.06 / 0.11 / 0.18 | 0.08 / 0.18 / 0.30 |
| delay | 1020 | 0.08 / 0.14 / 0.23 | 0.13 / 0.24 / 0.39 |
| dropout | 1093 | 0.06 / 0.11 / 0.18 | 0.10 / 0.19 / 0.31 |
| shifted_drag | 997 | 0.12 / 0.27 / 0.46 | 0.26 / 0.59 / 1.02 |
| combined | 782 | 0.23 / 0.40 / 0.70 | 0.49 / 0.86 / 1.30 |
