# Thermal experiments (Starmind Mini, measured GPU profiles, 20 seeds)

### policies (56 W array, 0.07 m² radiator, 0.11 jobs/min)

_demand 75% duty, radiator holds 71% duty_

| policy | jobs done | missed | priority-1 missed | value done | hardware throttle (min) | load-shed min | peak chip (C) | min SoC |
|---|---|---|---|---|---|---|---|---|
| greedy | 981 | 125.8 ± 21.6 | 38.9 ± 5.9 | 93.0% | 2258 | 1586 | 85.5 | 25% |
| sunlight_only | 846 | 259.9 ± 21.3 | 133.3 ± 11.9 | 78.5% | 1716 | 0 | 85.5 | 75% |
| threshold_55 | 1017 | 90.2 ± 17.6 | 0.0 | 98.6% | 2351 | 0 | 85.5 | 37% |
| predictive_m4 | 1021 | 86.2 ± 18.4 | 0.0 | 98.7% | 2339 | 0 | 85.5 | 33% |
| predictive_m4_t4 | 941 | 164.9 ± 12.0 | 0.0 | 97.4% | 0 | 0 | 81.6 | 72% |
| predictive_m4_tiered | 978 | 128.0 ± 16.1 | 0.0 | 98.0% | 0 | 0 | 83.8 | 71% |

### ceiling (array enlarged so only heat binds)

Jobs ask for 75% duty.

| radiator (m²) | heat-balance limit | no heat awareness (greedy and predictive match) | predictive, refuses hot jobs | predictive, priority ceilings |
|---|---|---|---|---|
| 0.045 | 0.0% | 0.2% | 0.1% | 0.2% |
| 0.05 | 3.1% | 5.9% | 3.5% | 5.3% |
| 0.055 | 20.0% | 20.7% | 11.0% | 15.4% |
| 0.06 | 36.8% | 35.6% | 18.1% | 27.4% |
| 0.065 | 53.7% | 50.2% | 29.6% | 39.4% |
| 0.07 | 70.6% | 63.7% | 34.4% | 51.1% |
| 0.08 | 100.0% | 74.7% | 66.6% | 71.1% |
| 0.09 | 100.0% | 75.0% | 75.0% | 74.9% |
| 0.11 | 100.0% | 75.0% | 75.0% | 75.0% |

Plot: `results/thermal_ceiling.png`

### tiers

| ceilings below the limit (P1 / P2 / P3) | jobs done | missed | priority-1 missed | value done | peak chip (C) |
|---|---|---|---|---|---|
| none (hardware throttle only) | 1021 | 86.2 | 0.0 | 98.7% | 85.5 |
| 0 / 2 / 4 C | 997 | 109.0 | 0.0 | 98.3% | 84.5 |
| 0 / 3 / 6 C | 978 | 128.0 | 0.0 | 98.0% | 83.8 |
| 0 / 5 / 10 C | 948 | 158.5 | 0.0 | 97.5% | 82.3 |
| 0 / 8 / 15 C | 920 | 185.6 | 0.0 | 96.5% | 80.2 |
| 5 / 10 / 15 C | 878 | 227.2 | 0.0 | 94.7% | 79.1 |

### orbit

Plot: `results/thermal_orbit.png`

### burst

Minutes at full power before the chip limit, sharing one radiator:

| GPUs running | from 20 C | from 40 C | sustainable? |
|---|---|---|---|
| 1 | 64 | 34 | no |
| 2 | 14 | 8 | no |
| 3 | 9 | 5 | no |
| 4 | 6 | 4 | no |

Plot: `results/thermal_burst.png`
