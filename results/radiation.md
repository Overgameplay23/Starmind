# Radiation experiments: real bit flips in a real network

### formats (5 models, 40 trials each)

Clean accuracy: float32 98.1%, int8 98.1%, 4-bit 97.7%, int8 with block scales 98.1%.

| bits flipped | float32 | int8, scales protected | 4-bit, scales protected | int8, scales exposed (GGUF style) |
|---|---|---|---|---|
| 1e-07 | 98.1% | 98.1% | 97.7% | 98.1% |
| 3e-07 | 98.1% | 98.1% | 97.7% | 98.1% |
| 1e-06 | 96.9% | 98.1% | 97.7% | 98.1% |
| 3e-06 | 97.5% | 98.1% | 97.7% | 97.8% |
| 1e-05 | 93.1% | 98.1% | 97.7% | 98.1% |
| 3e-05 | 87.3% | 98.0% | 97.7% | 96.7% |
| 0.0001 | 63.1% | 98.0% | 97.7% | 93.3% |
| 0.0003 | 29.9% | 98.0% | 97.6% | 84.7% |
| 0.001 | 13.3% | 97.7% | 97.2% | 59.5% |
| 0.003 | 10.9% | 96.8% | 95.5% | 26.7% |
| 0.01 | 9.9% | 90.8% | 86.7% | 11.2% |

Plot: `results/radiation_formats.png`

### bit_position (5 models, 40 single-bit trials per bit)

Clean accuracy 98.1%. Mean accuracy lost to one flip: exponent bits 4.36 points, mantissa bits 0.000 points, sign bit 0.02 points. Worst bit: 30, mean accuracy 63.4%, single worst case 9.6%.

Plot: `results/radiation_bits.png`

### training (16 seeds, 1720 training steps, 400 corruptions per dose for the inference column)

| bits flipped, total | after training | during training | during, with range check |
|---|---|---|---|
| 1e-06 | 97.8% | 97.9% | 98.0% |
| 1e-05 | 92.9% | 87.0% | 97.9% |
| 3e-05 | 84.4% | 52.9% | 98.0% |
| 0.0001 | 58.8% | 11.0% | 97.9% |
| 0.0003 | 27.0% | 10.0% | 97.6% |
| 0.001 | 12.1% | 10.0% | 97.1% |

Plot: `results/radiation_training.png`

### mitigation (60 runs, 3e-06 of bits flipped per step, 40 steps)

| protection | accuracy at the end | lowest along the way | mean | cost |
|---|---|---|---|---|
| no protection | 54.3% | 54.3% | 71.5% | none |
| range check | 98.0% | 97.9% | 98.1% | a comparison per weight read |
| scrub every 10 steps | 98.1% | 79.8% | 91.3% | one model reload per period |
| triple copies, vote | 98.1% | 98.1% | 98.1% | 3× the memory |
| range check + scrub | 98.1% | 98.1% | 98.1% | both of the cheap ones |

Plot: `results/radiation_mitigation.png`
