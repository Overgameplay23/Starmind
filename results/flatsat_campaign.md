> **This run is not a valid test of the simulator or the policies. Do not quote it.**
> It flew at 120x, which is faster than the GPU's power states can follow. Idle ticks read 22-32 W
> instead of about 15 W, the extra heat overloaded the simulated radiator, and the jobs stalled. The
> laptop also ran low on battery, so the fifth policy never flew. It is kept as the evidence for that
> limit. Rerun at 60x on the charger: `python -m flatsat.campaign`

# FlatSat campaign: real GPU under a simulated orbit

2 orbits at 120x on NVIDIA GeForce RTX 5070 Ti Laptop GPU, payload OllamaPayload, 32 jobs (rate 0.11/min, seed 0), starting at 45% charge, on battery, GPU limit 40.0 W. Array 56 W, 56.9 Wh/orbit in.

Each cell is **real flight / simulator prediction** for the same job stream. One job stream is one sample: use this to judge the simulator, and results/thermal.md (20 seeds) to compare policies.

| policy | jobs done | missed | priority-1 missed | value done | min SoC | shed min | throttle min | payload W | tokens | J/token | SoC RMS gap | chip RMS gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tiered | 10 / 25 | 13 / 0 | 4 / 0 | 50.5% / 92.9% | 21% / 34% | 0 / 0 | 0 / 0 | 30.0 / 24.3 | 5,541 | 0.5179 | 7.87% | 21.8 C |
| predictive | 12 / 26 | 11 / 0 | 3 / 0 | 57.6% / 94.6% | 22% / 34% | 0 / 0 | 19 / 23 | 29.2 / 24.8 | 7,113 | 0.3917 | 6.53% | 18.0 C |
| greedy | 11 / 27 | 12 / 0 | 4 / 0 | 52.2% / 96.2% | 26% / 30% | 26 / 1 | 75 / 34 | 26.8 / 25.5 | 9,246 | 0.2771 | 4.07% | 10.0 C |
| threshold | 4 / 24 | 19 / 1 | 10 / 0 | 17.9% / 92.4% | 6% / 38% | 0 / 0 | 40 / 16 | 32.1 / 23.6 | 3,603 | 0.8509 | 19.42% | 31.9 C |
