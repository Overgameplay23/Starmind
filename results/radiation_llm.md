# Radiation experiment: real bit flips in a real LLM

SmolLM2-135M, Q4_K_M, 829 million bits of weights (Q5_0: 166 tensors, 53.7 MB, Q8_0: 15 tensors, 31.7 MB, Q6_K: 14 tensors, 10.2 MB, Q4_K: 16 tensors, 8.0 MB, F32: 61 tensors, 0.1 MB). 12 questions, 40 tokens each, temperature 0, fixed seed, 3 independent corruptions per dose, real GPU.

Control: 3 reruns of the clean model got 75% of the facts right, with 82% similarity to its own first answers. That is the noise floor: the clean model rewords itself, so similarity near that level means no change.

| bits flipped | flips in the file | facts correct | text similarity to clean | would not run |
|---|---|---|---|---|
| control | 0 | 75% | 82% | 0 |
| 1e-08 | 10 | 75% | 76% | 0 of 3 |
| 3e-08 | 22 | 67% | 77% | 0 of 3 |
| 1e-07 | 86 | 69% | 76% | 0 of 3 |
| 3e-07 | 267 | 22% | 29% | 0 of 3 |
| 1e-06 | 836 | 0% | 6% | 0 of 3 |
| 3e-06 | 2,484 | 0% | 5% | 0 of 3 |
| 1e-05 | 8,297 | 0% | 3% | 0 of 3 |

## Where the weakness is

The two simple block formats in this file store a 16-bit float scale, then integer codes, for every 32 weights: 6.75 MB of scales and 78.7 MB of codes. Flipping each at the same rate:

| bits flipped | scale factors only: facts correct (flips) | integer codes only: facts correct (flips) |
|---|---|---|
| 1e-06 | 0% (50) | 67% (620) |
| 1e-05 | 0% (572) | 72% (6,258) |
| 0.0001 | 0% (5,396) | 58% (62,900) |

## What the damaged model says

Asked "What is the capital of France?"

| dose | answer |
|---|---|
| clean | 'The capital of France is Paris. It is located in the northern part of the country, in the city of Paris, France. Paris is a city known for its histori' |
| 1e-08 | 'The capital of France is Paris. It is located in the northern part of the country, in the city of Paris, France. Paris is known for its historical lan' |
| 3e-08 | 'The capital of France is Paris. Paris is a city located in the northern part of France, known for its historical landmarks, cultural institutions, and' |
| 1e-07 | 'The capital of France is Paris. It is located in the northern part of the country, in the city of Paris, France. Paris is known for its historical lan' |
| 3e-07 | 'colours Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fifty Fift' |
| 1e-06 | 'kloretershiretershiretershiretershiretershiretershiretershiretershiretershiretershiretershiretershiretershiretershiretershiretershiretershiretershiret' |
| 3e-06 | 'outheasternhuaamountSUoutheasternSUydiahuaSUydiahuaydiahuahuahuaoutheasternhuaoutheasternoutheasternhuaydiaoutheasternoutheasternhuaoutheasternoutheas' |
| 1e-05 | 'factions factions factions factions factions factions factions factions factions factions factions factions factions factions factions factions factio' |
