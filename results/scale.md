# From a laptop to Starmind: the same equations

Assumes 30% cells at 85% packing, bus power at 15% of compute, a two-sided radiator at 60 C with no environmental heating, and a 200 Wh/kg battery used to 70% depth. Compute figures for other craft are reported, not confirmed.

| spacecraft | compute | array, dawn-dusk orbit | array, beta 0 orbit | radiator (two-sided) | battery to ride one eclipse |
|---|---|---|---|---|---|
| Starmind Mini (this repo) | 0.03 kW | 0.10 m² | 0.18 m² | 0.03 m² | 0.1 kg |
| Suncatcher prototype (about 1 kW, reported) | 1 kW | 3.31 m² | 5.86 m² | 0.97 m² | 4.9 kg |
| Starmind AI1, early figure (120 kW average, reported) | 120 kW | 397.63 m² | 703.74 m² | 116.21 m² | 584.9 kg |
| Starmind AI1, later figure (175 kW average, reported) | 175 kW | 579.88 m² | 1,026.28 m² | 169.48 m² | 852.9 kg |

**Cross-check against reporting.** A reported 70-75 m wingspan needs an array about 7.7 m wide to carry the later figure in a dawn-dusk orbit. A reported 30 m radiator needs to be about 5.6 m wide at 60 C. Neither is an obviously impossible number, which is all this can show.

**What the orbit buys.** At 550 km:

- dawn-dusk sun-synchronous: 73 % of days with no eclipse, mean 4.9 % of each orbit in shadow, worst 22.6 %.
- 53 deg inclined (Starlink-like): 5 % of days with no eclipse, mean 31.3 % of each orbit in shadow, worst 37.2 %.
