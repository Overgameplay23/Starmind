# How this maps to real orbital compute

Starmind is SpaceX's proposed orbital AI compute constellation, announced with Nvidia in
August 2026. This repo is an independent student project, not affiliated with SpaceX or Nvidia.
It takes the engineering problems those programs face and reproduces them at about 1:5000 scale,
with real hardware wherever a desk allows it.

## What the flight programs are testing right now

| Program | What flew or is planned | What it's finding out |
|---|---|---|
| Starcloud-1 (Nov 2025) | One Nvidia H100 on a 60 kg satellite | Reportedly could not sustain full power because of thermal limits |
| Google Suncatcher (Oct 2026) | Four TPUs, about 1 kW. Only one runs at a time, for stretches of about 20 minutes | Real radiation effects on inference, which ground tests suggested are small, and on training, where they suggested a bigger problem |
| Starmind AI1 (prototypes reported for 2027) | Nvidia Rubin GPUs and Vera CPUs. Reported 120-175 kW average, deployable radiators, sun-synchronous orbit, optical links | Whether any of this works at data-center scale |

## The mapping

| Real system | This repo | Status |
|---|---|---|
| Rubin GPU running LLM inference | RTX 5070 Ti Laptop GPU running SmolLM2 through Ollama | **Real** |
| Payload power telemetry | The GPU's power sensor, sampled 50 times a second and integrated every tick | **Real** |
| Inference jobs | Real prompts producing real tokens | **Real** |
| Bit flips in weights | Real bit flips in a real neural network and a real GGUF weights file | **Real flips**, simulated cause |
| Flight software | `flatsat/`: a real-time scheduler driving the hardware | **Real** |
| Orbit, eclipse, seasons | Kepler, cylindrical shadow, J2 node drift | Simulated, pinned to hand calculations |
| Solar array and battery | `src/orbit_power.py` | Simulated |
| Radiators | `src/thermal.py`: Stefan-Boltzmann, one thermal mass | Simulated. The GPU's own fans are not a radiator |
| Time | 60x-120x | Compressed. Watts are real, the clock is fast |

## What is not here

* **More than one satellite.** Starmind's premise is a constellation sharing work over laser links.
  Load following the sunlight is a natural next experiment; this repo has one node.
* **Ground links.** Getting data up and down is modeled nowhere. Real programs treat this as a major constraint.
* **Real radiation.** No beam was involved. Bit flips are one radiation effect; latch-ups and total-dose damage are not modeled.
* **Launch, mass and cost.** `tools/scale.py` gives areas and battery mass, not a business case.
* **A real upset rate.** I could not find a reliable measured rate for commodity memory in low Earth orbit, so radiation
  results are given per fraction of bits flipped and are not converted into days in orbit.

## How good the public numbers are

Starmind's power, size and radiator figures below come from secondary reporting, some of it low-quality aggregators,
and they disagree with each other. Check them against SpaceX's filings before relying on them.

* AI1 compute: first reported as 150 kW peak and 120 kW average, later as 250 kW peak and 175 kW average, with sources
  differing on whether battery assist is included.
* Orbit: the FCC filing reportedly covers 500-2,000 km, with sun-synchronous shells among others. The one-million-satellite
  figure is a ceiling in a regulatory application, not a commitment.
* The 25x H100 figure for the Space-1 Vera Rubin module is Nvidia's own claim.

Google's and Starcloud's flight results so far are commissioning milestones. No radiator performance or
measured radiation error rate had been published by either at the time of writing (October 2026).

## Sources

* [SpaceX and Nvidia on the AI1 compute payload](https://interestingengineering.com/ai-robotics/spacex-nvidia-starmind-ai1-compute-payload)
* [Starmind specs as reported so far](https://optimusk.blog/blog/starmind-satellite-specs/), a secondary source
* [Starmind tracker](https://orbitalradar.com/starmind-tracker), a secondary source
* [Suncatcher in orbit, TechCrunch, Oct 30 2026](https://techcrunch.com/2026/10/30/googles-first-data-center-satellite-is-online-and-writing-poetry/)
* [Data centers in orbit: present status](https://stoutj.substack.com/p/data-centers-in-orbit-present-status)
* [Starcloud](https://en.wikipedia.org/wiki/Starcloud)
* [PhiSat-1, the first AI onboard an Earth-observation satellite](https://www.satellitetoday.com/technology/2020/10/22/intel-provides-smarts-for-first-satellite-with-local-ai-processing-on-board)
