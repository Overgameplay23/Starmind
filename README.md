# Starmind: a bench-scale orbital compute node

A desk-sized version of the problem behind orbital AI compute. A real Nvidia GPU runs a real LLM
while a simulated orbit decides when it may work: the Sun pays the bills for part of every
orbit, the Earth's shadow takes the rest, the battery is small, the radiator is smaller, and
radiation flips bits in the weights. It's what a spacecraft team calls a **FlatSat**: real
electronics on a bench, with space simulated around them.

Started October 2026 by Donovan Edwards, Virginia Tech Electrical Engineering. Independent student
project, not affiliated with SpaceX or Nvidia. [How this maps to the real programs](docs/STARMIND_MAPPING.md).

![Mission control replaying a real flight](results/mission_control.jpg)

## What it found

| Question | Answer | Evidence |
|---|---|---|
| Does the simulator match real hardware? | The battery tracked within 0.7 % and mean power agreed (24.2 W real vs. 24.5 W predicted), but partly because two errors cancel: the GPU drew less than modeled while working and more while idle. Job count didn't match: 22 vs. 26, because the GPU ran 21 % below its calibrated token rate | One 60x flight, [below](#the-flatsat) |
| What does a token cost? | 0.09-0.11 J at 25-31 W. Two calibrations with two different meters disagree by about 15 %, and I haven't resolved why | `measure/results_gpu.csv`, [below](#phase-2-measured-on-a-real-gpu) |
| Is a compute node ever really idle? | No. It idles at a third to a half of its active power (8.8-14.9 W), so the model's old 0 W assumption was wrong | same |
| What limits sustained compute? | The radiator. Delivered compute tracks the heat-balance limit, and past it only more area helps | `results/thermal_ceiling.png` |
| Should a hot satellite refuse jobs? | No. Heat recovers in minutes, so pausing beats refusing: 128 missed jobs vs. 165 | `results/thermal.md` |
| Why one chip at a time? | Thermal mass buys bursts, not sustained power: 54 minutes for one GPU on this radiator, 6 for four | `results/thermal.md` |
| Which bit kills a neural net? | One bit position, the top exponent bit. It causes almost all the loss from a single flip | `results/radiation_bits.png` |
| Does radiation hurt training more than inference? | In this small network, yes: 11 % vs. 59 % accuracy at the same dose. A cheap range check holds training near 98 % | `results/radiation.md` |
| How fragile is a real LLM? | About 270 flipped bits out of 830 million took it from 75 % to 22 % of facts correct; about 840 took it to 0 % | `results/radiation_llm.md` |
| Where is the weakness? | The scale factors. 50 flips there gave 0 % correct, while 62,900 flips in the integer codes still gave 58 % | same |
| Why would Starmind fly sun-synchronous? | A dawn-dusk orbit at 550 km has no eclipse on 73 % of days, and 4.7 minutes of shadow per orbit on average instead of 30-36 | `results/orbit_year.md` |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                  # 85 tests pinned to hand calculations
python -m tools.budget               # does the energy budget close?
```

**Fly it.** Needs an Nvidia GPU and [Ollama](https://ollama.com) with a small model, and the laptop plugged in.

```bash
ollama pull hf.co/mradermacher/SmolLM2-135M-Instruct-GGUF:Q4_K_M
python -m flatsat.calibrate          # measure joules per token
python -m flatsat.run                # fly, with mission control at http://localhost:8765
python -m flatsat.campaign           # every policy on the same jobs, about 24 minutes
python -m flatsat.run --payload cpu --meter none   # no GPU or Ollama needed
```

**Or just watch one.** Open [`results/flatsat_replay.html`](results/flatsat_replay.html): a recorded real flight in a single file.

**Rerun the science.** None of this needs a GPU except the LLM experiment.

```bash
python -m sim.run_sim                # Phase 1 scoreboard
python -m sim.experiments            # Phase 1 experiments, about 3 minutes
python -m sim.optimal_baseline       # against the provably best schedule
python -m sim.thermal_experiments    # radiators
python -m sim.orbit_year             # a year of beta angle
python -m tools.scale                # bench to Starmind
python -m radiation.experiments      # bit flips in a small real network
python -m radiation.llm_bitflip      # bit flips in the real LLM (GPU, private Ollama server)
```

Run everything from the repo root.

## Read the code in this order

Each file depends on the one before it.

| File | What it is | Read it for |
|---|---|---|
| `src/orbit_power.py` | the physics | orbit period, eclipse length, panel output, a battery with losses, the per-orbit energy budget |
| `src/thermal.py` | the heat | radiating to space, one thermal mass, the sustainable duty limit |
| `src/workload_profile.py` | the jobs | power, runtime, priority, deadline, value. Synthetic and measured |
| `src/scheduler.py` | the decisions | job arrivals, the `Spacecraft` step loop, the policies, battery wear |
| `src/missions.py` | the spacecraft | Starmind Mini, sized around the real GPU |
| `src/orbit_year.py` | the seasons | J2 node drift, sun-synchronous orbits, beta over a year |
| `flatsat/flight.py` | the flight loop | real hardware inside the same `Spacecraft` the simulator uses |
| `flatsat/payload.py`, `meters.py` | the hardware | real LLM work in pausable quanta; the GPU power sensor; the INA226 path |
| `flatsat/server.py`, `dashboard.html`, `export.py` | mission control | live telemetry and self-contained replays |
| `flatsat/campaign.py` | the check | every policy on hardware, compared tick by tick with the simulator |
| `radiation/bitflip.py`, `tinynet.py` | the microscope | flipping stored bits; a hand-written network to flip them in |
| `radiation/experiments.py`, `llm_bitflip.py` | the lab | number formats, bit positions, training, mitigation, a real GGUF file |
| `sim/` | the experiments | everything that produces `results/` |
| `measure/` | the Pi path | INA226 driver and energy measurement. Setup: `docs/HARDWARE_SETUP.md` |

## The model in plain English

**Energy in.** A satellite at 400 km goes around in 92.6 minutes (Kepler: $T = 2\pi\sqrt{a^3/\mu}$).
At beta angle 0 it spends 36.1 minutes in shadow. A 9 W sun-tracking array therefore earns
$9 \times 56.5/60 \approx 8.5$ Wh per orbit. A body-fixed panel earns only about half that,
because the Sun hits it at an angle most of the time.

**Energy out.** The spacecraft bus (radios, attitude control, heaters, flight computer) burns
2.5 W no matter what: 3.86 Wh per orbit. Compute is whatever the scheduler starts.

**The battery** is 12 Wh with a planning floor at 30 % charge. Charging and discharging each lose
5 % (90 % round trip), charging is capped at 6 W, and sunlight that arrives when the battery is
full is dumped.

**Heat out.** There's no air in orbit, so heat leaves only by radiation: $Q = \epsilon\sigma A T^4$.
Every watt of compute becomes a watt of heat. The radiator is one thermal mass with a time constant of about
35 minutes, and the chip sits a fixed number of degrees above it.

**Protection.** Like a real power system, the simulator pauses compute (load shedding) if running
a job would push the battery below its floor, and throttles it if the chip is over its limit. Policies
can't turn this off, so what separates them is how often they need to be paused. Two limits of this
protection show up in the tables. The floor only stops jobs: the bus and the payload's idle draw keep
running, so the battery can still fall below 30 % (the min-charge columns). And the thermal check reads
the temperature at the start of a step, so the chip overshoots its limit by about half a degree at
one-minute steps (85.5 °C against 85 °C).

**The policies.**

| Policy | Rule |
|---|---|
| greedy | Start the most important job as soon as the processor is free |
| sunlight_only | Start jobs only while the array produces. A job already running carries on into eclipse |
| threshold_55 | Priority-1 jobs anytime; others in sunlight, or in eclipse if charge ≥ 55 % |
| predictive | Project the battery one orbit ahead; start a job only if the projection never drops below floor + margin |
| predictive + refusal | Also refuse any job that would ever cross a chip temperature margin |
| predictive + tiers | Each priority has its own temperature ceiling. A job pauses at its ceiling and keeps its progress |

All policies share the same job streams, preemption rule (a more important job pauses a less
important one), and deadline handling (a job that can no longer finish in time is dropped).

## The FlatSat

`Spacecraft` in `src/scheduler.py` is one step loop. `simulate()` runs it as fast as the CPU allows.
`flatsat/flight.py` runs the same class from a real clock: the GPU does real work for each tick, and
the GPU's measured joules go into the simulated battery and radiator. With a perfect payload
the two give identical results, which a test enforces. A slow GPU delays jobs and a hungry one drains
the battery, so hardware behavior reaches the scheduler with no special cases.

**Starmind Mini** is about 1:5000 of a reported AI1: 550 km, beta 0 (the worst case), 56 W array,
100 Wh battery, 0.07 m² radiator, 10 W bus, and the real GPU. The job mix asks for 75 % duty. The energy
budget closes at about 57 % and the radiator holds about 66 %, so both limits are in play.

**One real flight against the simulator's prediction** (two orbits at 60x, 32 jobs, predictive + tiers,
GPU capped at 40 W on battery; 32,841 real tokens, 0.14 J per token including idle time):

| | real GPU | simulator |
|---|---|---|
| Final battery | 58.7 % | 57.9 % |
| Battery gap, RMS over the flight | 0.7 % | |
| Mean payload power | 24.2 W | 24.5 W |
| Peak chip temperature | 83.0 °C | 82.7 °C |
| Priority-1 jobs missed | 0 | 0 |
| Jobs done / missed | 22 / 2 | 26 / 0 |

The battery and chip temperature tracked the prediction, but not because the power model was right in
detail. Split by state:

| | real GPU | simulator |
|---|---|---|
| Power while a job runs | 26.2 W | 30.3 W |
| Power while idle | 17.7 W | 14.9 W |
| Minutes with a job running | 147 of 191 | 119 of 191 |

The GPU drew less than modeled while working and more while idle, and it worked for more minutes because
it delivered about 221 tokens per second against 280 in calibration. Those differences nearly cancel in
the mean (24.2 W vs. 24.5 W). At equal duty the gap would be 6-10 %. One flight is one sample.

**Time compression has a limit, and its cause isn't settled.** At 60x idle ticks read 17.7 W, near the
settled 14.9 W. At 120x they read 22-32 W, as much as a running job. That heat overloaded the simulated
radiator and stalled the jobs, so `results/flatsat_campaign.md` is **not** a valid policy comparison.
I first put this down to the GPU holding a high power state for a few real seconds after work stops,
which doesn't speed up with the clock. But the 120x flights were metered with the energy counter that
later failed, and three of the four recordings contain single ticks of 81-97 W on a GPU capped at
40-50 W. So the counter may be part of it. 120x has to be flown again with the power-sensor meter before
the limit can be stated, and the full campaign at 60x still needs to be flown on the charger.

**Pausing is forced by the hardware too.** Cancelling a generation mid-stream can leave Ollama 0.40.13
hanging on every later request. So the payload works in quanta of 24 tokens, about 0.1 s, and only pauses
between them. A preempted job keeps its text and resumes, as the simulator assumes.

## Results

### Phase 2: measured on a real GPU

RTX 5070 Ti Laptop GPU, SmolLM2-135M Q4_K_M, on battery (GPU capped at 40 W). Measured twice with the same
protocol (8 s settle before each idle reading, five runs per class) but two different meters, and **the two disagree**.

**2026-10-31, the GPU's cumulative energy counter**, 12-second runs. The simulator's job profiles and the
FlatSat flight use these numbers.

| Job class | Power | Tokens/s | Energy per token |
|---|---|---|---|
| telemetry_triage | 29.06 ± 0.15 W | 273 ± 4 | 0.106 ± 0.001 J |
| user_inference | 30.57 ± 0.20 W | 276 ± 3 | 0.111 ± 0.001 J |
| batch_summary | 31.00 ± 0.32 W | 289 ± 4 | 0.107 ± 0.001 J |

Idle was 14.9 W with the model loaded and 13.7 W unloaded. A cold load cost 52.8 J, so unloading the model
only paid off for gaps longer than about 44 seconds.

**2026-11-30, the GPU's power sensor sampled at 50 Hz and integrated**, 15-second runs, after the energy
counter failed (see Honest limitations).

| Job class | Power | Tokens/s | Energy per token |
|---|---|---|---|
| telemetry_triage | 25.33 ± 0.65 W | 282 ± 9 | 0.090 ± 0.005 J |
| user_inference | 25.45 ± 0.67 W | 285 ± 12 | 0.089 ± 0.002 J |
| batch_summary | 26.18 ± 1.10 W | 306 ± 20 | 0.086 ± 0.002 J |

Idle was 8.8 W with the model loaded and 7.1 W unloaded. A cold load cost 25.2 J, so the break-even gap is about 15 seconds.

Throughput agrees within 6 %, but active power reads about 15 % lower and loaded idle 6 W lower. Either the
counter already read high on 2026-10-31 (it failed outright a week later), or sampling the sensor at 50 Hz misses
power between samples. A 2026-11-08 spot check of the sensor read 28-32 W, between the two. The FlatSat's
sim-vs-real match used the same meter for calibration and flight, so it tests the model's consistency, not the
meter's absolute accuracy. Settling this needs a reference outside the GPU, such as a meter on the laptop's charger input.

### Heat (20 seeds, one week, measured profiles, 0.11 jobs/min)

| policy | jobs done | missed | priority-1 missed | value done | hardware throttle (min) | peak chip | min charge |
|---|---|---|---|---|---|---|---|
| greedy | 981 | 125.8 | 38.9 | 93.0 % | 2258 | 85.5 °C | 25 % |
| sunlight_only | 846 | 259.9 | 133.3 | 78.5 % | 1716 | 85.5 °C | 75 % |
| threshold_55 | 1017 | 90.2 | 0 | 98.6 % | 2351 | 85.5 °C | 37 % |
| predictive | 1021 | 86.2 | 0 | 98.7 % | 2339 | 85.5 °C | 33 % |
| predictive + refusal | 941 | 164.9 | 0 | 97.4 % | 0 | 81.6 °C | 72 % |
| predictive + tiers | 978 | 128.0 | 0 | 98.0 % | 0 | 83.8 °C | 71 % |

My first heat-aware policy, refusal, made things worse, and it stays in the table because it's the
useful lesson. **Heat isn't like the battery.** An energy shortfall lasts through the whole eclipse, so
refusing early pays. A hot chip recovers in a minute or two, so refusing a 25-minute job throws away work
that a short pause would have saved. Tiers trade about 4 % of jobs for no hardware throttling and a
battery that stays near full. That only pays if running at the limit has a cost, which this model doesn't include.

![Compute delivered against radiator area](results/thermal_ceiling.png)

### Radiation

A flip in one float32 weight is usually harmless and occasionally fatal: bit 30 turns a weight of 0.1 into
about 3 × 10³⁷. Small integers have no exponent to corrupt, so int8 with protected scales held 97.7 % at a
dose that left float32 at 13.3 %. That result didn't survive contact with a real file: my first version kept
the scales out of harm's way, and the real LLM died about 100 times sooner. Real GGUF blocks store a small
float scale beside every 32 weights, and those are the weak point.

| Facts correct out of 12 (clean: 75 %) | flips in the file | |
|---|---|---|
| All weights, dose 1e-7 | 86 | 69 % |
| All weights, dose 3e-7 | 267 | 22 %, "colours Fifty Fifty Fifty Fifty..." |
| All weights, dose 1e-6 | 836 | 0 % |
| Scale factors only, dose 1e-6 | 50 | 0 % |
| Integer codes only, dose 1e-4 | 62,900 | 58 % |

The scales are 6.75 MB of a 104 MB file. If that holds up, protecting that small slice would buy far
more than protecting everything evenly. Three corruptions per dose, so treat single cells as rough.

| Protecting the small network as damage builds | accuracy at the end | lowest along the way | cost |
|---|---|---|---|
| none | 54.3 % | 54.3 % | none |
| range check | 98.0 % | 97.9 % | a comparison per weight read |
| scrub every 10 steps | 98.1 % | 79.8 % | one model reload per period |
| triple copies with a vote | 98.1 % | 98.1 % | 3× the memory |

![Inference and training under the same dose](results/radiation_training.png)

### Phase 1 results (synthetic workload, 20 seeds)

**Baseline** (9 W tracking array, 0.08 jobs/min, budget margin about +0.57 Wh per orbit):

| policy | missed jobs | priority-1 missed | value done | min charge | load-shed minutes |
|---|---|---|---|---|---|
| greedy | 15.7 ± 8.6 | 14.2 | 97.1 % | 21 % | 591 |
| sunlight_only | 102.7 ± 6.1 | 100.3 | 80.0 % | 50 % | 0 |
| threshold_55 | 3.6 ± 3.2 | 2.1 | 99.5 % | 24 % | 32 |
| predictive (0.5 Wh) | 1.8 ± 2.4 | 0.0 | 99.9 % | 33 % | 0 |

With plenty of energy, greedy, threshold, and predictive look almost the same. The interesting
results show up when the budget gets tight:

| Experiment | greedy | threshold_55 | predictive | What it teaches |
|---|---|---|---|---|
| Shrink array to 7 W | 63.0 % | 64.0 % | 98.1 % | When energy is scarce, *which* jobs get the energy matters more than when they run |
| Heavy batch workload | 76.8 % | 86.5 % | 95.1 % | The processor becomes a bottleneck too; no policy completes everything |
| Floor raised to 60 % | 93.8 % | 93.8 % | 99.9 % | Above 55 %, the threshold rule turns into greedy |
| Body-fixed 9 W panel | 16.7 % | 16.8 % | 59.8 % | The budget barely closes; panel geometry decides everything |

(Value of work completed, mean of 20 one-week runs. Full tables in `results/experiments.md`.)

**Against the best possible schedule** (`results/optimal_baseline.md`): on 10 stressed 4-orbit
windows (7 W array, starting at 45 % charge), predictive reaches 98.5 % of the optimum on average,
threshold 77.4 %, greedy 74.6 %, sunlight-only 67.6 %. The optimum is clairvoyant and fully
preemptive, so it is an upper bound no real policy can exceed.

**Seasons** (`results/beta_sweep.png`): eclipse shrinks from 36.1 minutes at beta 0° to zero above
about 70°. A sun-tracking array gets easier as beta rises. A body-fixed panel gets *harder*, because
the Sun slides off its face faster than the eclipse shrinks.

**The 55 % threshold** (`results/threshold_sweep.png`): sweeping it from 35 % to 85 % barely changes
anything (75–77 % value on a 7.5 W array). The threshold only controls eclipse decisions, but the
damage is done in sunlight: batch jobs running in sunlight eat the charge the next eclipse needs.
In one week (seed 0), threshold_55 enters eclipse at 41 % charge on average and misses 121
priority-1 jobs; predictive enters at 55 % and misses none. It sees the eclipse coming because it
looks across the whole orbit.

## Honest limitations

* **The orbit, battery and radiator are simulated.** The GPU sits in a laptop with fans. Its real die never
  exceeded about 54 °C, and the "chip in orbit" number is the model's.
* **The GPU meter sees the GPU only.** CPU, RAM and the rest of the laptop aren't counted. The INA226 path would see a whole board.
* **The GPU's energy counter failed.** On 2026-11-08 it read 450 W to 37 kW on a GPU drawing 5-35 W, which wrecked a
  calibration and a campaign. The meter now integrates the GPU's power sensor, which matches `nvidia-smi` within 3 %,
  and any reading the hardware can't produce stops the run. Why the counter failed is unknown: same driver as before.
  A recalibration with the sensor reads about 15 % lower than the counter did, which is also unresolved (see Phase 2).
* **All GPU numbers were measured on battery**, with the GPU capped at 40 W. Plugged in they will differ, so rerun `flatsat.calibrate`.
* **Sim-vs-real rests on one flight**, and the full policy campaign at 60x hasn't been flown. Its energy agreement
  comes partly from offsetting errors in working and idle power (see The FlatSat).
* **The per-orbit energy budget is a first check, not the simulation.** It ignores the charge-rate limit and a full
  battery, so the step loop's real margin is a little smaller than `tools.budget` prints.
* **Older recordings carry older figures.** Until 2026-12-02 the budget summed whole one-minute steps and overstated
  solar input by 1-2 %, and the radiator limit used a power average weighted by job count instead of runtime. The
  recorded flights and the replay still show those values in their metadata: 56.9 Wh per orbit and a 71 % radiator
  limit, where the corrected figures are 56.0 Wh and 66 %. The simulated runs themselves did not change.
* **The simple policies have rough edges.** Under sunlight_only a job started in sunlight runs on into eclipse. A
  priority-1 arrival preempts the running job before the policy is asked, so sunlight_only and threshold_55 can
  evict a job in eclipse and then leave the processor idle.
* **The LLM is tiny.** SmolLM2 has 135 M parameters, which is far from a Rubin GPU's workload. Real inference, not the same scale.
* **Radiation is simulated bit flips.** No beam was involved, and latch-ups and dose damage aren't modeled. Doses aren't converted
  to days in orbit, because I couldn't find a reliable measured upset rate for commodity memory in low Earth orbit.
* **The scale-factor test covers two block formats** (Q5_0 and Q8_0, 82 % of the file). Q4_K and Q6_K blocks weren't separated.
* **The value weights (10 / 3 / 1) shape the scores.** Predictive wins partly by skipping low-value batch
  jobs to protect high-value ones. Change the weights and the ranking may change. Report missed jobs as well as value.
* **Battery wear is notional.** The cycle-life curve in `scheduler.py` is a placeholder power law. Use
  your cell's datasheet before quoting battery years.
* **The thermal model is one node**, and nothing is charged for running hot or for keeping the chip warm in eclipse.
  The spacecraft sizing is a design choice, not a flight design.
* **Starmind's published figures are weak.** See [the sources](docs/STARMIND_MAPPING.md); `tools/scale.py` only shows they aren't obviously impossible.
* **There is one satellite, and no ground link.**

## Roadmap

1. **Phase 1, simulation:** done.
2. **Phase 2, measurement:** done on the GPU. The Pi 400 + INA226 path is built and tested against a fake bus,
   but not yet run on hardware: [`docs/HARDWARE_SETUP.md`](docs/HARDWARE_SETUP.md).
3. **Phase 3, hardware in the loop:** done, one valid flight. Next: `python -m flatsat.campaign` at 60x on the charger.
4. **Phase 4, the story:** dashboard and replay are done. Film a two-minute demo.
5. **Next experiments:** two nodes sharing work over a link (the laptop and the Pi), load following the sunlight, a downlink budget,
   protecting scale factors in a real GGUF, and a charge for time spent near the thermal limit.

## Check yourself

1. Why can no scheduler fix a budget that's negative over a full orbit?
2. Your array gets 20 % bigger. Which improves first, deadlines or depth of discharge? Test it.
3. A model is twice as fast at three times the power. Better or worse here? Show the energy math.
4. Why does sunlight_only miss priority-1 jobs, even though it never stresses the battery?
5. In the threshold sweep, why does changing the threshold barely matter?
6. Predictive uses 0.5 Wh of margin. Defend that number using `results/threshold_sweep.png`.
7. Why does refusing hot jobs lose to pausing them, when refusing low-energy jobs is what made predictive win?
8. Why does flipping bit 30 do more damage than bit 23 of the same weight?
9. Your flight ran 21 % below its calibrated token rate, yet the battery prediction held. Why don't those conflict?
10. Quantizing to integers should protect a model. Why did the real LLM fail so much sooner than the small network?

## Phase 2 parts

Raspberry Pi 400 (a Pi 4 or 5 also works), an INA226 breakout (the INA219 and INA260 are supported too),
a way to put it in series with the Pi's 5 V supply, jumper wires. Details in [`docs/HARDWARE_SETUP.md`](docs/HARDWARE_SETUP.md).
