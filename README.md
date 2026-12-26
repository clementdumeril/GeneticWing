# GeneticWing: a generative planner for a sailplane's climbs in thermals

[![CI](https://github.com/clementdumeril/GeneticWing/actions/workflows/ci.yml/badge.svg)](https://github.com/clementdumeril/GeneticWing/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

GeneticWing plans every thermal climb of a simulated sailplane flying cross-country.

- It climbs 1.7 times faster than the standard circling rule: 2.23 against 1.29 m/s on 64 simulated 20 km flights,
  with the same tactician choosing the thermals.
- It keeps the gain on 64 tasks no training step has seen: 2.21 against 1.30 m/s (the first 64 gave the last training
  round its states).
- It plans a climb in 0.24 s, 56 times faster than the genetic search it was distilled from (13.4 s per climb).

It extends ARPL's flatness-based glide planning (Morando et al., [ICRA 2025](https://arxiv.org/abs/2502.00581)) from
gliding to soaring. Simulation only; the thermals are known.

![The first 8 km of a simulated 20 km cross-country flight in 3D: the SB-XC sailplane spirals up drifting thermal columns under cumulus clouds, its trail coloured by climb rate, racing a second sailplane that uses a fixed circling rule](docs/figures/xc_20km_3d.gif)

*Simulated flight, first 8 km of 20. Red: climbs planned by the genetic search in the learned space. Grey: the standard
circling rule. Same tactician, same thermals.* Fly it in the browser (3D):
[20 km flight](https://clementdumeril.github.io/GeneticWing/viewer/xc_20km.html) ·
[60 s climb](https://clementdumeril.github.io/GeneticWing/viewer/climb_60s.html) ·
[real forecast over Issoudun](https://clementdumeril.github.io/GeneticWing/viewer/weather_issoudun.html)

[Project site](https://clementdumeril.github.io/GeneticWing/) · [Detailed results](docs/RESULTS.md) ·
[Implementation](docs/IMPLEMENTATION.md) · [Reproducing](docs/REPRODUCING.md) · [Model card](docs/MODEL_CARD.md) ·
[Dataset card](docs/DATASET_CARD.md) · [Report](docs/report/geneticwing_report.pdf) ·
[Slides, in French](docs/slides/geneticwing_results.pdf) · Related:
[Fixed-Wing](https://github.com/clementdumeril/Fixed-Wing), [WingJEPA](https://github.com/clementdumeril/WingJEPA)

## Results

64 tasks of 20 km that no training step has seen (tasks 64-127). Same tasks, tactician and autopilot for every pilot;
each cell gives MacCready 0.5 / 1.

| Climbs | Mean climb (m/s) | Speed (km/h) | Battery (kJ) | Arrived |
| --- | --- | --- | --- | --- |
| Motor all the way | | 29.3 | 64.0 | 100 % |
| Circling rule | 1.30 / 1.25 | 24.1 / 28.3 | 2.7 / 17.3 | 86 / 98 % |
| Genetic search in the learned space (latent GA), 1,000 flights per 60 s block | 2.04 / 2.09 | 26.6 / 29.2 | 2.7 / 2.2 | 89 / 95 % |
| **Distilled generator, 0.24 s per plan** | **2.21 / 2.22** | **27.8 / 29.6** | **2.7 / 2.7** | **92 / 95 %** |

No wing-section stall; at MacCready 1 one flight in 64 breaks a constraint margin. On 65 held-out single-thermal
situations, all solved by each planner, the generator's mean cost is -5.72 in 0.24 s, against -5.66 in 13.4 s for the
latent GA (3,000 flights) and -4.88 in about 35 s for the teacher. The cost is the net onboard energy: 1 for level
cruise on the motor, negative when energy is gained from the air.

One run per row. Every phase, with what did not work: [docs/RESULTS.md](docs/RESULTS.md).

### In the thermals of a real day

![A 20 km task over Issoudun on 12 July 2025 in 3D: a blue sailplane climbs in translucent orange thermal columns that appear, drift and fade over ground coloured by the forecast thermal strength, while a grey sailplane flies on its motor](docs/figures/weather_issoudun_3d.gif)

*Issoudun, 12 July 2025. Blue: the circling rule, 20 km in 53 minutes without the battery. Grey: the motor all the
way, 49 minutes and 114 kJ. Ground coloured by the forecast thermal strength.*

The thermals come from the archived DWD ICON-D2 forecast over Issoudun-Le Fay for three days of 2025: heat flux and
convective layer give their strength point by point and hour by hour (Allen's model); they grow, drift with the wind
and fade. On the two good days the circling rule flies 48 of 48 tasks at MacCready 1 almost without the motor (1.3 and
0.5 kJ on average, against 121 and 89 kJ on the motor), 1 to 3 km/h slower. On the windy day (about 7 m/s of wind for a
9 m/s best-glide speed) it arrives on about half the tasks: a day for the motor. The generator, retrained on
real-weather situations, does not beat the circling rule here: its mean cost is higher on all three days
([summaries](docs/figures/weather_chain/)). The genetic search has not flown these days.

![The forecast w* over Issoudun on 12 July 2025 with the thermals alive at mid-flight and one flight path, and w* and the convective layer depth through the three days](docs/figures/weather_issoudun.png)

## How it works

![The GeneticWing chain in six stages: a teacher (law tuned by Zohdi's GA, then SLSQP) solves 20,923 climbs; a command VAE writes each climb as 16 numbers; a GA searches those numbers in the simulator; a flow-matching generator learns the GA's answers; it is retrained on the states met in flight; in a 20 km flight it proposes 64 climbs, flies each in the simulator and keeps the best](docs/figures/pipeline.png)

- A slow offline teacher (a circling law tuned by a genetic algorithm, then refined with SLSQP) solves 20,923
  single-thermal climbs.
- A VAE learns the teacher's commands (lift coefficient, bank, thrust) and writes each climb as 16 numbers. Its
  decoder flies them through a point-mass simulator, so no sample exceeds the limits on those commands or on load factor.
- A genetic algorithm searching those 16 numbers beats the teacher, but takes about 13 s per climb.
- A flow-matching generator learns the search's answers. In flight it proposes 64 climbs, flies each in the
  simulator and keeps the best, in 0.24 s. One DAgger-like round retrains it on 1,095 states the genetic search met in
  flight.
- A MacCready tactician picks the thermals; the planner flies every climb. The autopilot keeps every wing section
  below 90 % of its stall.

In progress: a second aircraft, the PX4 Advanced Plane, flown in 6 degrees of freedom as Gazebo simulates it
(`sixdof.py`, `gzplane.py`, `gzplant.py`, `scenarios/sixdof_compare.py`;
[working note, in French](docs/note_advanced_plane/note.pdf)). Every result above is for the point-mass SB-XC.

## Install

Python 3.11 or later, Windows 10 or Linux.

```bash
git clone https://github.com/clementdumeril/GeneticWing.git
cd GeneticWing
pip install -e ".[dev]"    # NumPy, SciPy, Matplotlib, PyTorch and the test tools
python -m pytest -q
```

## Quick start

One climb planned without data file or trained model:

```python
import numpy as np

from geneticwing.benchmarks import s1_single_thermal
from geneticwing.planning.local import solve_local
from geneticwing.policies import N_PARAMS, simulate_law
from geneticwing.seeding import fit_genome
from geneticwing.soaring import SoaringProblem

problem = SoaringProblem(s1_single_thermal(0))  # one known thermal, 60 s, SB-XC with a motor
# Fly 50 random settings of the circling law at once and keep the best.
laws = simulate_law(problem, np.random.default_rng(0).random((50, N_PARAMS)))
best = laws.fitness.argmin()
# Fit a trajectory to that flight and refine it with SLSQP.
result, _ = solve_local(problem, fit_genome(problem, problem.t, laws.state.position[best]), budget=5000)
plan = problem.evaluate(result.x)

for name, ev, i in (("circling law", laws, best), ("law + SLSQP", plan, 0)):
    print(f"{name}: cost {ev.cost[i]:.2f}, altitude {ev.altitude_gain[i]:+.0f} m, feasible {ev.feasible[i]}")
# circling law: cost -2.18, altitude +37 m, feasible True
# law + SLSQP: cost -6.61, altitude +130 m, feasible True
```

About 10 s of computation on a desktop. The motor gives part of the second climb, and the cost counts its energy. This
example uses the point-mass wing, without the strip-theory wing of the results above, so its costs do not compare with
them. The figures can change slightly with the NumPy version.

## Reproduce

```bash
python scenarios/s0_glide.py --out results                # replays the ARPL straight glide, about 4 min
python scenarios/phase2_teacher.py --out results/phase2 --workers 8
bash slurm/submit_all.sh                                  # phase 3 on a Slurm cluster; set slurm/config.sh first
```

The datasets, trained networks and raw cluster outputs are not published: the learned planners' numbers need the chain
to be run again. [docs/REPRODUCING.md](docs/REPRODUCING.md) gives the command behind each table and figure.

## Repository layout

| Path | Content |
| --- | --- |
| [`src/geneticwing/`](src/geneticwing) | trajectories, aircraft and wing, wind, simulators, planners, learned models, cross-country pilot ([modules](docs/IMPLEMENTATION.md#components)) |
| [`scenarios/`](scenarios/README.md) | one script per study, figures, 3D viewers |
| [`slurm/`](slurm/README.md) | cluster jobs, chained by `submit_all.sh` |
| [`tests/`](tests) | the test suite |
| [`data/weather/`](data/weather/README.md) | forecast extracts for three days over Issoudun |
| [`docs/`](docs) | results, implementation, model and dataset cards, report, slides, viewers |
| [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CHANGELOG.md`](CHANGELOG.md) | conventions and checks, history |

## Limitations

- Simulation only: point-mass dynamics with a strip-theory wing in turns, no flight test.
- The thermals are known exactly; the planner never updates its belief in flight.
- One run per method, no spread over seeds.
- The airframe is estimated: with 20 % more mass or 20 % less maximum lift, the search's lead over the teacher
  almost vanishes.

## Citation

```bibtex
@software{dumeril2026geneticwing,
  author = {Dumeril, Clément},
  title  = {{GeneticWing}: soaring trajectory planning for a fixed-wing {UAV} with genetic search in a learned latent space},
  year   = {2026},
  url    = {https://clementdumeril.github.io/GeneticWing/}
}
```

## Credits and license

Flatness-based planning, glide data and energy definitions: Morando et al., ARPL. Baseline GA and reactive law:
T. Zohdi's course. Thermal model: M. J. Allen. Weather data: Open-Meteo (CC BY 4.0), from DWD and NOAA. Full lists in
[docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md#credits) and [THIRD_PARTY.md](THIRD_PARTY.md).

Clément Dumeril, [clement.dumeril.net](https://clement.dumeril.net). MIT license ([LICENSE](LICENSE)); citation
metadata in [CITATION.cff](CITATION.cff).
