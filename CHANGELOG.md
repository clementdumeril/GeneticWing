# Changelog

Notable changes, by month and theme, in the style of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No
version has been released or tagged; `pyproject.toml` says 0.1.0. Numbers and tables are in
[`docs/RESULTS.md`](docs/RESULTS.md).

## [Unreleased]

### December 2026

#### Added

- `CONTRIBUTING.md`, `THIRD_PARTY.md`, this changelog, issue and pull request templates; version, abstract and
  references in `CITATION.cff`.
- `docs/REPRODUCING.md`, a model card, a dataset card, and guides to the scripts (`scenarios/README.md`) and to the
  cluster jobs (`slurm/README.md`).
- Continuous integration (lint, tests on Python 3.11 and 3.13), pre-commit hooks, a `Makefile`, the extras `nmpc` and
  `render`, and a `slow` marker for the tests over about 5 s.
- Type hints and docstrings (units, frames, shapes) on the public functions of the library, and more tests.

#### Changed

- Code formatted with Ruff, whose rules are in `pyproject.toml`.

### November 2026

#### Added

- **Distilled generator**: a DAgger-like round that retrains it on the states the genetic search met in flight, and a
  check on 64 held-out cross-country tasks, where it climbs at 2.21 m/s against 1.30 m/s for the circling rule.
- **Real weather**: thermals built from the archived ICON-D2 forecast over Issoudun for three days of 2025, a
  wind-aware tactician, then a deadline-aware one (`--deadline-margin`).
- **Weather family**: the chain retrained on thermals with Allen's updraft profile (`slurm/weather_chain.sh`), and
  blind pilots that only have a variometer and a Kalman filter on the thermal.
- **Baselines**: nonlinear MPC with CasADi and IPOPT (`nmpc.py`), and a genetic search on piecewise-constant commands.
- **6 DOF**: rigid-body SB-XC with a port of gz-sim's `AdvancedLiftDrag` aerodynamics, an autopilot, and a comparison
  with the point mass in closed loop (`scenarios/sixdof_compare.py`).
- **PX4 Advanced Plane**: batched simulator of the aircraft as Gazebo flies it (`gzplane.py`, `gzplant.py`), the
  `--platform` option from the dataset to the flights, and `slurm/advanced_plane_chain.sh`.
- **Documents**: English report, animated presentation, A0 poster, project site and 3D viewers on GitHub Pages, a note
  on the Advanced Plane model (in French), `CITATION.cff`.

#### Changed

- README cut to a summary; phase-by-phase results moved to `docs/RESULTS.md`, details to `docs/IMPLEMENTATION.md`.
- 6-DOF flights are judged on the airframe: lift margin on the angle of attack, stall beyond the maximum-lift angle,
  bank on the roll angle.
- In the weather family, the loiter circle follows the drifting thermal instead of staying fixed.
- The aircraft is saved with datasets and models, and a VAE trained for another aircraft is refused. Flights that end
  in NaN count as diverged.

#### Fixed

- The cached genetic search of `scenarios/phase6_distill.py` is tied to its dataset and VAE by a SHA-1 fingerprint: a
  stale cache is recomputed, or refused with `--cache-from`.
- Docs: speed-up and climb gain computed on matching pairs (56 times, +70 %), search budget of the cross-country
  flights, "DAgger-like" in place of "DAgger".

### October 2026

#### Added

- **Phase 1**: Bernstein trajectories, flat map, point-mass aircraft, wind fields, closed-loop path tracker, and
  scenario S0, which replays the straight glide of Morando et al.; the SB-XC sailplane as the main airframe.
- **Phase 2**: soaring benchmarks S1 to S3, genetic algorithms, CMA-ES, SLSQP and a tuned circling law, compared on
  them.
- **Phase 3**: teacher dataset, flow-matching and regression students, genetic search in the latent space of a
  conditional VAE, then a VAE over commands whose decoder flies them through a simulator; Slurm pipeline.
- **Strip-theory wing**: inner-wing stall and aileron drag in turns, the chain retrained on it, a second seed for the
  teacher, and the sensitivity to the SB-XC's estimated polar.
- **Phase 4**: planners flown in closed loop, in turbulence and with a wrong belief of the thermal.
- **Phase 5**: 20 km cross-country flights by chaining thermals, their benchmark, and 3D viewers.
- **Phase 6**: the latent search distilled into a flow-matching generator; results slides (in French).
- MIT license.

#### Changed

- The cross-country benchmark caps every pilot's lift command so that no wing section passes 90 % of its stall
  (`--protect`).
- The law that seeds the teacher is tuned on the point-mass wing, also for strip-wing datasets.

#### Fixed

- Simulators integrate with RK4 instead of explicit Euler, which created energy in turns. Costs of the reactive law
  computed before were about 4 % too optimistic; S0 and phase 2 were rerun. See the
  [integration note](docs/RESULTS.md#integration-note-rk4).
- Slurm jobs use all the cores they are granted.

[Unreleased]: https://github.com/clementdumeril/GeneticWing/commits/main
