# Implementation details

What each part of the code does and how the chain came about. Every result: [`RESULTS.md`](RESULTS.md). How to run it
again: [`REPRODUCING.md`](REPRODUCING.md). The networks: [`MODEL_CARD.md`](MODEL_CARD.md). The data:
[`DATASET_CARD.md`](DATASET_CARD.md).

## Planning core

Trajectories are Bernstein-polynomial position curves; differential flatness turns each into airspeed, C_L, bank
and required thrust without integration, so a population is scored in one vectorized pass. The polar and energy
definitions follow Morando et al. (ARPL); one baseline GA follows the scheme of T. Zohdi's course. On the raw
trajectory parameters the GA is the weakest working planner (phase 2). It becomes the best planner once it searches
the latent space of a VAE whose decoder outputs bounded commands (C_L, bank, thrust at 61 knots) and flies them
through a simulator; a flow matching model then distills it into a fast generator, retrained once (DAgger-like) on
the states the GA met in flight.

## Components

Modules of `src/geneticwing/`. Frame: ENU, z up; SI units; wind is the velocity of the air; arrays are `(..., N, 3)`,
so a population is evaluated in one call.

| Module | What it is |
| --- | --- |
| **Trajectories** | |
| `bernstein.py` | Bernstein polynomial segments and chains, derivatives, batch evaluation |
| `spline.py` | clamped B-splines, a smooth chain of Bernstein pieces |
| `flatness.py` | flat map: trajectory and wind to airspeed, C_L, bank, load factor and required thrust |
| `energy.py` | specific energy and netto variometer |
| **Aircraft** | |
| `aircraft.py` | point mass with a parabolic polar; Stratosurfer and SB-XC (estimated) |
| `strip.py` | strip-theory wing in a turn: inner-wing stall, aileron authority and drag, C_L protection |
| `sixdof.py` | 6-DOF rigid body with the aerodynamics of PX4's Advanced Plane or estimates for the SB-XC, and its autopilot |
| `gzplane.py` | PX4's Advanced Plane as Gazebo flies it (aerodynamics, propeller, servos), many aircraft at once |
| `gzplant.py` | `gzplane.py` flown by the autopilot of `sixdof.py` inside the closed loop |
| **Air** | |
| `wind/base.py` | wind field interface, uniform wind, sums of fields |
| `wind/thermal.py` | drifting thermals: Gaussian core or Allen's profile, sinking air between them |
| `wind/ridge.py` | ridge lift, potential flow over a cylinder |
| `wind/turbulence.py` | Dryden turbulence |
| `weather.py` | thermals and 20 km tasks drawn from the archived forecast of a real day |
| **Problems and simulators** | |
| `soaring.py` | genome, energy cost, constraints and feasibility ranking of a soaring problem |
| `benchmarks.py` | scenarios S1 to S3, the randomized S1 and weather families, their context vector, the aircraft platforms |
| `simulation.py` | RK4 point-mass flight with a path tracker and an attitude lag |
| `torchsim.py` | flight of bounded commands, batched: PyTorch (differentiable) and its NumPy twin |
| `closedloop.py` | plans flown in turbulence with a wrong belief, replanned from the state reached; the planners used in flight |
| `crosscountry.py` | 20 km tasks through a thermal field, MacCready tactician, planned climbs |
| `blind.py` | cross-country pilots without a thermal map: variometer and Kalman filter |
| **Teacher and baselines** | |
| `evolution.py` | real-coded GA, GA of T. Zohdi's course, CMA-ES |
| `policies.py` | reactive orbit law with 10 parameters, tuned offline |
| `seeding.py` | genome fitted to any flight, to seed the planners |
| `planning/glide.py` | SLSQP planner of an unpowered glide (scenario S0) |
| `planning/local.py` | SLSQP on the soaring genome, single and multi-start: the teacher's last step |
| `nmpc.py` | nonlinear MPC baseline of a climb, solved by IPOPT (needs CasADi) |
| **Learned planners** | |
| `student.py` | conditional flow matching and the regression baseline |
| `latent.py` | conditional VAE and genetic search in its latent space |
| `physvae.py` | command VAE, whose decoded commands are flown by the simulator, and the search over it |

## Single-thermal planners (phase 6)

Cost: net onboard energy over the plan (motor energy minus the energy stored), normalized by level cruise on the
motor; negative means energy gained from the air. Strip-wing model, teacher's constraint margins for every method.

| Method (65 held-out single-thermal situations) | Solved | Mean cost | Gap to teacher | Time per plan |
| --- | --- | --- | --- | --- |
| Teacher (law + NLP) | 100 % | -4.88 | | about 35 s |
| 64 samples of the VAE prior, best kept | 100 % | -4.64 | +0.24 | 0.24 s |
| Latent GA, 3,000 flights | 100 % | -5.66 | -0.78 | 13.4 s |
| Distilled generator, 1 sample | 94 % | -3.52 | +1.30 | 0.14 s |
| Distilled generator, 64 samples, best kept | 100 % | -5.72 | -0.85 | 0.24 s |

![Flow matching samples circle in the thermal in both directions, regression averages them into a straight line](figures/phase3_student.png)

*Phase 3, three held-out single-thermal situations: 64 flow matching samples (blue) circle in the thermal in both
directions like the teacher (black); a regression network (red) averages the two orbit directions into a straight
line out of the thermal. Made with `scenarios/phase3_student.py`.*

## How the chain was found

1. Phase 2, three scenarios, 3 instances each: at equal budget the GA on 87 to 159 trajectory genes is the weakest
   working planner (S1 cost 0.15 against -6.04 for law + NLP), and the GA of Zohdi's course finds nothing feasible
   ([`figures/phase2_summary.txt`](figures/phase2_summary.txt)).
2. A VAE over positions lets the GA solve 100 % of situations instead of 55 %, but only 20 % of the teacher's own
   trajectories survive its round trip. Decoding commands through a simulator makes every sample feasible.
3. The explicit Euler simulators gave free energy in turns, which the search exploited (costs three times better
   than the teacher). All simulators now use RK4.
4. A strip-theory wing shows the real turn limit is the inner wing's stall: 18 m minimum radius at 9 m/s against 9 m
   for the point mass ([`figures/turn_limits.png`](figures/turn_limits.png)).
5. Without the inner-wing protection in the autopilot, 19 to 69 % of the GA's flights stalled a wing section; with
   it none do, and the GA keeps its lead (2.08 against 2.09 m/s at MacCready 0.5).
6. The first distilled generator, trained only on level starts at 180 to 320 m, lost most of the GA's lead in
   flight; one DAgger-like round on 1,095 plans the GA recorded in flight recovered it.

## Check against flight data

Scenario S0 replays the ARPL straight glide of arXiv 2605.15619 (400 m leg, 12.5 m/s, 5.2 m/s tailwind). With
placeholder mass and wing area, the plan sinks at 1.58 m/s against 1.48 measured, and the closed loop in Dryden
turbulence (50 realizations) has a netto RMSE of 0.71 m/s against 0.69 in flight
([`figures/s0_metrics_rk4.json`](figures/s0_metrics_rk4.json)).

## Running the studies

```bash
python scenarios/s0_glide.py --out results           # about 4 min; prints the S0 table:
                                                      # sink_rate_mean 1.48 (flight) 1.58 (plan) 1.61 (sim+Dryden)
python scenarios/phase2_teacher.py --out results/phase2 --workers 8
```

The phase 3 to 6 studies run on a Slurm cluster. Every command and job, with its inputs, outputs and reference numbers:
[`REPRODUCING.md`](REPRODUCING.md).

## Figures

The command behind each figure, or why there is none: [`REPRODUCING.md`](REPRODUCING.md#figures).

## Code layout

| Path | Content |
| --- | --- |
| `src/geneticwing/` | the library, module by module [above](#components) |
| `scenarios/` | one script per study (`s0_glide.py`, `phase2_teacher.py` to `phase6_distill.py`), baselines, 6-DOF and weather studies, figures and 3D pages |
| `slurm/` | cluster jobs, chained by `submit_all.sh`, `weather_chain.sh` and `advanced_plane_chain.sh`; settings in `config.sh` |
| `tests/` | unit and physics tests, `python -m pytest` |
| `data/weather/` | [forecast grids](../data/weather/README.md) of three real days |
| `docs/` | [results](RESULTS.md), [reproduction guide](REPRODUCING.md), [model card](MODEL_CARD.md), [dataset card](DATASET_CARD.md), figures, report, slides, poster, 3D viewers |
| `results/` | written by the scripts, ignored by git |

## Credits

- Flatness-based fixed-wing planning, Stratosurfer glide data, energy and netto definitions: Morando et al., ARPL,
  ICRA 2025 ([arXiv:2502.00581](https://arxiv.org/abs/2502.00581)) and
  [arXiv:2605.15619](https://arxiv.org/abs/2605.15619).
- GA scheme of the baseline and the offline-tuned reactive law: T. Zohdi's course and drone-swarm work.
- Latent variable evolution: Volz et al. 2018; data-driven encodings: Gaier, Asteroth and Mouret 2020.
- Thermal model: M. J. Allen, AIAA 2006-1510. Path following and course law: R. Beard and T. McLain, *Small Unmanned
  Aircraft*, 2012.
