# Model card: command VAE and distilled generator

Two small networks that plan a 60 s climb of a simulated sailplane in one thermal. They work as a pair: the generator
proposes latent points, the VAE's decoder turns them into commands, a simulator flies the commands and the best flight
is kept.

| | Command VAE | Distilled generator |
| --- | --- | --- |
| Type | conditional VAE | conditional flow matching (rectified flow) |
| Learns | the teacher's commands | the best latent points found by the genetic search |
| Code | [`physvae.py`](../src/geneticwing/physvae.py), [`latent.py`](../src/geneticwing/latent.py) | [`student.py`](../src/geneticwing/student.py) |
| Trained by | [`scenarios/phase3_physics.py`](../scenarios/phase3_physics.py) | [`scenarios/phase6_distill.py`](../scenarios/phase6_distill.py) |
| Saved as | `command_vae_d<d>.pt` | `distilled_flow.pt` |
| Parameters (d = 16) | 1,269,975, of which 630,967 in the decoder | 145,680; 146,448 with the aircraft's state |

**The trained weights are not in this repository.** They have to be trained again: [`REPRODUCING.md`](REPRODUCING.md).
The `.pt` files hold pickled objects and are read with `torch.load(..., weights_only=False)`: load only files you
trust.

Author: Clément Dumeril. License: MIT, as the code.

## Inputs

Both networks see the situation as a normalized vector, `(raw - centre) / scale`, in the frame of the aircraft's initial
heading (`heading_frame_context` in [`benchmarks.py`](../src/geneticwing/benchmarks.py)).

| Term | Unit | S1 family: centre, scale | Weather family: centre, scale |
| --- | --- | --- | --- |
| thermal's centre, ahead and left | m | 0, 200 | 0, 200 |
| altitude of the aircraft | m | 250, 70 | 350, 150 |
| convective velocity w* | m/s | 2.0, 0.8 | 2.7, 1.0 |
| wind, ahead and left | m/s | 0, 4 | 0, 5 |
| convective layer depth z_i | m | not given (1,000 m) | 1600, 600 |

So 6 terms for the S1 family, 7 for the weather family; the length tells which one a model was trained on.

A generator retrained on states met in flight takes 3 more terms (`state_features` in
[`closedloop.py`](../src/geneticwing/closedloop.py)): bank / 0.6 rad, (airspeed - 9 m/s) / 2, (C_L - 0.8) / 0.3.

## Outputs

- **Generator**: a point of the unit box `[0, 1]^d`, mapped to the latent vector `z` in `[-3, 3]^d`.
- **VAE decoder**: 183 numbers in `[0, 1]`: lift coefficient, bank and thrust at 61 knots, one per second over 60 s,
  linear in between. For the SB-XC they map to C_L from 0 to 0.891, bank within ±37.6 degrees (positive to the right)
  and thrust from 0 to 12 N. These are the teacher's margins (`--margins`).
- The simulator (point mass, RK4, 0.4 s steps, load factor capped at 0.99 x 2.1) turns the commands into a flight,
  scored by its net energy and its constraints. Bounds on C_L, bank, thrust and load factor hold by construction;
  altitude, zone, airspeed and the wing sections' stall do not, and are checked on the flight.

## Architecture and training

Defaults of the two scripts, which the jobs in [`slurm/`](../slurm/) keep.

| | Command VAE | Distilled generator |
| --- | --- | --- |
| Network | encoder and decoder: 3 hidden layers of 512, SiLU | velocity field: 3 hidden layers of 256, SiLU; time in 16 sine and cosine features |
| Latent size | 8, 16 and 32 trained; 16 used everywhere after | same |
| Loss | squared error on standardized commands + 0.1 x KL | squared error on the velocity between noise and data |
| Optimizer | AdamW, learning rate 1e-3 with cosine decay, weight decay 1e-4 | same |
| Steps, batch | 20,000 of 256 | 20,000 of 256 |
| Seed | 0 | 0 |
| Sampling | `z` from a standard normal (prior), or from the search, or from the generator | 8 Euler steps, 64 samples |
| Device in the jobs | CPU | CPU |

No validation set and no early stopping. Only the latent size was compared; no other hyperparameter sweep is in the
repository.

## Training data

- **VAE**: the commands of the teacher's training solutions, read off its trajectories by the flat map, plus their
  left/right mirror images. Reference model: 20,923 solutions of the strip-wing dataset, situations 1000 to 15999
  ([dataset card](DATASET_CARD.md)).
- **Generator**: the feasible answers of the latent GA (3,000 simulated flights each) on the first 3,000 training
  situations. The retrained generator adds 1,095 climb plans the GA won in flight on the 20 km tasks 0 to 63. This is
  DAgger-like only: the states come from the GA's flights, not from the generator's own.
- `slurm/weather_chain.sh` trains both on the weather family, and `slurm/advanced_plane_chain.sh` on PX4's Advanced
  Plane. The aircraft is saved in the VAE's file.

## Evaluation

One training run and one evaluation per number; no spread over seeds. Costs are net onboard energy normalized by level
cruise on the motor: lower is better, negative is a gain.

**One climb**, 65 test situations of the strip-wing dataset (ids 600 to 679, those the teacher solves), d = 16
([phase 6](RESULTS.md#phase-6-distilling-the-search)):

| Method | Solved | Mean cost | Time per plan |
| --- | --- | --- | --- |
| Teacher | 100 % | -4.88 | about 35 s |
| VAE prior, best of 64 | 100 % | -4.64 | 0.24 s |
| Generator, 1 sample | 94 % | -3.52 | 0.14 s |
| Generator, best of 64 | 100 % | -5.72 | 0.24 s |
| Latent GA, 3,000 flights | 100 % | -5.66 | 13.4 s |

**20 km flights** in synthetic drifting thermals, climbs planned in blocks of 60 s, MacCready 0.5 / 1
([phase 6](RESULTS.md#the-generator-in-flight-a-dagger-like-round),
[held-out check](RESULTS.md#held-out-check-64-new-tasks)):

| Climbs | Tasks 0 to 63 | Tasks 64 to 127, never seen in training |
| --- | --- | --- |
| Circling rule | 1.29 / 1.22 m/s | 1.30 / 1.25 m/s |
| Latent GA, 1,000 flights per block | 2.08 / 2.07 m/s | 2.04 / 2.09 m/s |
| Generator trained on single climbs only | 1.50 / 1.17 m/s | |
| Generator retrained on states met in flight | 2.23 / 2.20 m/s | 2.21 / 2.22 m/s |

On the held-out tasks the generator arrives on 92 / 95 % of them, against 86 / 98 % for the circling rule and 100 %
for the motor.

**Thermals of three real days**, networks retrained on the weather family, 48 tasks per day
([`figures/weather_chain/`](figures/weather_chain/)): the generator that knows the thermals does **not** beat the
circling rule: its mean cost is higher on every day and setting. At MacCready 1 it climbs at 2.58, 2.46 and -0.97 m/s
on 12 July, 2 August and 22 June, against 2.96, 2.52 and 0.81 m/s for the rule, and flies 52, 92 and 29 % of the tasks
without breaking a constraint, against 100, 100 and 98 %. Without a map of the thermals (blind pilots, MacCready 1) it
climbs faster than the blind rule (1.74, 1.39 and 0.63 against 1.69, 1.19 and 0.45 m/s) and uses less battery, but
arrives on fewer tasks on 22 June (69 against 92 %).

## Intended use

Research on trajectory planning in simulation: comparing planners on the same climbs, studying learned search spaces.
The intended loop is always *propose, fly in the simulator, keep the best*.

Not intended for a real aircraft: nothing here was flown on hardware.

## Known failure cases

- **One sample without checking**: 6 % of the situations unsolved, and on average 1.30 worse than the teacher.
- **States outside the training range.** Trained on level starts between 180 and 320 m, the first generator lost most of
  the GA's lead in flight, and the VAE's prior climbed at 0.84 m/s, below the circling rule.
- **Another wing loading or maximum lift.** With C_L max x 0.8 or mass x 1.2 the prior falls 1.5 to 1.8 behind the
  teacher, and the GA's lead shrinks from 0.79 to about 0.1
  ([sensitivity](RESULTS.md#sensitivity-to-the-sb-xcs-estimated-polar)). The networks do not see the airframe.
- **Another physics than the training data's.** A VAE trained on point-mass trajectories solves 66 % of the situations
  by its prior once the strip wing is on, and the GA over it falls behind the teacher
  ([strip wing](RESULTS.md#strip-wing-the-real-turn-limit)).
- **Tight-turn limits.** Under an 18 m minimum radius, 65 % solved by the prior.
- **Wing stall without protection.** Before the autopilot capped the lift of the inner wing, 19 to 69 % of the GA's
  flights stalled a wing section.
- **Real-weather days**, windy ones above all: constraint violations and slower climbs than the rule, as above.

## Limits

- Simulation only: a 3-DOF point mass with a strip-theory wing in turns. The SB-XC's drag, maximum lift and wing data
  are estimates.
- One thermal at a time, known exactly by the planner in every table above except the blind pilots'. No turbulence in
  planning.
- The reference is a local optimizer, not the optimum. The nonlinear MPC baseline
  ([`scenarios/nmpc_baseline.py`](../scenarios/nmpc_baseline.py)) has no result published here, so these tables do not
  say how far the generator is from a strong model-based planner.
- The test situations are those the teacher solves; the others (15 of 80 for the strip wing) are not scored.
- The 20 km and weather-chain numbers date from before the planned climbs' zone followed the thermal
  ([what cannot be reproduced](REPRODUCING.md#what-cannot-be-reproduced-from-the-repository)).
