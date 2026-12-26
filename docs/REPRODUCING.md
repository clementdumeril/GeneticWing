# Reproducing the results

Which command or job gives each number and figure, what it needs, and what cannot be rebuilt from this repository.
The tables themselves are in [`RESULTS.md`](RESULTS.md), the modules in [`IMPLEMENTATION.md`](IMPLEMENTATION.md).

## In short

| You have | You can check |
| --- | --- |
| this repository and a desktop | S0, the whole of phase 2, the laptop run of phase 3, the motor and circling-rule rows of the 20 km flights (synthetic and real weather), the weather figure and page |
| a Slurm cluster as well (or any many-core Linux machine, running by hand the `python` line of each `.sbatch`) | phases 3 to 6: the teacher at scale, the command VAE, the latent GA, the generator, its flights |
| neither | the committed summaries in [`figures/`](figures/) and the flights stored in the pages of [`viewer/`](viewer/) |

The datasets, the trained networks and the raw cluster outputs are **not published**. Every number of the learned
planners therefore needs the chain to be run again from the teacher; see
[what is missing](#what-cannot-be-reproduced-from-the-repository).

## Setup

Python 3.11 or later, from the repository root:

```bash
pip install -e ".[dev]"
python -m pytest
```

Two extras serve a few scripts: `pip install -e ".[nmpc]"` brings CasADi (`scenarios/nmpc_baseline.py`), `".[render]"`
brings PyVista (`scenarios/xc_render3d.py`, `scenarios/weather_render3d.py`).

Most scripts take `--workers`, all cores by default: lower it on a desktop. They write in `results/`, which git ignores.
`python scenarios/<script>.py --help` lists the options.

## On a desktop

| Claim or table | Command | Writes | Reference |
| --- | --- | --- | --- |
| S0: sink 1.58 m/s planned, 1.61 flown, 1.48 measured; netto RMSE 0.71 against 0.69 (about 4 min) | `python scenarios/s0_glide.py --out results` | `s0_metrics.json`, `s0_glide.png` | [table](RESULTS.md#scenario-s0-reproduction-of-the-arpl-glide), [`s0_metrics_rk4.json`](figures/s0_metrics_rk4.json) |
| Phase 2: 11 methods on S1 to S3; law + NLP at -6.04 on S1 | `python scenarios/phase2_teacher.py --out results/phase2 --workers 8` | `phase2_summary.txt`, `phase2_results.json`, two figures | [table](RESULTS.md#phase-2-offline-teacher-hypothesis-h1), [`phase2_summary.txt`](figures/phase2_summary.txt) |
| Phase 2: population 50 for the GA | `python scenarios/ga_tuning.py --workers 8` | prints its table | no committed table |
| Phase 3, laptop: 1,263 teacher solutions, mean cost -5.43 (about 20 core-seconds per situation, 680 situations) | `python scenarios/phase3_dataset.py --train 600 --test 80` | `results/phase3/dataset.npz` | [phase 3](RESULTS.md#phase-3-generative-student-hypotheses-h2-h3-h4) |
| Phase 3, laptop: students against the teacher on 78 situations | `python scenarios/phase3_student.py --steps 20000` (after the dataset) | `results/phase3/phase3_summary.txt`, `students.pt`, a figure | same section, [`phase3_summary.txt`](figures/phase3_summary.txt) (its law row is the older Euler value) |
| 20 km flights, tasks 0 to 63: motor and circling-rule rows (1.29 / 1.22 m/s) | `python scenarios/phase5_crosscountry.py --pilots motor mc0.5 mc1 --tasks 64 --out results/phase5_rules` | `crosscountry_summary.txt`, `crosscountry.json` | [phase 5](RESULTS.md#phase-5-cross-country) |
| The same on the held-out tasks 64 to 127 (1.30 / 1.25 m/s) | the same with `--first 64`, another `--out` | same files | [held-out check](RESULTS.md#held-out-check-64-new-tasks) |
| Real weather, rule pilots, 48 tasks per day | `python scenarios/phase5_crosscountry.py --weather data/weather/issoudun_2025-07-12.npz --pilots motor mc0.5 mc1 --tasks 48 --out results/weather/2025-07-12` (and the two other days) | same files | [real weather](RESULTS.md#real-weather-three-days-over-issoudun) |

The motor and circling-rule pilots need no trained network, so these rows can be checked without the cluster. The
rows of the planned climbs cannot.

## On a Slurm cluster

On a login node, once:

```bash
git clone https://github.com/clementdumeril/GeneticWing.git
cd GeneticWing
bash slurm/check_cluster.sh    # prints your accounts, partitions, QoS and GPU types
nano slurm/config.sh           # ACCOUNT, partitions, QoS, cores, Python module, WORK
bash slurm/setup_env.sh        # virtual environment in $WORK/venv
```

`slurm/config.sh` holds the author's account and partitions: replace them. It is also where the sizes, budgets and
walltimes are set; [`slurm/README.md`](../slurm/README.md) describes each setting and job. Results go to
`$WORK/$PHASE3_NAME/`, logs to `logs/` in that folder. `D` below is that folder.

### Point-mass wing (`D = $WORK/phase3`)

| Claim or table | Job | Needs | Writes in `D` | Cost stated | Reference |
| --- | --- | --- | --- | --- | --- |
| Teacher on 15,080 situations, 27,649 solutions, and the student's scaling curve | `bash slurm/submit_all.sh` (`train` as argument: the students only) | nothing | `theta.npy`, `shards/`, `dataset.npz`, `students/n_<size>/` | about 80 core-hours, five short GPU jobs | [phase 3 at scale](RESULTS.md#phase-3-at-scale-slurm-cluster-and-the-ga-in-a-learned-space) |
| GA in the latent space of the position VAE (55 % to 100 % solved) | `bash slurm/submit_all.sh latent` | `dataset.npz` | `latent/latent_summary.txt` | | [latent space](RESULTS.md#genetic-search-in-a-learned-latent-space-h1-reformulated) |
| Physics decoder: latent GA at -6.06 against -5.24 for the teacher | `bash slurm/submit_all.sh physics` | `dataset.npz` | `physics/physics_summary.txt`, `physics/command_vae_d<8,16,32>.pt` | | [physics decoder](RESULTS.md#physics-decoder) |

Two follow-ups have no job; run them on any machine with the files of `D`:

```bash
# one minimum turn radius for every method (docs/figures/realism_summary.txt)
python scenarios/phase3_realism.py --data D/dataset.npz --theta D/theta.npy --vae D/physics/command_vae_d16.pt \
    --radii 0 12 15 18 --out results/realism
# the strip wing applied to planners trained without it (docs/figures/strip_summary.txt)
python scenarios/phase3_realism.py --data D/dataset.npz --theta D/theta.npy --vae D/physics/command_vae_d16.pt \
    --strip --radii 0 --out results/realism_strip
```

### Strip wing, generator and 20 km flights (`D = $WORK/phase3_strip_v2`)

This is the chain behind the headline numbers. Submit each line once the jobs of the previous one are done:

```bash
PHASE3_NAME=phase3_strip_v2 bash slurm/submit_all.sh strip   # law, teacher shards, merge, command VAE, latent GA
bash slurm/submit_all.sh distill                             # the latent GA distilled into the generator
XC_OUT=crosscountry_fast bash slurm/submit_all.sh xc         # tasks 0-63: motor, circling rule, GA, generator
bash slurm/submit_all.sh dagger                              # GA climbs recorded, generator retrained, flown again
bash slurm/heldout_xc.sh                                     # tasks 64-127, every pilot
```

`dagger` reads `distill/ga_train.npz` and `crosscountry_fast/crosscountry.json`: keep that `XC_OUT` name.

| Claim or table | Job | Writes in `D` | Cost stated | Reference |
| --- | --- | --- | --- | --- |
| Teacher with two seeds: 21,034 solutions (20,923 for training), -4.88 on 65 test situations; latent GA at -5.72 (d = 32) | `strip` | `dataset.npz`, `physics/physics_summary.txt` | 21 nodes for about 15 min, then the physics study | [reference strip run](RESULTS.md#strip-wing-at-cluster-scale-reference) |
| Sensitivity to C_D0, C_L max and mass | `PHASE3_NAME=phase3_strip_v2 bash slurm/submit_all.sh sensitivity` | `sensitivity/realism_summary.txt` | | [sensitivity](RESULTS.md#sensitivity-to-the-sb-xcs-estimated-polar) |
| Closed loop in turbulence with a wrong belief | `bash slurm/submit_all.sh closedloop` | `closedloop/closed_loop_summary.txt` | | [phase 4](RESULTS.md#phase-4-closed-loop), no table published |
| Generator at -5.72 in 0.24 s, GA at -5.66 in 13.4 s (the "56 times faster") | `distill` | `distill/distill_summary.txt`, `distilled_flow.pt` | one node, about 30 min | [phase 6](RESULTS.md#phase-6-distilling-the-search) |
| GA climbs at 2.08 / 2.07 m/s; first generator at 1.50 / 1.17 m/s | `xc` | `crosscountry_fast/crosscountry_summary.txt` | | [phase 5](RESULTS.md#phase-5-cross-country) |
| Generator at 2.23 / 2.20 m/s after the DAgger-like round | `dagger` | `dagger/crosscountry/crosscountry_summary.txt` | 25 min for the three steps | [DAgger-like round](RESULTS.md#the-generator-in-flight-a-dagger-like-round) |
| 2.21 / 2.22 m/s on tasks no training step has seen | `heldout_xc.sh` | `dagger/crosscountry_heldout/crosscountry_summary.txt` | 25 min | [held-out check](RESULTS.md#held-out-check-64-new-tasks) |

Three rows of the phase 5 tables are outside the default pilots of the job. Run them with
`scenarios/phase5_crosscountry.py --vae D/physics/command_vae_d16.pt` and:

- `--protect 0` for the first table, flown without the inner-wing protection;
- `--pilots safe0.5 safe1` for the climbs planned with a 20 % stall margin;
- `--pilots prior0.5` (with `--protect 0`) for the climbs of the VAE's prior.

### Why the strip teacher fails, and baselines

These read a `--strip` dataset. No number of the two baselines is published in this repository yet.

| Study | Command | Reference |
| --- | --- | --- |
| 128 unsolved situations retried from other seeds | `python scenarios/phase3_unsolved.py --data D/dataset.npz --theta D/theta.npy --count 128 --out results/unsolved.json` | [strip wing, retrained](RESULTS.md#strip-wing-retrained), on the 3,080-situation dataset |
| Piecewise-constant genes against the VAE's 16 numbers | `python scenarios/piecewise_baseline.py --data D/dataset.npz --vae D/physics/command_vae_d16.pt --workers 4` | none |
| Nonlinear MPC (IPOPT) on the same climbs | `python scenarios/nmpc_baseline.py --data D/dataset.npz --theta D/theta.npy --workers 4` (after the previous line, whose latent GA rows it compares with) | none |

### Real weather (`D = $WORK/phase3_weather`)

`bash slurm/weather_chain.sh` runs the whole chain again on situations with real-weather ranges, retrains the generator
on blind climbs flown in the three forecast days (tasks 1000 to 1023) and flies tasks 0 to 47 of each day with nine
pilots. `vae` and `dagger` as argument start later in the chain. Output:
`dagger/test/<day>/crosscountry_summary.txt`; reference: [`figures/weather_chain/`](figures/weather_chain/).

`bash slurm/weather_xc.sh` flies the GA and the generator of `phase3_strip_v2` on the same days. No result of that job
is published.

### PX4's Advanced Plane and the 6-DOF flights

`bash slurm/advanced_plane_chain.sh` runs the chain on PX4's Advanced Plane (point-mass planning, weather
situations, no strip wing), then flies the 80 test climbs with the point mass and with the vectorized port of the
Gazebo model. `vae`, `distill` and `sixdof` as argument start later. Output:
`$WORK/phase3_advanced_plane/sixdof/w20_0_inertia_1/summary.txt`. `slurm/sixdof.sbatch` does the flights alone, also for
the rigid-body SB-XC; its header lists the settings. No result of these flights is published in this repository yet.

## Figures

| Figure | Command | Needs |
| --- | --- | --- |
| `figures/phase2_trajectories.png`, `figures/phase2_convergence.png` | `python scenarios/phase2_teacher.py --out results/phase2` | nothing |
| `figures/phase3_student.png` | `python scenarios/phase3_student.py` | the laptop dataset |
| `figures/scaling.png`, `figures/methods.png`, `figures/turn_limits.png` | `python scenarios/report_figures.py --src <copy of phase3>` | `students/`, `latent/`, `physics/` and `law_rk4.json`, not committed; `turn_limits.png` alone needs no data (function `turn_limits`) |
| `figures/weather_issoudun.png` | `python scenarios/weather_map.py --out docs/figures/weather_issoudun.png` | `data/weather/` |
| `viewer/weather_issoudun.html` | `python scenarios/weather_view.py --day 2025-07-12 --task 1 --out docs/viewer/weather_issoudun.html` | `data/weather/` |
| `figures/weather_issoudun_3d.gif` | `python scenarios/weather_render3d.py docs/viewer/weather_issoudun.html docs/figures/weather_issoudun_3d.gif --fps 10 --climb-step 3 --glide-step 20 --size 560 315 --frame-ms 100` | the committed page, PyVista |
| `viewer/climb_60s.html`, `viewer/xc_20km.html` | `python scenarios/phase4_view.py --vae D/physics/command_vae_d16.pt`, `python scenarios/phase5_view.py --vae D/physics/command_vae_d16.pt`, then `python scenarios/publish_viewers.py` | the command VAE |
| `figures/xc_20km_3d.gif` | `python scenarios/xc_render3d.py docs/viewer/xc_20km.html docs/figures/xc_20km_3d.gif --fps 10 --climb-step 1 --glide-step 10 --until 1300 --size 560 315 --frame-ms 100` | the committed page, PyVista |
| `figures/pipeline.png` | `pdflatex pipeline.tex` in `docs/figures/pipeline/`, then the PDF rendered at 130 dpi | LaTeX |
| `figures/overview.svg`, `figures/overview.png` | hand-written SVG, rendered with headless Chrome at 2x; crops in `figures/overview/` | |
| `figures/closed_loop_tracking.png`, `slides/xc_flight.png`, `figures/xc_flight_20km.png` | no committed script; the last one is the second with English labels | |
| `report/figures/`, `poster/figures/` | `python docs/report/make_figures.py`, `python docs/poster/make_figures.py` | `results/phase4_view/flights.html` (report) and `results/phase5_view/xc.html` (both), see below |

The published pages carry their flights, data included, so `docs/viewer/climb_60s.html` and `docs/viewer/xc_20km.html`
can be copied to `results/phase4_view/flights.html` and `results/phase5_view/xc.html` for the report and poster scripts.
The poster's weather bars read `results/weather_chain/<day>/crosscountry_summary.txt`: copies of
`docs/figures/weather_chain/<day>_summary.txt`.

## What cannot be reproduced from the repository

- **The trained networks and datasets** are not published ([model card](MODEL_CARD.md),
  [dataset card](DATASET_CARD.md)).
- **Raw outputs of the cluster runs** are not committed. The committed summaries cover S0, phase 2, the laptop run of
  phase 3, the two realism tests and the weather chain. The other tables can only be checked by running again.
- **The one-seed strip teacher** (the 3,080-situation run of
  [strip wing, retrained](RESULTS.md#strip-wing-retrained)): since commit `ae00015`, `--strip` always uses two seeds.
- **Runs on code that has changed since**: the teacher without margins
  ([`phase3_summary_nominal_teacher.txt`](figures/phase3_summary_nominal_teacher.txt)), the law tuned under the strip
  wing, the Euler simulators. No option of the current scripts brings them back.
- **`law_rk4.json`**, read by `report_figures.py`: no committed script writes it.
- **The planned climbs of phases 5 and 6 and the weather chain, exactly.** They were flown before commit `b9d5f06`
  (22 November 2026), after which the 300 m circle a planned climb must stay in drifts with the thermal, and so does the
  mission of the weather situations. The published numbers have not been run again since. For the code of the time, take
  `76e3f14` (20 km flights) or `992d24b` (weather chain). The S1 situations and the rule pilots are not concerned.

## Seeds

There is no global seed option. Every random draw comes from a generator seeded in the code:

| Draw | Seed |
| --- | --- |
| S1 situation, weather situation | `50000 + id`, `70000 + id` |
| 20 km task, task on a real day | `70000 + id`, `90000 + id` |
| Tuning of the reactive law | 7 (phase 2), 3 (dataset) |
| Planner on one test situation | from the situation's id (and the method's index, in phases 2 and 4) |
| Networks: initial weights and batches | 0 |
| Planned climbs of a 20 km task | 0; blind pilots: the task's id |
| Dryden turbulence | the situation's id (closed loop), 0 to 49 (S0) |

Results do not depend on `--workers` through the seeds: each situation or task has its own generator.

Every network was trained once, with seed 0, and each table of the learned planners is one run. The repository gives no
spread over seeds; `piecewise_baseline.py --seeds` is the only script that repeats a search.

## What may differ on another machine

- **SLSQP** ends elsewhere from the same start: re-solving the teacher's own seed on another machine rescued 3 to 19 %
  of unsolved situations (numpy 2.2 on Windows against 2.5 on Linux). Expect other solution counts and a slightly
  different test set, since the test set is the situations the teacher solves.
- **Dependencies are not pinned**: `pyproject.toml` gives minimum versions, and the versions of the published
  runs were not recorded run by run.
- **Network training** is not bit-identical between a CPU and a GPU, or between PyTorch versions.
- **Times per plan** are medians on one core of the machine used. The latent GA took 12.6 s per plan on the cluster and
  about 22.5 s in the realism test.
- **The NMPC baseline** stops on a CPU time limit (`--max-seconds`), so its solutions depend on the machine's speed.
- The gap between methods on the same situations is what to compare, more than the absolute costs.
