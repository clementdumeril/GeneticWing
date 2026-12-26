# Scenarios

One script per study, run from the repository root after `pip install -e ".[dev]"`:

```bash
python scenarios/s0_glide.py --out results
```

`python scenarios/<script>.py --help` lists the options; the docstring at the top of each file explains the study, what
it reads and what it writes. Outputs go to `results/`, which git ignores. Most scripts use every core by default: set
`--workers` on a desktop.

[`docs/REPRODUCING.md`](../docs/REPRODUCING.md) says which command gives which published number,
[`docs/RESULTS.md`](../docs/RESULTS.md) holds the tables and [`slurm/README.md`](../slurm/README.md) explains the
cluster jobs named below.

In the tables, `D` is the folder of a run, `$WORK/$PHASE3_NAME` on the cluster. It holds `dataset.npz` (the teacher's
climbs), `theta.npy` (the tuned law, written by `phase3_dataset.py --tune-law-only`) and `physics/command_vae_d16.pt`
(the command VAE).
The datasets and trained networks are not in the repository. A time is given only where the repository states one.

## Order

```text
phase3_dataset (law, shards) -> phase3_merge -> phase3_physics (command VAE) -> phase6_distill (generator)
                                      |                    |                           |
                                phase3_student        phase4_closed_loop         phase5_crosscountry --flow
                                phase3_latent         phase5_crosscountry        sixdof_compare --flow
                                phase3_unsolved       phase3_realism
```

`phase5_crosscountry.py --record` saves the climbs planned in flight, and `phase6_distill.py --inflight` retrains the
generator on them (the DAgger-like round).

## S0 and phase 2: glide and offline teacher

| Script | Question | Reads | Writes | Where, time |
| --- | --- | --- | --- | --- |
| `s0_glide.py` | Does the planner reproduce ARPL's straight glide, in uniform wind and in Dryden turbulence? | nothing | `s0_glide.png`, `s0_metrics.json` | desktop, about 4 min |
| `ga_tuning.py` | Which population, crossover and mutation settings suit the GA? | nothing | prints a table | desktop |
| `phase2_teacher.py` | Which offline planner is the best teacher on S1 to S3, at equal budget? | nothing | `phase2_results.json`, `phase2_summary.txt`, two figures | desktop |

## Phase 3: teacher's dataset, students, search in a learned space

| Script | Question | Reads | Writes | Where, time |
| --- | --- | --- | --- | --- |
| `phase3_dataset.py` | (data) The teacher's climbs, both orbit directions; `--strip` for the strip-theory wing, `--family weather`, `--platform` | nothing, or `--theta` | `dataset.npz` or a shard, `theta.npy` | desktop, or `teacher_law` and `teacher_shards`; about 20 core-seconds per situation |
| `phase3_merge.py` | (data) One dataset from the shards of one law | shards | `dataset.npz` | desktop, or `merge` |
| `phase3_student.py` | Can a flow-matching or a regression student imitate the teacher? | `D/dataset.npz` | `students.pt`, `phase3_summary.*`, a figure | desktop, or `train` (scaling study) |
| `phase3_latent.py` | Does a GA in the latent space of a VAE over trajectories beat the GA on the genes? | `D/dataset.npz` | `latent_summary.*`, `vae_d<n>.pt` | `latent` |
| `phase3_physics.py` | The same with a VAE over commands, flown by the simulator: does it beat the teacher? | `D/dataset.npz` | `physics_summary.*`, `command_vae_d<n>.pt` | `physics` |
| `phase3_realism.py` | Does the gain survive a turn-radius limit, the strip wing, another airframe? | `D`: dataset, law, command VAE | `realism_summary.*` | desktop, or `sensitivity` (`--airframes`) |
| `phase3_unsolved.py` | Why does the strip-wing teacher leave situations unsolved? | `D`: strip dataset, law | one JSON file | desktop; `--part k/n` splits the work |

## Baselines on the strip-wing test climbs

| Script | Question | Reads | Writes | Where, time |
| --- | --- | --- | --- | --- |
| `piecewise_baseline.py` | Do piecewise-constant commands do as well as the 16 learned numbers, at equal budget? | strip dataset, its command VAE | `runs.json`, `summary.txt` | desktop |
| `nmpc_baseline.py` | How does nonlinear MPC (IPOPT) compare with the latent GA? | strip dataset, law, `runs.json` of the line above | `runs.json`, `summary.txt` | desktop; `pip install -e ".[nmpc]"` |

## Phases 4 to 6: closed loop, cross-country, distillation

| Script | Question | Reads | Writes | Where, time |
| --- | --- | --- | --- | --- |
| `phase4_closed_loop.py` | What is left of the plans in turbulence and with a wrong belief, with and without replanning? | `D`: strip dataset, law, command VAE | `closed_loop.json`, `closed_loop_summary.txt` | `closedloop` |
| `phase5_crosscountry.py` | Over 20 km, do planned climbs beat the circling rule? `--weather` flies the thermals of a real day | command VAE, generator (`--flow`); nothing for the motor and rule pilots | `crosscountry.json`, `crosscountry_summary.txt`, `ga_inflight.npz` with `--record` | desktop for the motor and rule pilots; `xc`, `heldout_xc.sh` (25 min), `weather_xc.sh` |
| `phase6_distill.py` | Can a flow-matching generator replace the 13 s search? | `D`: strip dataset, command VAE; `ga_inflight.npz` | `ga_train.npz`, `distilled_flow.pt`, `distill_summary.txt`, `distill.json` | `distill` (one node, about 30 min), `dagger` |
| `sixdof_compare.py` | How much does the point mass flatter the climbs, against a rigid body? | law, command VAE, generator, depending on `--planners` | `flights.json`, `summary.txt` | desktop with `--planners law`, or `sixdof`; a 6-DOF minute costs about 15 core-seconds |

## Figures and 3D pages

All run on a desktop.

| Script | Makes | Reads |
| --- | --- | --- |
| `phase4_view.py` | 3D page of a 60 s climb, `results/phase4_view/flights.html` | command VAE |
| `phase5_view.py` | 3D page of a 20 km task, `results/phase5_view/xc.html` | command VAE |
| `publish_viewers.py` | the English pages `docs/viewer/climb_60s.html` and `xc_20km.html` | the two pages above |
| `weather_map.py` | `docs/figures/weather_issoudun.png` | `data/weather/` |
| `weather_view.py` | 3D page of a real-weather task, `docs/viewer/weather_issoudun.html` | `data/weather/`, `results/weather_v2/` if present |
| `xc_render3d.py` | the README's animation of a 20 km flight | page of `phase5_view.py` |
| `weather_render3d.py` | the README's animation of a real-weather task | page of `weather_view.py` |
| `report_figures.py` | `scaling.png`, `methods.png`, `turn_limits.png` | phase 3 folder copied back from the cluster, with a `law_rk4.json` that no committed script writes |

The two animations need PyVista: `pip install -e ".[render]"`.
