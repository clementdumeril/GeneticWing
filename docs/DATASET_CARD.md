# Dataset card: teacher's climbs and weather grids

Two kinds of data: the climbs solved by the offline teacher, which train the
[command VAE and the generator](MODEL_CARD.md), and the forecast grids of three real days, used to place thermals.

| Data | Where | Published |
| --- | --- | --- |
| Teacher's climbs, `dataset.npz` | written by [`scenarios/phase3_dataset.py`](../scenarios/phase3_dataset.py) | no: generate it again ([`REPRODUCING.md`](REPRODUCING.md)) |
| Weather grids, `issoudun_<date>.npz` | [`data/weather/`](../data/weather/) | yes, CC BY 4.0 |

## Teacher's climbs

One row is one 60 s trajectory of the simulated SB-XC sailplane (or, with `--platform advanced_plane`, of PX4's Advanced
Plane) in a single thermal, with its net energy cost.

### How a situation is drawn

A situation is fixed by its integer id, which seeds the random generator. Every quantity is drawn uniformly between
its bounds ([`benchmarks.py`](../src/geneticwing/benchmarks.py), `s1_family` and `weather_family`).

| Quantity | S1 family (`--family s1`) | Weather family (`--family weather`) |
| --- | --- | --- |
| Seed | `50000 + id` | `70000 + id` |
| w* | 1.2 to 2.8 m/s | 0.9 to 4.5 m/s |
| Layer depth z_i | 1,000 m | 600 to 2,600 m |
| Wind speed, any direction | 0 to 4 m/s | 0 to 8 m/s |
| Start: distance to the thermal, any bearing | 60 to 200 m | 0 to 250 m |
| Start: altitude | 180 to 320 m | 120 m to the lower of 600 m and 0.8 z_i |
| Start: heading | any | any |
| Thermal | Gaussian core, Allen's vertical scaling | Allen's own profile, sinking air around it |
| Zone to stay in | 300 m around the thermal's initial position | 300 m around the drifting thermal |

The aircraft starts level at 9 m/s (10 m/s for the Advanced Plane), with a motor of 15 N (21.9 N). The thermal drifts
with the wind.

### How it is solved

For each orbit direction, the reactive law (10 parameters, tuned once by a genetic algorithm) flies the situation, its
flight is fitted by a B-spline of 87 genes ([`seeding.py`](../src/geneticwing/seeding.py)), and SLSQP refines it with
6,000 evaluations. With `--strip`, a second seed with a faster orbit is solved too and the better solution kept. The
teacher solves with tightened constraints (`with_margins`); costs are then computed under the nominal ones. A direction
without a feasible solution gives no row, so a situation has 0, 1 or 2.

### Splits

| Run | Training ids | Test ids |
| --- | --- | --- |
| Laptop (`--train 600 --test 80`) | 0 to 599 | 600 to 679 |
| Desktop strip run | 1000 to 3999 | 600 to 679 |
| Cluster (`slurm/config.sh`) | 1000 to 15999 | 600 to 679 |

The law is tuned on ids 90000 to 90003. Training and test ids are disjoint in each run, and within a family two ids have
two seeds, so no situation is in both; `phase3_merge.py` refuses shards that repeat an id. Two cautions:

- `phase3_dataset.py` without arguments takes 700 training situations, ids 0 to 699. Do not test a model trained on
  that file on the 600 to 679 test set.
- The generator is also trained on 20 km tasks 0 to 63 and, for the weather chain, on tasks 1000 to 1023 of each day.
  Its held-out tasks are 64 to 127, and 0 to 47 of each day.

### Sizes

| Run | Situations | Solutions | Situations solved |
| --- | --- | --- | --- |
| Laptop, point-mass wing | 680 | 1,263 | 670 (593 in both directions), 78 of 80 for test |
| Cluster, point-mass wing | 15,080 | 27,649 | 77 of 80 for test |
| Desktop, strip wing, one seed | 3,080 | 2,833 (2,757 for training) | about 60 %, 49 of 80 for test |
| **Cluster, strip wing, two seeds (reference)** | 15,080 | 21,034 (20,923 for training) | about 83 %, 65 of 80 for test |

Source: [`RESULTS.md`](RESULTS.md). The sizes of the weather and Advanced Plane datasets are not published.

### File format

`numpy.load("dataset.npz")`, no pickled objects. `R` solutions, `I` situations.

| Key | Shape | Content |
| --- | --- | --- |
| `theta` | (10,) | the tuned law's parameters, normalized to [0, 1] |
| `platform` | () | aircraft: `sbxc` or `advanced_plane`. Missing in older files: `sbxc` |
| `rec_instance` | (R,) | situation id |
| `rec_split` | (R,) | `train` or `test` |
| `rec_context` | (R, 8) | S1: thermal-centred start x, y, z, sine and cosine of the heading, w*, wind x, y, normalized (`CONTEXT_NAMES`). Weather: the same as the next key |
| `rec_heading_context` | (R, 6) or (R, 7) | the situation in the aircraft's frame, normalized; terms, units and scales in the [model card](MODEL_CARD.md#inputs). 7 terms: the weather family |
| `rec_genome` | (R, 87) | the trajectory: 29 control points x (turn rate, ground speed, path angle), each normalized to [0, 1] from ±30 deg/s, 4 to 22 m/s, ±12 deg |
| `rec_cost` | (R,) | net onboard energy over 60 s / energy of level cruise on the motor, no unit; negative is a gain |
| `rec_ccw` | (R,) | true if the law's seed orbits counter-clockwise |
| `rec_seed` | (R,) | 0: the tuned law, 1: its faster orbit. Missing in older files |
| `teacher_instance` | (I,) | situation id, solved or not |
| `teacher_best_cost` | (I,) | best cost of the situation, NaN if unsolved |
| `teacher_law_cost` | (I,) | cost of the law's own flight, NaN if it breaks the margins or if SLSQP solved no direction |
| `teacher_feasible_modes` | (I,) | number of directions solved, 0 to 2 |

`SoaringProblem(scenario).decode(genome)` ([`soaring.py`](../src/geneticwing/soaring.py)) gives the control points in
m. The file records neither whether the strip wing was on nor the solver's budget: keep the command with it.

`phase6_distill.py` writes the genetic search's answers beside it in `ga_train.npz` (`instance`, `x` the latent point
in the unit box, `fitness`, `cost`, `source` the SHA-1 of the dataset and VAE), and `phase5_crosscountry.py --record`
writes `ga_inflight.npz` (`context`, `state`, `x`, `fitness`, `cost`).

### Known biases

- **Only what the teacher solves.** With the strip wing about 17 % of the situations have no row, in the test set too.
  All 128 failures examined ended with the inner wing stalled, so the missing situations are not a random sample.
- **One way of climbing.** Every solution starts from one tuned circling law and a local optimizer. The latent GA finds
  better climbs, so the labels are good but not optimal.
- **Margins.** The solutions keep away from the limits by design (75 % of C_L max, 38 degrees of bank, 80 % of the
  motor).
- **Easy air.** One thermal, known exactly, no turbulence. In the S1 family, one layer depth.
- **One airframe per file**, with estimated drag and maximum lift for the SB-XC.
- **Two rows of one situation** are not independent: split by `rec_instance`, not by row.
- **Left/right mirror images** are added at training time and are not in the file.
- **Machine.** SLSQP can end elsewhere on another machine, so a regenerated file has slightly different rows.

## Weather grids

Three days of summer 2025 around the Issoudun-Le Fay gliding centre (France): archived DWD ICON-D2 forecast and the NOAA
GFS boundary-layer height, from the Open-Meteo API. The files, their keys and units, and their license are described in
[`data/weather/README.md`](../data/weather/README.md).

From a grid, [`weather.py`](../src/geneticwing/weather.py) computes the layer depth and w*, and draws the thermals of
a task from them: density after Allen, lives of 5 to 30 minutes, a log-normal spread of 25 % on w*, drift with the
mean 925 hPa wind. The thermals themselves are therefore **synthetic**: only their statistics come from the forecast,
and nothing was checked against flights made on those days.

Biases: three days of one summer, one flat site, 08:00 to 19:00 only, one forecast model.
