# Contributing

GeneticWing is a research repository maintained by one person. Bug reports, questions about a result and small pull
requests are welcome. Open an issue before starting a large change.

## Setup

Python 3.11 or later, Windows or Linux. With `make`:

| Command | What it runs |
| --- | --- |
| `make install` | `pip install -e ".[dev]"` |
| `make lint` | `ruff check` and `ruff format --check` |
| `make format` | `ruff format` |
| `make test` | `python -m pytest` |
| `make test-fast` | `python -m pytest -m "not slow"` |

Without `make`, run the commands of the second column from the repository root. Ruff's rules and the 120-column limit
are in `pyproject.toml`. Lint and tests must pass before a pull request. Run the full test suite, not only the fast
one, when you touch a simulator, a cost or a planner.

Two optional extras: `pip install -e ".[nmpc]"` brings CasADi for `geneticwing.nmpc`, `".[render]"` brings PyVista for
the 3D renders (`scenarios/xc_render3d.py`, `scenarios/weather_render3d.py`).

## Conventions

- **Frame**: ENU (x east, y north, z up). The 6-DOF modules `sixdof.py` and `gzplane.py` work inside in NED and body
  axes (x forward, y right, z down); their docstrings give the signs of the control surfaces, which differ.
- **Units**: SI, angles in radians. A name or a comment says so when it is not the case (`bank_deg`).
- **Wind**: the velocity of the air mass, so a positive vertical component is rising air.
- **Arrays**: time on the second-to-last axis and space on the last one, `(..., N, 3)`. Write functions for a whole
  population, not for one trajectory.
- **Random numbers**: `np.random.default_rng(seed)` with a fixed seed, usually built from the instance number, never
  NumPy's global generator; `torch.manual_seed` before a network is built. Adding, removing or reordering a draw
  changes every later number of that instance.
- **Names**: public names, command-line flags and the keys of saved `.npz` and `.pt` files are used by the cluster jobs
  in `slurm/` and by saved runs. Keep them.
- **Docstrings**: what the name does not say: units, frame, shapes, source of a formula, reason for a choice.

## Changing a simulator, a cost or a constraint

The published numbers and the saved models depend on this code. The command VAE's decoder flies its commands through
the simulator, the genetic search scores them with the cost, and the generator learned the search's answers. After a
change to the dynamics, the aircraft, the wind, the cost or the constraints, a pull request must give:

1. the reason, with the source of the formula or a test that failed before;
2. the numbers before and after, on the same instances and seeds, with the commands used. At least
   `python scenarios/s0_glide.py --out results`, and the study the change concerns;
3. the saved datasets and models that are no longer valid and must be regenerated;
4. a test of the physics (energy balance, a known steady state, agreement of two implementations).

`simulation.py`, `torchsim.py` (PyTorch and its NumPy twin) and `nmpc.py` write the same point mass: change them
together. An example of what such a change does is the switch from Euler to RK4, in the
[integration note](docs/RESULTS.md#integration-note-rk4).

A pure refactoring must leave the numbers identical. Say how you checked it.

## Where results go

- Raw outputs go to `results/`, which git ignores. Do not commit datasets, models or logs.
- Small text summaries and figures quoted in the docs go to `docs/figures/`.
- Tables go to `docs/RESULTS.md`, with the command, the number of instances and what was not checked. Negative results
  are kept too. `README.md` only holds the summary.
- [`docs/REPRODUCING.md`](docs/REPRODUCING.md#figures) lists the command behind each figure: add yours.
- A notable change gets a line in `CHANGELOG.md`; code or data from elsewhere gets an entry in `THIRD_PARTY.md`.

Contributions are accepted under the repository's [MIT license](LICENSE).
