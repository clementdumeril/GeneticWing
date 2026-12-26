# Running the studies on a Slurm cluster

The teacher's dataset and the searches need many cores. These scripts split the work into jobs and chain them with
Slurm dependencies. Every job runs one script of [`scenarios/`](../scenarios/README.md); which job gives which published
number is in [`docs/REPRODUCING.md`](../docs/REPRODUCING.md).

## Set up

On a login node, once:

```bash
git clone https://github.com/clementdumeril/GeneticWing.git
cd GeneticWing
bash slurm/check_cluster.sh    # prints your accounts, partitions, QoS, GPU types and Python modules
nano slurm/config.sh           # see the table below
bash slurm/setup_env.sh        # virtual environment in $WORK/venv, then a short test
```

`slurm/config.sh` is the only file to edit. Its account, partitions and paths are the author's; on another cluster, set:

| Setting | Meaning |
| --- | --- |
| `ACCOUNT` | the account billed |
| `CPU_PARTITION`, `CPU_QOS`, `CPU_CORES` | whole CPU nodes, for nearly every job. `CPU_CORES` is the cores per node: a job only sees the cores it asks for |
| `SERIAL_PARTITION`, `SERIAL_QOS`, `SERIAL_CORES` | the one-core jobs (law, merge), on a partition billed per core if there is one |
| `GPU_PARTITION`, `GPU_QOS`, `GPU_GRES`, `GPU_CPUS` | the students' training; not used with `TRAIN_ON="cpu"` |
| `PYTHON_MODULE` | a Python 3.11 or later module, loaded by `setup_env.sh` and by every job (`common.sh`) |
| `WORK` | folder of the environment, data and results, with room for them (scratch) |

The rest of the file sets the size of the experiments (situations, shards, budgets) and the walltimes (`TIME_*`).

## Jobs

Run everything from the repository root on a login node. Arrows are `afterok` dependencies: a job starts when the
previous one has succeeded.

### `submit_all.sh`: S1 situations

| Command | Jobs | Folder under `$WORK` | Needs |
| --- | --- | --- | --- |
| `bash slurm/submit_all.sh` | law -> teacher shards (`N_SHARDS` + 1 nodes) -> merge -> students (one job per training size) | `phase3` | |
| `... submit_all.sh train` | students | `phase3` | merged dataset |
| `... submit_all.sh latent` | latent GA, VAE over trajectories | `phase3` | merged dataset |
| `... submit_all.sh physics` | latent GA, VAE over commands | `phase3` | merged dataset |
| `... submit_all.sh strip` | law -> teacher shards -> merge -> physics, with the strip-theory wing | `phase3_strip` | |
| `... submit_all.sh sensitivity` | the strip comparison with drag, lift and mass changed by 20 % | `phase3_strip` | `strip` |
| `... submit_all.sh closedloop` | phase 4, closed loop | `phase3_strip_v2` | `strip` in that folder |
| `... submit_all.sh distill` | phase 6, the generator | `phase3_strip_v2` | `strip` in that folder |
| `... submit_all.sh xc` | phase 5, 20 km tasks 0 to 63 | `phase3_strip_v2` | `strip` in that folder; `distill` for the generator's pilots |
| `... submit_all.sh dagger` | collect -> distill -> fly | `phase3_strip_v2` | `distill`, and `xc` run with `XC_OUT=crosscountry_fast` |

`PHASE3_NAME` chooses another folder. The last four targets expect the strip run in `phase3_strip_v2`, so the chain behind
the main results is, each line after the jobs of the previous one:

```bash
PHASE3_NAME=phase3_strip_v2 bash slurm/submit_all.sh strip
bash slurm/submit_all.sh distill
XC_OUT=crosscountry_fast bash slurm/submit_all.sh xc
bash slurm/submit_all.sh dagger
bash slurm/heldout_xc.sh       # tasks 64 to 127, which no training step has seen
```

Check the spelling of the target: an unknown one submits the full pipeline, like no target.

### Other chains

| Command | Jobs | Folder under `$WORK` |
| --- | --- | --- |
| `bash slurm/weather_chain.sh [vae\|dagger]` | the chain on situations with real-weather ranges: law -> shards -> merge -> command VAE -> distill -> collect -> distill -> fly on three real days | `phase3_weather` |
| `bash slurm/advanced_plane_chain.sh [vae\|distill\|sixdof]` | the chain on PX4's Advanced Plane: law -> shards -> merge -> command VAE -> distill -> flights with the point mass and with the airframe as Gazebo flies it | `phase3_advanced_plane` |
| `bash slurm/heldout_xc.sh` | one job, after `dagger` | `phase3_strip_v2` |
| `bash slurm/weather_xc.sh` | one job, after `dagger`: real-weather tasks | `phase3_strip_v2` |

The optional argument starts the chain at that step, on the files the earlier steps left. The weather jobs read
`data/weather/`, which is in the repository.

`sixdof.sbatch` also runs alone, for instance on the weather chain's planners; its header lists its settings:

```bash
export PHASE3_NAME=phase3_weather
source slurm/config.sh
sbatch --account="$ACCOUNT" --partition="$CPU_PARTITION" --qos="$CPU_QOS" --cpus-per-task="$CPU_CORES" \
    --time="$TIME_SIXDOF" slurm/sixdof.sbatch
```

## Outputs

Everything goes under `$WORK/$PHASE3_NAME/`:

```text
theta.npy                   the tuned law
shards/                     one .npz per array task
dataset.npz                 the merged dataset
students/n_<size>/          scaling study
latent/                     latent GA, VAE over trajectories
physics/                    command_vae_d<n>.pt and the study's summary
sensitivity/  closedloop/   studies on the strip run
distill/                    ga_train.npz (cache of the searches), distilled_flow.pt, summary
crosscountry/               or $XC_OUT
dagger/                     collect/, distill/, then the flights: crosscountry/, crosscountry_heldout/,
                            weather/<day>/ (weather_xc.sh), test/<day>/ (weather chain)
sixdof/<settings>/          point mass against rigid body
logs/                       <job name>-<job id>.out
```

Follow the jobs with `squeue -u $USER`. If a job fails, the ones after it do not start: cancel them with `scancel`, read
its log and submit again from that step.

## Files

- `config.sh`: settings. `common.sh`: sourced by every job (module, environment, one BLAS thread per process, number of
  workers from the cores granted).
- `check_cluster.sh`, `setup_env.sh`: run by hand on a login node.
- `*.sbatch`: the jobs. The submit scripts give them their account, partition, walltime and log file, so they are not
  meant to be passed to `sbatch` without those options.
