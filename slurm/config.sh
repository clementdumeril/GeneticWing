# GeneticWing on a Slurm cluster: the only file to edit. Sourced by the submit scripts and by every job.
# The account, partitions, QoS, module and scratch path are the author's: replace them on another cluster with
# the output of  bash slurm/check_cluster.sh  (run on a login node). See slurm/README.md.

# --- Account and partitions -------------------------------------------------
ACCOUNT="ic_piml"

# CPU nodes, for the teacher (whole nodes, all cores used by one job).
# The cluster bills the whole node, but SLURM only gives the job the cores it asks
# for: without CPU_CORES the job sees 1 core and runs 32 times slower.
CPU_PARTITION="savio3"
CPU_QOS="savio_normal"
CPU_CORES=32                     # cores per node of CPU_PARTITION (check_cluster.sh, CPUS column)

# Serial jobs (law tuning, merge) on a partition billed per core, not per node.
SERIAL_PARTITION="savio3_htc"
SERIAL_QOS="savio_normal"
SERIAL_CORES=1

# GPU nodes, for the students. The QoS and the GPU type go together here:
# take a matching pair from check_cluster.sh (examples: A40 / a40_gpu3_normal,
# GTX2080TI / gtx2080_gpu3_normal). CPUs per GPU are fixed per GPU type.
GPU_PARTITION="savio3_gpu"
GPU_QOS="a40_gpu3_ica"
GPU_GRES="gpu:A40:1"
GPU_CPUS=8
# Alternative when the A40 queue is long (more nodes):
#   GPU_PARTITION="savio4_gpu"; GPU_QOS="a5k_gpu4_ica"; GPU_GRES="gpu:A5000:1"; GPU_CPUS=4

# Where the students train: "gpu" (settings above) or "cpu" (one whole CPU node).
# The student is a small network; a 32-core node trains it in minutes.
TRAIN_ON="gpu"

# --- Software ---------------------------------------------------------------
PYTHON_MODULE="python/3.11.6-gcc-11.4.0"
WORK="/global/scratch/users/${USER}/geneticwing"   # venv, data and results live here
VENV="${WORK}/venv"

# Strip-theory wing (inner-wing stall, ailerons) for the teacher and the physics
# study, in its own folder. `submit_all.sh strip` sets both; they can be exported too.
STRIP=${STRIP:-0}
PHASE3_NAME=${PHASE3_NAME:-phase3}   # data and results folder under $WORK
FAMILY=${FAMILY:-s1}                 # teacher's situations: s1, or weather (slurm/weather_chain.sh sets it)

# --- Experiment size --------------------------------------------------------
# Training instances are ids TRAIN_FIRST .. TRAIN_FIRST + N_SHARDS * SHARD_SIZE - 1;
# the test set is ids 600..679, the same as the laptop run.
TRAIN_FIRST=1000
N_SHARDS=20                      # array tasks (one node each)
SHARD_SIZE=750                   # instances per task: 20 x 750 = 15k instances, about 30k solutions
TEST_FIRST=600
TEST_COUNT=80
NLP_BUDGET=6000

# Scaling study: number of training instances per student run ("all" = everything).
TRAIN_SIZES=(300 1000 3000 10000 all)
TRAIN_STEPS=40000

# Walltimes (hh:mm:ss). A laptop core solves one instance in about 18 s;
# 750 instances on a 32-core node take about 8 minutes, so these are generous.
TIME_LAW="02:00:00"              # serial: about 6 min on a laptop core, 4-5 times longer on a cluster core
TIME_SHARD="02:00:00"
TIME_MERGE="00:20:00"
TIME_TRAIN="04:00:00"

# --- Latent GA (bash slurm/submit_all.sh latent) ------------------------------
LATENT_DIMS=(8 16 32)
LATENT_STEPS=20000
LATENT_ROUNDS=3                  # improvement-loop rounds
LOOP_SOLUTIONS=2000              # teacher labels revisited per round
TIME_LATENT="03:00:00"

# --- Physics decoder (bash slurm/submit_all.sh physics) -----------------------
PHYSICS_DIMS=(8 16 32)
PHYSICS_MARGINS=1                # 1: commands bounded by the teacher's margins (fair comparison)
TIME_PHYSICS="04:00:00"

# --- Airframe sensitivity (bash slurm/submit_all.sh sensitivity) --------------
# The SB-XC's C_D0, C_L max and mass are estimates: each variant scales one of
# them, and the teacher and the physics latent GA both fly the variant.
SENSITIVITY_AIRFRAMES=(nominal cd0:0.8 cd0:1.2 cl_max:0.8 cl_max:1.2 mass:0.8 mass:1.2)
TIME_SENSITIVITY="02:00:00"

# --- Closed loop (bash slurm/submit_all.sh closedloop) -------------------------
# 65 situations x 4 conditions x 6 methods; the teacher replanned every 10 s dominates.
TIME_CLOSEDLOOP="04:00:00"

# --- Cross-country (bash slurm/submit_all.sh xc) --------------------------------
# 20 km tasks x 7 pilots (motor, circling rule, GA climbs, safe GA climbs); the planned climbs dominate.
# Results in $WORK/phase3_strip_v2/$XC_OUT (XC_OUT=crosscountry_safe keeps the first run).
XC_TASKS=64
XC_SEARCH_BUDGET=1000            # GA flights per 60 s climb block
XC_OUT=${XC_OUT:-crosscountry}
TIME_XC="04:00:00"

# --- Distillation of the latent GA (bash slurm/submit_all.sh distill) ----------
# The GA solves DISTILL_TRAIN training situations (about 13 s each), a flow
# matching model learns its solutions, then the test comparison.
DISTILL_TRAIN=3000
TIME_DISTILL="02:00:00"
TIME_DAGGER="03:00:00"            # each step of `submit_all.sh dagger` (collect, distill, fly)

# --- Weather chain (bash slurm/weather_chain.sh) ---------------------------------
# The whole chain again on the weather family (real-weather ranges, Allen's thermal, z_i in the context),
# in $WORK/phase3_weather: law -> teacher shards -> merge -> command VAE (d = 16) -> distill -> DAgger in
# real weather (blind GA climbs on training tasks) -> redistill -> test flights on the held-out tasks.
WEATHER_DAYS="2025-07-12 2025-08-02 2025-06-22"
WEATHER_TEST_TASKS=48            # tasks 0..47 of each day: the test set
WEATHER_COLLECT_FIRST=1000       # DAgger tasks 1000.. of each day: never tested on
WEATHER_COLLECT_TASKS=24
TIME_WEATHER_STEP="08:00:00"

# --- 6-DOF check (slurm/sixdof.sbatch: last job of advanced_plane_chain.sh, or alone) -----
# The 80 test situations, each climb planned with the point mass and flown by the point mass and by the
# rigid-body SB-XC (scenarios/sixdof_compare.py). A 6-DOF minute costs about 15 s of one core.
SIXDOF_COUNT=80
TIME_SIXDOF="08:00:00"

# --- Advanced Plane chain (bash slurm/advanced_plane_chain.sh) ---------------------------
# The weather chain on PX4's Advanced Plane, same sizes. The law is tuned on one serial core: 20 min on the
# desktop, 4-5 times longer on a cluster core.
TIME_LAW_AP="06:00:00"
