#!/bin/bash
# The chain on PX4's Advanced Plane (weather family), chained by dependencies, from the repository root on a
# login node:
#   bash slurm/advanced_plane_chain.sh          # everything, from the law
#   bash slurm/advanced_plane_chain.sh vae      # from the command VAE (dataset already merged)
#   bash slurm/advanced_plane_chain.sh distill  # from the distillation (command VAE trained)
#   bash slurm/advanced_plane_chain.sh sixdof   # only the Gazebo flights (VAE and flow done)
# law -> teacher shards -> merge -> command VAE (d = 16) -> distill -> the 80 test situations planned with the
# point mass and flown by the point mass and by the Advanced Plane as Gazebo flies it. No DAgger round: the
# cross-country (phase5_crosscountry.py) still flies the SB-XC only. Results in $WORK/phase3_advanced_plane.
set -euo pipefail
cd "$(dirname "$0")/.."
export STRIP=0 FAMILY=weather PLATFORM=advanced_plane PHASE3_NAME=${PHASE3_NAME:-phase3_advanced_plane}
export PHYSICS_DIMS_OVERRIDE=16
source slurm/config.sh
export SIXDOF_FLOW="${WORK}/${PHASE3_NAME}/distill/distilled_flow.pt"
cpu=(--account="$ACCOUNT" --partition="$CPU_PARTITION" --qos="$CPU_QOS" --cpus-per-task="$CPU_CORES")
serial=(--account="$ACCOUNT" --partition="$SERIAL_PARTITION" --qos="$SERIAL_QOS" --cpus-per-task="$SERIAL_CORES")
logs="${WORK}/${PHASE3_NAME}/logs"
mkdir -p "$logs"

submit() {  # sbatch wrapper: prints the job id; $1 = dependency (or "")
    local dep=$1; shift
    local id
    id=$(sbatch --parsable --chdir="$PWD" --export=ALL ${dep:+--dependency=afterok:$dep} "$@")
    echo "${id%%;*}"
}
from=${1:-all}
dep=""
if [ "$from" = "all" ]; then
    # the law took 20 min on a desktop core; a cluster core is 4-5 times slower
    law=$(submit "" "${serial[@]}" --time="$TIME_LAW_AP" --output="$logs/%x-%j.out" slurm/teacher_law.sbatch)
    shards=$(submit "$law" "${cpu[@]}" --time="$TIME_SHARD" --array=0-"$N_SHARDS" --output="$logs/%x-%A_%a.out" \
        slurm/teacher_shards.sbatch)
    dep=$(submit "$shards" "${serial[@]}" --time="$TIME_MERGE" --output="$logs/%x-%j.out" slurm/merge.sbatch)
    echo "law $law -> teacher $shards -> merge $dep"
fi
if [ "$from" = "all" ] || [ "$from" = "vae" ]; then
    vae=$(submit "$dep" "${cpu[@]}" --time="$TIME_PHYSICS" --output="$logs/%x-%j.out" slurm/physics.sbatch)
    dep=$(submit "$vae" "${cpu[@]}" --time="$TIME_DISTILL" --output="$logs/%x-%j.out" slurm/distill.sbatch)
    echo "command VAE $vae -> distill $dep"
fi
if [ "$from" = "distill" ]; then
    dep=$(submit "" "${cpu[@]}" --time="$TIME_DISTILL" --output="$logs/%x-%j.out" slurm/distill.sbatch)
    echo "distill $dep"
fi
dep=$(submit "$dep" "${cpu[@]}" --time="$TIME_SIXDOF" --output="$logs/%x-%j.out" slurm/sixdof.sbatch)
echo "Gazebo flights: $dep"
echo "Follow with:  squeue -u $USER      logs in $logs"
