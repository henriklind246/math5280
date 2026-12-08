#!/bin/bash -l
# Dataset stage 2: solve the meshed designs and write their sample files. Array task k of N_TASKS takes every
# N_TASKS-th design (sorted by id) from k on, so flat and raised designs mix evenly over the tasks. A design whose
# sample file exists is skipped, so resubmitting a task only does what is missing. Submitted by
# slurm/submit_dataset.sh, which sets OUT and N_TASKS and the array range.
#
# Sizing, from the MSI convergence runs at res 2 with 4 load cases: a flat design takes 1-4 min and peaks under
# 2 GB, a raised one 7-20 min and up to about 5 GB (solve times vary up to 2.5 times between msismall nodes). About
# 15 designs per task take 1.5-4 hours. The per-design watchdog (--max-rss-gb) sits below Slurm's memory limit.
#
#SBATCH --job-name=dataset_solve
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16g
#SBATCH --time=06:00:00
#SBATCH --output=data/slurm_logs/%x_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${OUT:?set OUT, the dataset folder}" "${N_TASKS:?set N_TASKS}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Each task compiles DOLFINx's forms into its own cache: in the shared ~/.cache/fenics, tasks that start together
# wait for whichever one is compiling a form, and DOLFINx gives up after 10 s with a TimeoutError.
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/xdg_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"

if [ ! -d .pixi/envs/default ]; then
    echo "no pixi environment: run 'pixi install' in $(pwd) on a login node first" >&2
    exit 1
fi

task=${SLURM_ARRAY_TASK_ID:-0}
designs=($(pixi run --frozen python -c "
import sys
from pathlib import Path
sys.path.insert(0, 'src')
from generate_dataset import meshed_designs
print(' '.join(meshed_designs(Path(sys.argv[1]))[int(sys.argv[2])::int(sys.argv[3])]))" "$OUT" "$task" "$N_TASKS"))

# an empty list would make generate_dataset.py run every design, so stop here instead
if [ ${#designs[@]} -eq 0 ]; then
    echo "task $task: no designs (fewer meshed designs than tasks)"
    exit 0
fi

echo "task $task: ${#designs[@]} designs (${designs[*]}) on $(hostname), started $(date)"
pixi run --frozen python src/generate_dataset.py run "${designs[@]}" --dataset "$OUT" --max-rss-gb 12
echo "finished $(date)"
