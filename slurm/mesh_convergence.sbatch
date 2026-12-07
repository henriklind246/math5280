#!/bin/bash -l
# Mesh convergence study on MSI: one array task per representative design (index into
# REPRESENTATIVE_DESIGNS in src/mesh_convergence.py, 0-19). Each task runs its design's five levels one after
# another (res 0.71 to 2.83), compares the fields and writes data/bellcrank_convergence/<design>/.
# Submit with slurm/submit_mesh_convergence.sh, which also queues the final report; see that file for setup.
#
# Sizing, from the local runs: the largest level (raised design, res 2.83) is about 3.5 M dofs and 8 GB, and a
# design takes under an hour. The watchdog (--max-rss-gb) stops a level before Slurm's memory limit is reached,
# so an oversized level is skipped and reported, not killed with the whole task. The time limit is about twice
# the estimate for the slowest design; a task that hits it keeps its finished levels, and resubmitting it resumes.
#
#SBATCH --job-name=mesh_conv
#SBATCH --partition=msismall
#SBATCH --array=0-19
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32g
#SBATCH --time=02:00:00
#SBATCH --output=data/slurm_logs/%x_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# serial solver: keep numerical libraries from starting threads of their own
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Each task compiles DOLFINx's forms into its own cache. In the shared ~/.cache/fenics, tasks that start together
# wait for whichever one is compiling a form, and DOLFINx gives up after 10 s with a TimeoutError.
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/xdg_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"

if [ ! -d .pixi/envs/default ]; then
    echo "no pixi environment: run 'pixi install' in $(pwd) on a login node first" >&2
    exit 1
fi

design=$(pixi run --frozen python -c "
import sys
sys.path.insert(0, 'src')
from mesh_convergence import REPRESENTATIVE_DESIGNS
print(REPRESENTATIVE_DESIGNS[int(sys.argv[1])])" "${SLURM_ARRAY_TASK_ID:-0}")

echo "task ${SLURM_ARRAY_TASK_ID:-0}: $design on $(hostname), started $(date)"
pixi run --frozen python src/mesh_convergence.py run "$design" \
    --res 0.7071 1 1.4142 2 2.8284 --max-rss-gb 24
echo "finished $(date)"
