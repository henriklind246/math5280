#!/bin/bash -l
# Dataset stage 3: read every sample file back and check it (stress, von Mises, strain energy and volume rebuilt
# from the saved displacement and mesh), then write verification.md and json, results.csv and results_summary.md.
# One process, because verification.json is merged in place. Submitted by slurm/submit_dataset.sh, which sets OUT.
#
# Sizing: on the laptop a res-1 sample takes 1-3 s; at res 2 that is about 5-15 s, so 1-3 hours for 600 samples
# with a slower node, and up to about 6 GB for the largest raised sample.
#
#SBATCH --job-name=dataset_finish
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16g
#SBATCH --time=06:00:00
#SBATCH --output=data/slurm_logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${OUT:?set OUT, the dataset folder}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ ! -d .pixi/envs/default ]; then
    echo "no pixi environment: run 'pixi install' in $(pwd) on a login node first" >&2
    exit 1
fi

echo "finish: $OUT on $(hostname), started $(date)"
echo "meshed designs: $(ls "$OUT"/msh/*.msh | wc -l), sample files: $(ls "$OUT"/samples/*.npz | grep -vc '\.tmp\.npz$')"
pixi run --frozen python src/generate_dataset.py verify --dataset "$OUT"   # also writes the results tables
echo "finished $(date)"
