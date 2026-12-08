#!/bin/bash -l
# Dataset stage 1: sample the designs, build their CAD and mesh every valid one at the dataset resolution (res 2).
# One serial process: bellcrank_generator.py writes manifest.csv only at the end, so a run that is cut short has to
# start again. Submitted by slurm/submit_dataset.sh, which sets OUT, N_FLAT and N_RAISED.
#
# Sizing, from the MSI convergence runs at res 2: meshing takes 7-18 s for a flat design and 45-80 s for a raised one,
# so about 6 hours for 315 + 300 designs; the time limit allows for a node twice as slow. gmsh needs 1-2 GB.
#
#SBATCH --job-name=dataset_geometry
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8g
#SBATCH --time=16:00:00
#SBATCH --output=data/slurm_logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${OUT:?set OUT, the dataset folder}" "${N_FLAT:?set N_FLAT}" "${N_RAISED:?set N_RAISED}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ ! -d .pixi/envs/default ]; then
    echo "no pixi environment: run 'pixi install' in $(pwd) on a login node first" >&2
    exit 1
fi

echo "geometry: $N_FLAT flat + $N_RAISED raised designs into $OUT on $(hostname), started $(date)"
# --mesh-per-variant above the sample counts, so that every valid design is meshed (the default meshes 12)
pixi run --frozen python src/bellcrank_generator.py --n-flat "$N_FLAT" --n-raised "$N_RAISED" \
    --mesh-per-variant 100000 --out "$OUT"
echo "meshed designs: $(ls "$OUT"/msh/*.msh | wc -l), finished $(date)"
