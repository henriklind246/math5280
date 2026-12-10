#!/bin/bash -l
# Dataset stage 4: characterize the dataset with src/analyze_dataset.py. It reads the manifest and every sample file
# once (numpy only, no FE solve) and writes the tables and surface files behind the dataset slides to $OUT/analysis,
# a few MB to copy to the laptop for src/plot_dataset.py. It also saves the Slurm accounting of the dataset jobs
# there, for the cost table. Submitted by slurm/submit_dataset.sh, which sets OUT.
#
# Sizing: on the laptop a res-1 sample takes about 0.15 s; res-2 files are about 5 times larger, so about 1 s each and
# 10-20 minutes for 600 samples. One sample is in memory at a time: under 2 GB for the largest raised one.
#
#SBATCH --job-name=dataset_analyze
#SBATCH --partition=msismall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8g
#SBATCH --time=01:00:00
#SBATCH --output=data/slurm_logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
: "${OUT:?set OUT, the dataset folder}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ ! -d .pixi/envs/default ]; then
    echo "no pixi environment: run 'pixi install' in $(pwd) on a login node first" >&2
    exit 1
fi

echo "analyze: $OUT on $(hostname), started $(date)"
mkdir -p "$OUT/analysis"
# CPU time billed for every dataset job since SINCE (cancelled and timed-out ones too), read by the cost table
sacct -X -P -S "${SINCE:-2026-12-01}" --name=dataset_geometry,dataset_solve,dataset_finish \
    --format=JobID,JobName,State,Elapsed,AllocCPUS,CPUTimeRAW > "$OUT/analysis/slurm_jobs.txt" \
    || echo "sacct failed: the summary will have no Slurm cost table"
pixi run --frozen python src/analyze_dataset.py --dataset "$OUT"
echo "finished $(date)"
