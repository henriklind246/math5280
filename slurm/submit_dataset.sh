#!/bin/bash
# Generate the bell crank dataset on MSI in four chained stages:
#   1. geometry  one job: sample the designs, CAD, mesh at res 2           (slurm/dataset_geometry.sbatch)
#   2. solve     N_TASKS array tasks: solve and write the sample files     (slurm/dataset_solve.sbatch)
#   3. finish    one job: verify every sample file, write the result tables (slurm/dataset_finish.sbatch)
#   4. analyze   one job: dataset statistics and surface files for figures (slurm/dataset_analyze.sbatch)
# Stage 2 starts only if stage 1 succeeded; stage 3 runs once every stage-2 task has ended, stage 4 once stage 3 has.
#
# SETUP: the same as for the mesh convergence study (see slurm/submit_mesh_convergence.sh): the code from git and
# `pixi install` in the project folder. Stage 1 creates the dataset from scratch, so nothing needs copying.
#
# SUBMIT (from the project folder on MSI)
#   bash slurm/submit_dataset.sh                 # all three stages
#   bash slurm/submit_dataset.sh solve           # stages 2 and 3 only, e.g. after tasks ran out of time
#   bash slurm/submit_dataset.sh solve 3,17      # chosen stage-2 tasks, then stage 3
#   bash slurm/submit_dataset.sh finish          # stages 3 and 4
#   bash slurm/submit_dataset.sh analyze         # stage 4 only, now (it also works on a partly solved dataset)
#   bash slurm/submit_dataset.sh analyze 123456  # stage 4 once job 123456 (e.g. a running finish job) has ended
# Finished sample files are kept, so resubmitting stage 2 only computes the missing ones.
#
# FIGURES: copy $OUT/analysis (a few MB) to the laptop and run src/plot_dataset.py there (see its docstring).
#
# WATCH
#   squeue --me
#   tail -f data/slurm_logs/dataset_solve_<jobid>_<task>.out
# If stage 1 fails, stages 2 and 3 stay pending ("DependencyNeverSatisfied"): cancel them with scancel <jobid>.
set -euo pipefail
cd "$(dirname "$0")/.."

# 315 flat designs, because about 4% of them are rejected as infeasible (raised designs rarely are): about 600
# geometries in all.
# OUT is in MSI's global scratch: the dataset (about 100 GB) does not fit in the home directory's quota. MSI deletes
# files there that have not changed for about 30 days, so copy the finished dataset to permanent storage.
OUT=/scratch.global/$USER/bellcrank_600
N_FLAT=315
N_RAISED=300
N_TASKS=40

stage=${1:-all}
mkdir -p data/slurm_logs "$OUT"   # Slurm does not create the log folder itself

case "$stage" in
    all)
        gid=$(sbatch --parsable --export=ALL,OUT="$OUT",N_FLAT="$N_FLAT",N_RAISED="$N_RAISED" \
            slurm/dataset_geometry.sbatch)
        echo "geometry: job $gid"
        dependency=(--dependency=afterok:"$gid")
        array="0-$((N_TASKS - 1))"
        ;;
    solve)
        dependency=()
        array=${2:-0-$((N_TASKS - 1))}
        ;;
    finish)
        fid=$(sbatch --parsable --export=ALL,OUT="$OUT" slurm/dataset_finish.sbatch)
        echo "finish: job $fid"
        aid=$(sbatch --parsable --dependency=afterany:"$fid" --export=ALL,OUT="$OUT" slurm/dataset_analyze.sbatch)
        echo "analyze: job $aid, starts when job $fid has ended"
        exit 0
        ;;
    analyze)
        after=()
        if [ -n "${2:-}" ]; then after=(--dependency=afterany:"$2"); fi
        aid=$(sbatch --parsable "${after[@]+"${after[@]}"}" --export=ALL,OUT="$OUT" slurm/dataset_analyze.sbatch)
        echo "analyze: job $aid${2:+, starts when job $2 has ended}"
        exit 0
        ;;
    *)
        echo "usage: bash slurm/submit_dataset.sh [all | solve [tasks] | finish | analyze [after-jobid]]" >&2
        exit 1
        ;;
esac

sid=$(sbatch --parsable "${dependency[@]+"${dependency[@]}"}" --array="$array" \
    --export=ALL,OUT="$OUT",N_TASKS="$N_TASKS" slurm/dataset_solve.sbatch)
echo "solve: job $sid, tasks $array of 0-$((N_TASKS - 1))"
fid=$(sbatch --parsable --dependency=afterany:"$sid" --export=ALL,OUT="$OUT" slurm/dataset_finish.sbatch)
echo "finish: job $fid, starts when job $sid has ended"
aid=$(sbatch --parsable --dependency=afterany:"$fid" --export=ALL,OUT="$OUT" slurm/dataset_analyze.sbatch)
echo "analyze: job $aid, starts when job $fid has ended"
