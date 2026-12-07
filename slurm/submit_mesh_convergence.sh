#!/bin/bash
# Submit the mesh convergence study on MSI: the 20 design tasks, then a report job that waits for all of them.
#
# ONE-TIME SETUP
#   1. Copy the project to MSI, without the local environment and data (data/ is not in git). From the laptop:
#        rsync -a --exclude .pixi --exclude data --exclude '*.bp' ./ <x500>@agate.msi.umn.edu:math5280/
#   2. Copy the design sidecars the runs read (about 0.4 MB):
#        ssh <x500>@agate.msi.umn.edu mkdir -p math5280/data/bellcrank_lhs
#        rsync -a data/bellcrank_lhs/json data/bellcrank_lhs/manifest.csv \
#              <x500>@agate.msi.umn.edu:math5280/data/bellcrank_lhs/
#   3. On an MSI login node, install pixi and the environment (linux-64, from pixi.lock):
#        curl -fsSL https://pixi.sh/install.sh | bash        # then log out and back in
#        cd ~/math5280 && pixi install
#
# SUBMIT (from the project folder on MSI)
#   bash slurm/submit_mesh_convergence.sh          # all 20 designs
#   bash slurm/submit_mesh_convergence.sh 0        # one design first, as a test
#   bash slurm/submit_mesh_convergence.sh 3,7      # rerun chosen designs
# Finished levels and comparisons are kept, so resubmitting a design only computes what is missing.
#
# WATCH
#   squeue --me
#   tail -f data/slurm_logs/mesh_conv_<jobid>_<task>.out
# The tables end up in data/bellcrank_convergence/convergence_table.md (also .csv and summary.json).
set -euo pipefail
cd "$(dirname "$0")/.."

array=${1:-0-19}
mkdir -p data/slurm_logs   # Slurm does not create the log folder itself

jid=$(sbatch --parsable --array="$array" slurm/mesh_convergence.sbatch)
echo "design tasks: job $jid, array $array"

# Each task also writes the tables for its own design; this job rebuilds them for all designs at the end.
rid=$(sbatch --parsable --dependency=afterany:"$jid" --job-name=mesh_conv_report --partition=msismall \
    --ntasks=1 --mem=4g --time=00:30:00 --output=data/slurm_logs/%x_%j.out \
    --wrap="pixi run --frozen python src/mesh_convergence.py report")
echo "report: job $rid, starts when job $jid has finished"
