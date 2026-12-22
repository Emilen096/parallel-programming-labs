#!/bin/bash
#SBATCH --job-name=matrix-mpi
#SBATCH --partition=batch
#SBATCH --time=00:30:00
#SBATCH --ntasks=8
#SBATCH --output=mpi-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

test -x matrix_multiply_seq
test -x matrix_multiply_mpi
module load intel/mpi4

# The experiment runner uses srun so each MPI process stays inside this
# Slurm allocation. NumPy must already be installed for this Python account.
python3 run_mpi_experiments.py --launcher srun
