#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
# Usage: sbatch -J <name> probe_job_grid.sh <mapDir> <outCsv> <first> <last> [gridFile]
module load matlab   # MATLAB R2026b was used
cd "$HOME/dip_bsds"
matlab -batch "addpath(fullfile(getenv('HOME'),'dip_bsds','bench','benchmarks')); probe_eval_grid('$1','gt_val','$2',$3,$4,'${5:-grids.txt}')"
