#!/bin/bash
#SBATCH --job-name=phinet_splits
#SBATCH --partition=gen
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/lustre/scratch/%u/phinet/logs/splits_%j.out

set -eo pipefail
CODE=$HOME/phinet/revision_pipeline
source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate phinet
export PYTHONUNBUFFERED=1
cd /lustre/scratch/$USER/phinet
echo "start $(date)"
python $CODE/make_splits.py --resplit --keep task1 task2 task3 task4 task5 task6 task7 task8
echo "end $(date)"
