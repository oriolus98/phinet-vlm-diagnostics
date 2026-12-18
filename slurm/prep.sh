#!/bin/bash
#SBATCH --job-name=phinet_prep
#SBATCH --partition=gen
#SBATCH --array=1-8
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/lustre/scratch/%u/phinet/logs/prep_%A_task%a.out

set -eo pipefail
CODE=$HOME/phinet/revision_pipeline
RAW=$HOME/phinet/raw
WORK=/lustre/scratch/$USER/phinet

source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate phinet
export PYTHONUNBUFFERED=1
cd $WORK
echo "start $(date)  node $(hostname)"
python $CODE/prepare_all.py --raw $RAW --out data/ --tasks task$SLURM_ARRAY_TASK_ID
echo "end $(date)"
