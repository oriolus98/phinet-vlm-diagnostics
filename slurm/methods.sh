#!/bin/bash
#SBATCH --job-name=phinet_methods
#SBATCH --partition=gen
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/lustre/scratch/%u/phinet/logs/methods_%j.out

set -eo pipefail
CODE=$HOME/phinet/revision_pipeline
source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate phinet
export PYTHONUNBUFFERED=1
cd /lustre/scratch/$USER/phinet
echo "start $(date)"
python $CODE/run_methods.py --split main --methods zs vp cp ta --grid extended
echo "main methods done $(date)"
python $CODE/run_methods.py --split main --methods ta --grid original
echo "old grid done $(date)"
python $CODE/analyze_revision.py --split main --fusion avg_similarity
python $CODE/prompt_table.py --split main
python $CODE/component_table.py --split main
echo "end $(date)"
