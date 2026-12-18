#!/bin/bash
#SBATCH --job-name=phinet_nodup
#SBATCH --partition=gen
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/lustre/scratch/%u/phinet/logs/nodup_%j.out

set -eo pipefail
CODE=$HOME/phinet/revision_pipeline
source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate phinet
export PYTHONUNBUFFERED=1
cd /lustre/scratch/$USER/phinet
echo "start $(date)"
python $CODE/make_nodup_split.py \
    --pairs results_revision/near_duplicates/openclip_vitg14/pairs.csv --threshold 0.97 --name no_near_duplicates
python $CODE/run_methods.py --split no_near_duplicates --methods zs vp cp ta --grid extended
echo "methods done $(date)"
python $CODE/analyze_revision.py --split no_near_duplicates --fusion avg_similarity > /dev/null
python $CODE/compare_nodup.py --a main --b no_near_duplicates
echo "end $(date)"
