#!/bin/bash
#SBATCH --job-name=phinet_embed
#SBATCH --partition=gpu
#SBATCH --array=0-9%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/lustre/scratch/%u/phinet/logs/embed_%A_%a.out

set -eo pipefail
MODELS=(tipsv2_l14 tipsv2_so400M openclip_vitg14 openclip_vith14 openclip_vitb32
        siglip_400M siglip_base siglip2_86M siglip2_400M siglip2_giant)
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
CODE=$HOME/phinet/revision_pipeline
source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate phinet
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
cd /lustre/scratch/$USER/phinet
echo "start $M $(date)  node $(hostname)"
python $CODE/cache_embeddings.py --models $M --batch-size 64
echo "images done $(date)"
python $CODE/cache_text.py --models $M
echo "end $(date)"
