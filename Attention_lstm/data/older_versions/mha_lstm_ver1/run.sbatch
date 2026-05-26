#!/bin/bash
#SBATCH --job-name=mha_lstm_ver1
#SBATCH --output=/cfs/earth/scratch/usueland/geolife/models/mha_lstm_ver1/outputs/log_%j.out
#SBATCH --error=/cfs/earth/scratch/usueland/geolife/models/mha_lstm_ver1/outputs/log_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=earth-4
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p /cfs/earth/scratch/usueland/geolife/models/mha_lstm_ver1/outputs

module load USS/2022
module load gcc/9.4.0-pe5.34
module load python/3.9.12-pe5.34
source /cfs/earth/scratch/usueland/geolife/venv/bin/activate

export PYTHONPATH=/cfs/earth/scratch/usueland/geolife${PYTHONPATH:+:$PYTHONPATH}

cd /cfs/earth/scratch/usueland/geolife/models/mha_lstm_ver1
srun python mha_lstm_ver1.py
