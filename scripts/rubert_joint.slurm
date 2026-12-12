#!/usr/bin/env bash
#SBATCH --job-name=rubert-joint
#SBATCH --partition=p5gpuA100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-rubert-joint-%j.log

set -euo pipefail

runner="$(dirname -- "$0")/rubert_cluster.sh"
if [[ ! -f "$runner" ]]; then
    runner="${SLURM_SUBMIT_DIR:?Запустите sbatch из корня проекта}/scripts/rubert_cluster.sh"
fi

export RUBERT_MODEL=rubert-joint
exec bash "$runner" "$@"
