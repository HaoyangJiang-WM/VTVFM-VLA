#!/usr/bin/env bash
#SBATCH --job-name=so100-hyb05
#SBATCH --partition=batch
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/sciclone/scr10/hjiang16/vtvfm_vla/logs/so100_hyb05_%j.out
#SBATCH --error=/sciclone/scr10/hjiang16/vtvfm_vla/logs/so100_hyb05_%j.err

set -euo pipefail
export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface
export TMPDIR=/sciclone/scr10/hjiang16/.tmp
cd /sciclone/scr10/hjiang16/vtvfm_vla
source .venv/bin/activate
python gulf_so100_experiment.py --mode vtv_hybrid --sigma_v 0.05 --steps 2000 --batch_size 16 --eval_every 500 --out_json /sciclone/scr10/hjiang16/vtvfm_vla/res_so100_hyb_sv005.json
