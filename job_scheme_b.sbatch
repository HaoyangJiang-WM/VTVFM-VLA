#!/usr/bin/env bash
#SBATCH --job-name=scheme-b
#SBATCH --partition=batch
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/sciclone/scr10/hjiang16/vtvfm_vla/logs/scheme_b_%j.out
#SBATCH --error=/sciclone/scr10/hjiang16/vtvfm_vla/logs/scheme_b_%j.err

set -euo pipefail
export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface
export TMPDIR=/sciclone/scr10/hjiang16/.tmp
export SDL_VIDEODRIVER=dummy
cd /sciclone/scr10/hjiang16/vtvfm_vla
source .venv/bin/activate
python gulf_pusht_rollout.py --mode vtv --sigma_v 0.5 --v_dropout 0.0 --pred_type x1 --bridge_mode vtv_stochastic --stoch_sigma 1.0 --steps 5000 --batch_size 32 --out_json /sciclone/scr10/hjiang16/vtvfm_vla/res_scheme_b.json
