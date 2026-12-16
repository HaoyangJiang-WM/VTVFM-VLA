#!/usr/bin/env bash
#SBATCH --job-name=aloha-bl2
#SBATCH --partition=batch
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/sciclone/scr10/hjiang16/vtvfm_vla/logs/aloha_bl2_%j.out
#SBATCH --error=/sciclone/scr10/hjiang16/vtvfm_vla/logs/aloha_bl2_%j.err

set -euo pipefail
export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface
export TMPDIR=/sciclone/scr10/hjiang16/.tmp
export MUJOCO_GL=egl
cd /sciclone/scr10/hjiang16/vtvfm_vla
source .venv/bin/activate
python gulf_aloha_rollout.py --mode scheme_b --lam 2.0 --steps 3000 --batch_size 16 --out_json /sciclone/scr10/hjiang16/vtvfm_vla/res_aloha_scheme_b_lam2.json --save_gif /sciclone/scr10/hjiang16/vtvfm_vla/aloha_scheme_b_lam2.gif
