#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J wam-off -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=64G -t 00:40:00 -o logs/wam_off_%j.out --wrap="$P eval_fastwam_official.py"
