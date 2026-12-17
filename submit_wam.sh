#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J wam-smoke -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=64G -t 00:30:00 -o logs/wam_smoke_%j.out --wrap="$P test_fastwam_smoke.py"
