#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J aloha-diff -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_diff_%j.out --wrap="$P gulf_aloha_baselines.py --policy diffusion --steps 3000 --out_json res_aloha_diffusion.json --save_gif aloha_diffusion.gif"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
