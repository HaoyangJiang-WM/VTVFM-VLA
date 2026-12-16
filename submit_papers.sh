#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J aloha-vqbet -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_vqbet_%j.out --wrap="$P gulf_aloha_baselines.py --policy vqbet --steps 3000 --exec_steps 15 --out_json res_aloha_vqbet.json"
sbatch -J aloha-pi05 -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:30:00 -o logs/aloha_pi05_%j.out --wrap="$P gulf_aloha_baselines.py --policy pi05 --steps 3000 --batch_size 8 --exec_steps 25 --out_json res_aloha_pi05.json"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
