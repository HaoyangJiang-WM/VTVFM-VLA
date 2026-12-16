#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J aloha-bsweet -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_bsweet_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 2.5 --stoch_sigma 0.7 --exec_steps 25 --num_steps_eval 5 --steps 3000 --out_json res_aloha_b_sweet.json --save_gif aloha_b_sweet.gif"
sbatch -J aloha-b6k25 -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:30:00 -o logs/aloha_b6k25_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 2.0 --stoch_sigma 0.7 --exec_steps 25 --num_steps_eval 5 --steps 6000 --out_json res_aloha_b_6k25.json --save_gif aloha_b_6k25.gif"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
