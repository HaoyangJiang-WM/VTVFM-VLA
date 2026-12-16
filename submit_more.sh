#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J aloha-act6k -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_act6k_%j.out --wrap="$P gulf_aloha_baselines.py --policy act --steps 6000 --exec_steps 15 --out_json res_aloha_act_6k.json"
sbatch -J aloha-base6k -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:30:00 -o logs/aloha_base6k_%j.out --wrap="$P gulf_aloha_rollout.py --mode baseline --steps 6000 --exec_steps 15 --num_steps_eval 10 --out_json res_aloha_base_6k.json"
sbatch -J aloha-bbest -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:30:00 -o logs/aloha_bbest_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 3.5 --stoch_sigma 0.7 --warm_start 0.3 --exec_steps 15 --num_steps_eval 10 --steps 6000 --out_json res_aloha_b_best.json --save_gif aloha_b_best.gif"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
