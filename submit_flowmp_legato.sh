#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J aloha-flowmp -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_flowmp_%j.out --wrap="$P gulf_aloha_flowmp_legato.py --method flowmp --steps 3000 --out_json res_aloha_flowmp.json --save_gif aloha_flowmp.gif"
sbatch -J aloha-legato -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_legato_%j.out --wrap="$P gulf_aloha_flowmp_legato.py --method legato --steps 3000 --out_json res_aloha_legato.json --save_gif aloha_legato.gif"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
