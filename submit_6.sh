#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J aloha-act -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_act_%j.out --wrap="$P gulf_aloha_baselines.py --policy act --steps 3000 --out_json res_aloha_act.json --save_gif aloha_act.gif"
sbatch -J aloha-diff -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_diff_%j.out --wrap="$P gulf_aloha_baselines.py --policy diffusion --steps 3000 --out_json res_aloha_diffusion.json --save_gif aloha_diffusion.gif"
sbatch -J aloha-bl5 -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_bl5_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 5.0 --stoch_sigma 1.0 --steps 3000 --out_json res_aloha_b_lam5.json"
sbatch -J aloha-bss03 -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_bss03_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 2.0 --stoch_sigma 0.35 --steps 3000 --out_json res_aloha_b_lam2_ss035.json"
sbatch -J aloha-bws -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/aloha_bws_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 5.0 --stoch_sigma 0.35 --warm_start 0.5 --exec_steps 15 --num_steps_eval 10 --steps 3000 --out_json res_aloha_b_ws.json --save_gif aloha_b_ws.gif"
sbatch -J aloha-b6k -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:30:00 -o logs/aloha_b6k_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 5.0 --stoch_sigma 0.35 --num_steps_eval 10 --steps 6000 --out_json res_aloha_b_6k.json --save_gif aloha_b_6k.gif"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
