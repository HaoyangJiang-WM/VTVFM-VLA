#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J lib-sp-base -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:30:00 -o logs/lib_sp_base_%j.out --wrap="$P gulf_libero_closed_loop.py --mode baseline --num_steps_eval 10 --steps 4000 --out_json res_libero_sp_base.json --save_gif libero_sp_base.gif"
sbatch -J lib-sp-vtv -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:30:00 -o logs/lib_sp_vtv_%j.out --wrap="$P gulf_libero_closed_loop.py --mode scheme_b --lam 2.0 --stoch_sigma 0.35 --sigma_v 0.25 --gp_lengthscale 2.0 --num_steps_eval 10 --steps 4000 --out_json res_libero_sp_vtv.json --save_gif libero_sp_vtv.gif"
sbatch -J lib-sp-a -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:30:00 -o logs/lib_sp_a_%j.out --wrap="$P gulf_libero_closed_loop.py --mode scheme_a --gp_lengthscale 2.0 --num_steps_eval 10 --steps 4000 --out_json res_libero_sp_a.json --save_gif libero_sp_a.gif"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
