#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J lib-cl-base -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:30:00 -o logs/lib_cl_base_%j.out --wrap="$P gulf_libero_closed_loop.py --mode baseline --steps 4000 --out_json res_libero_cl_base.json --save_gif libero_base.gif"
sbatch -J lib-cl-vtv -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:30:00 -o logs/lib_cl_vtv_%j.out --wrap="$P gulf_libero_closed_loop.py --mode scheme_b --lam 2.0 --stoch_sigma 1.0 --steps 4000 --out_json res_libero_cl_vtv.json --save_gif libero_vtv.gif"
sbatch -J wam-smoke -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=64G -t 00:30:00 -o logs/wam_smoke_%j.out --wrap="$P test_fastwam_smoke.py"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
