#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J wam-base -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=64G -t 02:00:00 -o logs/wam_base_%j.out --wrap="$P gulf_fastwam_vtv.py --mode baseline --steps 1000 --out_json res_fastwam_base.json"
sbatch -J wam-vtv -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=64G -t 02:00:00 -o logs/wam_vtv_%j.out --wrap="$P gulf_fastwam_vtv.py --mode vtv_scheme_b --steps 1000 --out_json res_fastwam_vtv.json"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
