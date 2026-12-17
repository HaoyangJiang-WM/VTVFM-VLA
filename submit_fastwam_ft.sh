#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J wam-ft-base -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=64G -t 02:00:00 -o logs/wam_ft_base_%j.out --wrap="$P gulf_fastwam_vtv.py --mode baseline --batch_size 1 --steps 1500 --out_json res_fastwam_ft_base.json"
sbatch -J wam-ft-vtv -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=64G -t 02:00:00 -o logs/wam_ft_vtv_%j.out --wrap="$P gulf_fastwam_vtv.py --mode vtv_scheme_b --batch_size 1 --steps 1500 --out_json res_fastwam_ft_vtv.json"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
