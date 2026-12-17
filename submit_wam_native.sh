#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/FastWAM
export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface
export MUJOCO_GL=egl
export PYTHONPATH=/sciclone/scr10/hjiang16/FastWAM/src:/sciclone/scr10/hjiang16/FastWAM
PY=/sciclone/scr10/hjiang16/vtvfm_vla/.venv/bin/python

CKPT=$($PY -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('yuanty/fastwam', 'libero_uncond_2cam224.pt'))")
STATS=$($PY -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('yuanty/fastwam', 'libero_uncond_2cam224_dataset_stats.json'))")

sbatch -J wam-native -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=64G -t 00:30:00 -o /sciclone/scr10/hjiang16/vtvfm_vla/logs/wam_native_%j.out --wrap="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl DIFFSYNTH_DOWNLOAD_SOURCE=huggingface PYTHONPATH=/sciclone/scr10/hjiang16/FastWAM/src:/sciclone/scr10/hjiang16/FastWAM; $PY experiments/libero/eval_libero_single.py task=libero_uncond_2cam224_1e-4 ckpt=$CKPT model.skip_dit_load_from_pretrain=true model.redirect_common_files=false EVALUATION.dataset_stats_path=$STATS EVALUATION.sigma_shift=1.0 EVALUATION.task_suite_name=libero_spatial EVALUATION.task_id=0 EVALUATION.num_trials=10"
