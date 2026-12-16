#!/usr/bin/env bash
set -euo pipefail
export UV_CACHE_DIR=/sciclone/scr10/hjiang16/.cache/uv
export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface
export TMPDIR=/sciclone/scr10/hjiang16/.tmp
cd /sciclone/scr10/hjiang16/vtvfm_vla
source .venv/bin/activate
uv pip install "gym-aloha>=0.1.5,<0.2.0" "hf-libero>=0.1.6,<0.2.0" "scipy>=1.14.0,<2.0.0"
python -c "import gym_aloha; print('gym_aloha OK')"
python -c "import libero; print('libero OK')"
