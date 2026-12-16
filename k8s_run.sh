#!/usr/bin/env bash
set -euo pipefail
export UV_CACHE_DIR=/data10/.cache/uv
export HF_HOME=/data10/.cache/huggingface
export TMPDIR=/data10/.tmp
export MUJOCO_GL=egl
export SDL_VIDEODRIVER=dummy

mkdir -p /data10/.cache/uv /data10/.cache/huggingface /data10/.tmp /data10/vtvfm_vla/logs

(
  flock -x 200
  if [ ! -f /data10/vtvfm_vla/.venv_3d_ready ]; then
    pip install -q --no-cache-dir uv
    uv venv /data10/vtvfm_vla/.venv --python 3.12 --clear
    source /data10/vtvfm_vla/.venv/bin/activate
    uv pip install -e "/data10/vtvfm_vla/lerobot[smolvla,dataset]" "gym-aloha>=0.1.5,<0.2.0" "hf-libero>=0.1.6,<0.2.0" "scipy>=1.14.0,<2.0.0"
    touch /data10/vtvfm_vla/.venv_3d_ready
  fi
) 200>/data10/vtvfm_vla/.venv.lock

source /data10/vtvfm_vla/.venv/bin/activate
cd /data10/vtvfm_vla
nvidia-smi
exec "$@"
