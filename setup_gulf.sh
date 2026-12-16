#!/usr/bin/env bash
set -euo pipefail
rm -rf /sciclone/home/hjiang16/.cache/uv || true
mkdir -p /sciclone/scr10/hjiang16/vtvfm_vla /sciclone/scr10/hjiang16/.cache/uv /sciclone/scr10/hjiang16/.cache/huggingface /sciclone/scr10/hjiang16/.tmp

export UV_CACHE_DIR=/sciclone/scr10/hjiang16/.cache/uv
export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface
export TMPDIR=/sciclone/scr10/hjiang16/.tmp

cd /sciclone/scr10/hjiang16/vtvfm_vla

if [ ! -d lerobot ]; then
  git clone --depth 1 https://github.com/huggingface/lerobot.git
fi

module load uv/0.13.1 python/3.12.7 cuda/12.4
uv venv .venv --python 3.12 --clear
source .venv/bin/activate
uv pip install -e "./lerobot[smolvla,dataset]"
python -c "import torch; print('GULF TORCH:', torch.__version__, 'CUDA_BUILTIN:', torch.version.cuda)"
