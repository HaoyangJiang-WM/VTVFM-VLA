#!/bin/bash
set -e
cd /sciclone/scr10/hjiang16/vtvfm_vla
P="export HF_HOME=/sciclone/scr10/hjiang16/.cache/huggingface MUJOCO_GL=egl PYTHONPATH=/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src; .venv/bin/python"
sbatch -J base-s100 -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/base_s100_%j.out --wrap="$P gulf_aloha_rollout.py --mode baseline --seed 100 --steps 3000 --out_json res_aloha_base_s100.json"
sbatch -J base-s200 -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/base_s200_%j.out --wrap="$P gulf_aloha_rollout.py --mode baseline --seed 200 --steps 3000 --out_json res_aloha_base_s200.json"
sbatch -J bl2-s100 -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/bl2_s100_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 2.0 --stoch_sigma 1.0 --seed 100 --steps 3000 --out_json res_aloha_bl2_s100.json"
sbatch -J bl2-s200 -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/bl2_s200_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 2.0 --stoch_sigma 1.0 --seed 200 --steps 3000 --out_json res_aloha_bl2_s200.json"
sbatch -J b-nogp -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/b_nogp_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 2.0 --stoch_sigma 1.0 --gp_lengthscale 0.0 --steps 3000 --out_json res_aloha_b_nogp.json"
sbatch -J b-nohyb -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/b_nohyb_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 2.0 --stoch_sigma 1.0 --no_hybrid --steps 3000 --out_json res_aloha_b_nohyb.json"
sbatch -J bl10 -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/bl10_%j.out --wrap="$P gulf_aloha_rollout.py --mode scheme_b --lam 10.0 --stoch_sigma 1.0 --steps 3000 --out_json res_aloha_bl10.json"
sbatch -J lib-bl2 -p batch --gres=gpu:nvidia_a40:1 -c 6 --mem=48G -t 01:00:00 -o logs/lib_bl2_%j.out --wrap="$P gulf_libero_rollout.py --mode scheme_b --lam 2.0 --steps 3000 --out_json res_libero_scheme_b_lam2.json"
squeue -u hjiang16 -t RUNNING,PENDING -o "%i %j %T %M %R"
