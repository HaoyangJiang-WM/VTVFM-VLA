#!/usr/bin/env python3
"""
Standalone ICML 3-Seed Suite Worker (can run on K8s GPUs or locally in parallel!):
Evaluates saved 1st-Order FM (`baseline`), Sequence-Guided 1st-Order (`chunk_guide`),
and Teacher-Free Coupled 2nd-Order FM (`eb2`) checkpoints across 3 independent random seeds
for a SINGLE specified suite (`aloha_transfer_cube`, `aloha_insertion`, `libero_spatial`,
`libero_goal`, `libero_object`, or `locomotion`).
"""
import argparse
import json
import os
import time
import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from chunk_guide import ChunkProximalGuide
from eval_multiseed_icml import (
    build_policy,
    eval_aloha_seeded,
    eval_libero_seeded,
    summarize_seeds,
)


def run_locomotion_3seed(out_json: str, steps: int = 2400):
    from eval_locomotion_eb2 import run_env_benchmark

    out = {"suite": "locomotion_3seed", "seeds": [42, 142, 242], "envs": {}}
    for env_id in ["HalfCheetah-v5", "Walker2d-v5"]:
        seed_runs = []
        for s in [42, 142, 242]:
            np.random.seed(s)
            torch.manual_seed(s)
            res = run_env_benchmark(env_id, steps=steps, horizon=16, seed=s)
            seed_runs.append(res)
        # Aggregate Mean +/- Std across the 3 training+eval seeds!
        agg = {"alpha_star_mean": float(np.mean([r["alpha_star"] for r in seed_runs])), "methods": {}}
        for m in ["baseline", "naive_fixed_smooth", "spectrum_guide", "eb2"]:
            agg["methods"][m] = {}
            for idx, n_s in enumerate([1, 2, 10]):
                rets = [r["methods"][m][idx]["mean_return"] for r in seed_runs]
                d2s = [r["methods"][m][idx]["action_d2"] for r in seed_runs]
                agg["methods"][m][f"N={n_s}"] = {
                    "return_mean": float(np.mean(rets)),
                    "return_std": float(np.std(rets)),
                    "d2_mean": float(np.mean(d2s)),
                    "d2_std": float(np.std(d2s)),
                    "per_seed_returns": rets,
                }
                print(
                    f"[{env_id} 3-Seed N={n_s} {m}] Return={np.mean(rets):.1f}+/-{np.std(rets):.1f} | d2={np.mean(d2s):.4f}",
                    flush=True,
                )
        out["envs"][env_id] = agg
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(out, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=[
            "aloha_transfer_cube",
            "aloha_insertion",
            "libero_spatial",
            "libero_goal",
            "libero_object",
            "locomotion",
        ],
        required=True,
    )
    parser.add_argument("--n_eps", type=int, default=10)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    if args.suite == "locomotion":
        run_locomotion_3seed(args.out_json)
        return

    device = torch.device("cuda")
    out = {"suite": args.suite, "seeds": [0, 1, 2], "results": {}}

    if args.suite in ("aloha_transfer_cube", "aloha_insertion"):
        if args.suite == "aloha_transfer_cube":
            ds_id = "lerobot/aloha_sim_transfer_cube_human"
            env_id = "gym_aloha/AlohaTransferCube-v0"
            prompt = "Transfer the red cube from the right arm to the left arm."
            base_ckpt = "checkpoints/smol_aloha_base.pt"
            eb2_ckpt = "checkpoints/smol_aloha_eb2.pt"
            step_list = [1, 2, 10]
        else:
            ds_id = "lerobot/aloha_sim_insertion_human"
            env_id = "gym_aloha/AlohaInsertion-v0"
            prompt = "Insert the peg into the socket."
            base_ckpt = "checkpoints/smol_insertion_base.pt"
            eb2_ckpt = "checkpoints/smol_insertion_eb2.pt"
            step_list = [1, 2]

        meta = LeRobotDatasetMetadata(ds_id)
        guide = ChunkProximalGuide(horizon=50, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6, 13), blend=0.5)
        p_base = build_policy(True, "baseline", base_ckpt, device)
        p_eb2 = build_policy(True, "eb2", eb2_ckpt, device)

        for n_s in step_list:
            out["results"][f"N={n_s}"] = {}
            for m_label, pol, m_arg, g_arg in [
                ("baseline", p_base, "baseline", None),
                ("chunk_guide", p_base, "chunk_guide", guide),
                ("eb2", p_eb2, "eb2", guide),
            ]:
                rows = [eval_aloha_seeded(pol, meta.stats, device, m_arg, n_s, g_arg, env_id, prompt, s, n_eps=args.n_eps) for s in [0, 1, 2]]
                summ = summarize_seeds(rows)
                out["results"][f"N={n_s}"][m_label] = summ
                print(
                    f"[{args.suite} N={n_s} {m_label}] SR={summ['sr_mean']*100:.1f}+/-{summ['sr_std']*100:.1f}% | "
                    f"Reward={summ['reward_mean']:.2f}+/-{summ['reward_std']:.2f} | d2={summ['arm_d2_mean']:.6f}",
                    flush=True,
                )
                os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
                with open(args.out_json, "w") as f:
                    json.dump(out, f, indent=2)
        return

    # LIBERO suites
    ckpt_map = {
        "libero_spatial": ("checkpoints/smol_spatial_base.pt", "checkpoints/smol_spatial_eb2.pt", [1, 2]),
        "libero_goal": ("checkpoints/smol_goal_base.pt", "checkpoints/smol_goal_eb2.pt", [1, 2]),
        "libero_object": ("checkpoints/smol_obj_base.pt", "checkpoints/smol_obj_eb2.pt", [1, 2]),
    }
    base_ckpt, eb2_ckpt, step_list = ckpt_map[args.suite]
    lib_meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    guide_lib = ChunkProximalGuide(horizon=16, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)
    p_base = build_policy(False, "baseline", base_ckpt, device)
    p_eb2 = build_policy(False, "eb2", eb2_ckpt, device)

    for n_s in step_list:
        out["results"][f"N={n_s}"] = {}
        for m_label, pol, m_arg, g_arg in [
            ("baseline", p_base, "baseline", None),
            ("chunk_guide", p_base, "chunk_guide", guide_lib),
            ("eb2", p_eb2, "eb2", guide_lib),
        ]:
            rows = [eval_libero_seeded(pol, args.suite, lib_meta.stats, device, m_arg, n_s, g_arg, s) for s in [0, 1, 2]]
            summ = summarize_seeds(rows)
            out["results"][f"N={n_s}"][m_label] = summ
            print(
                f"[{args.suite} N={n_s} {m_label}] SR={summ['sr_mean']*100:.1f}+/-{summ['sr_std']*100:.1f}% | "
                f"d2={summ['arm_d2_mean']:.6f}",
                flush=True,
            )
            os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
            with open(args.out_json, "w") as f:
                json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
