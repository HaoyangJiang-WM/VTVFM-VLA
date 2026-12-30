#!/usr/bin/env python3
"""
Fast 3-Seed Calibration & Locomotion 3-Seed Completer (~10 minutes on RTX 4090):
1. Re-evaluates `eb2` on `libero_spatial (N=1)`, `libero_goal (N=1)`, and `libero_object (N=1, 2)`
   with the fixed 2D/3D `ChunkProximalGuide.guide_x1` + `eb2_fm` trust-region patch, and updates
   `results/multiseed_icml_stats.json` in place.
2. Re-evaluates `aloha_insertion (N=1, 2)` across all 3 methods (`baseline`, `chunk_guide`, `eb2`)
   with the standard `exec_steps=25` matching `eval_universal_vla.py`.
3. Runs 3-seed statistical evaluation (`seeds=[42, 142, 242]`) on `HalfCheetah-v5` and `Walker2d-v5`
   and writes `results/locomotion_3seed_stats.json`.
"""
import json
import os
import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from chunk_guide import ChunkProximalGuide
from eval_multiseed_icml import build_policy, eval_aloha_seeded, eval_libero_seeded, summarize_seeds
from eval_multiseed_suite_worker import run_locomotion_3seed


def main():
    device = torch.device("cuda")
    ms_path = "results/multiseed_icml_stats.json"
    with open(ms_path, "r", encoding="utf-8") as f:
        out_all = json.load(f)

    # 1. Re-evaluate LIBERO `eb2` with fixed 2D/3D guide_x1
    lib_meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    guide_lib = ChunkProximalGuide(horizon=16, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)
    for suite, eb2_ckpt, step_list in [
        ("libero_spatial", "checkpoints/smol_spatial_eb2.pt", [1]),
        ("libero_goal", "checkpoints/smol_goal_eb2.pt", [1]),
        ("libero_object", "checkpoints/smol_obj_eb2.pt", [1, 2]),
    ]:
        p_eb2 = build_policy(False, "eb2", eb2_ckpt, device)
        for n_s in step_list:
            rows = [eval_libero_seeded(p_eb2, suite, lib_meta.stats, device, "eb2", n_s, guide_lib, s) for s in [0, 1, 2]]
            summ = summarize_seeds(rows)
            out_all["suites"][suite][f"N={n_s}"]["eb2"] = summ
            print(
                f"[Patched {suite} N={n_s} eb2] SR={summ['sr_mean']*100:.1f}+/-{summ['sr_std']*100:.1f}% | "
                f"d2={summ['arm_d2_mean']:.6f} | bd2={summ['bd2_mean']:.6f}",
                flush=True,
            )
        del p_eb2
        torch.cuda.empty_cache()
        with open(ms_path, "w", encoding="utf-8") as f:
            json.dump(out_all, f, indent=2)

    # 2. Re-evaluate ALOHA Insertion with aligned exec_steps=25 across all 3 methods
    ins_meta = LeRobotDatasetMetadata("lerobot/aloha_sim_insertion_human")
    guide_aloha = ChunkProximalGuide(horizon=50, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6, 13), blend=0.5)
    p_base = build_policy(True, "baseline", "checkpoints/smol_insertion_base.pt", device)
    p_eb2 = build_policy(True, "eb2", "checkpoints/smol_insertion_eb2.pt", device)
    for n_s in [1, 2]:
        for m_label, pol, m_arg, g_arg in [
            ("baseline", p_base, "baseline", None),
            ("chunk_guide", p_base, "chunk_guide", guide_aloha),
            ("eb2", p_eb2, "eb2", guide_aloha),
        ]:
            rows = [
                eval_aloha_seeded(
                    pol,
                    ins_meta.stats,
                    device,
                    m_arg,
                    n_s,
                    g_arg,
                    "gym_aloha/AlohaInsertion-v0",
                    "Insert the peg into the socket.",
                    s,
                    n_eps=10,
                )
                for s in [0, 1, 2]
            ]
            summ = summarize_seeds(rows)
            out_all["suites"]["aloha_insertion"][f"N={n_s}"][m_label] = summ
            print(
                f"[Patched aloha_insertion N={n_s} {m_label}] Reward={summ['reward_mean']:.2f}+/-{summ['reward_std']:.2f} | "
                f"d2={summ['arm_d2_mean']:.6f}",
                flush=True,
            )
    del p_base, p_eb2
    torch.cuda.empty_cache()
    with open(ms_path, "w", encoding="utf-8") as f:
        json.dump(out_all, f, indent=2)
    print("Updated multiseed_icml_stats.json with patched LIBERO & Insertion 3-seed rows!", flush=True)

    # 3. Run 3-seed MuJoCo Locomotion statistical benchmark (~4 minutes)
    run_locomotion_3seed("results/locomotion_3seed_stats.json", steps=2400)
    print("Completed locomotion_3seed_stats.json!", flush=True)


if __name__ == "__main__":
    main()
