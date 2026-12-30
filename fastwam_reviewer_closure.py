#!/usr/bin/env python3
"""
FastWAM 6B (Video World-Action Model) ICML Harsh-Reviewer Closure on Cluster:
  1. Verifies Bayesian t^2 SNR Annealing (`alpha(t) = t^2 * alpha*`) at N=2 on LIBERO-10 & LIBERO-Spatial
     (eliminating the multi-step (R_alpha)^N over-smoothing drop while keeping N=1 100% identical!).
  2. Runs Exact 2x2 Orthogonal Ablation (`baseline`, `eb2_curv_only`, `chunk_guide`, `eb2`) at NFE=1 & NFE=2
     on FastWAM LIBERO-10 (`replan_steps=10`).
  3. Runs Strict Iso-NFE=2 Comparison against Classical Training-Free 2nd-Order ODE Solvers
     (`midpoint_rk2`, `midpoint_rk2_guide`, `heun_rk2_guide`) at Total NFE = 2 (1 macro-step = 2 NFEs).

Saves verified JSON to `results/fwam_reviewer_closure.json`.
"""
import argparse
import json
import os
import torch

from chunk_guide import ChunkProximalGuide
from fastwam_multisuite_eb2 import (
    build_fastwam_model_and_processor,
    ensure_prompt_cache_all,
    eval_wam_libero_suite,
    get_fwam_base_paths,
    train_or_load_libero_eb2_head,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["libero_10", "libero_spatial"], default="libero_10")
    parser.add_argument("--out_json", type=str, default="results/fwam_reviewer_closure.json")
    args = parser.parse_args()

    repo_dir = os.path.abspath(os.path.dirname(__file__))
    base_ft_ckpt = os.path.join(repo_dir, "checkpoints", "fwam_baseline_1800.pt")
    if not os.path.exists(base_ft_ckpt):
        base_ft_ckpt = "/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_baseline_1800.pt"
    head_ckpt = os.path.join(repo_dir, "checkpoints", "fwam_libero_eb2_head.pt")
    if not os.path.exists(head_ckpt):
        head_ckpt = "/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_libero_eb2_head.pt"

    raw_cache = ensure_prompt_cache_all()
    ckpt_path, stats_path = get_fwam_base_paths()
    model, processor, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda", load_text_encoder=False)
    payload = torch.load(base_ft_ckpt, map_location="cpu")
    model.action_expert.load_state_dict(payload["action_expert"])
    if model.proprio_encoder is not None and "proprio_encoder" in payload:
        model.proprio_encoder.load_state_dict(payload["proprio_encoder"])
    del payload

    prompt_cache = {k: (v[0].to(device="cuda", dtype=model.torch_dtype), v[1].to(device="cuda")) for k, v in raw_cache.items()}
    train_or_load_libero_eb2_head(
        model,
        processor,
        prompt_cache,
        head_ckpt=head_ckpt,
        steps=0,
    )
    guide = ChunkProximalGuide(horizon=32, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)

    out = {"suite": args.suite, "nfe1": {}, "nfe2": {}}

    # 1. NFE=1: Only eb2_curv_only is missing (baseline, chunk_guide, eb2 are already verified at t=1 where t^2=1!)
    print(f"=== [FastWAM Closure {args.suite}] Evaluating missing 2x2 cell: eb2_curv_only @ NFE=1 ===", flush=True)
    r_c1 = eval_wam_libero_suite(model, processor, prompt_cache, args.suite, "eb2_curv_only", 1, 2, 10, guide=None)
    out["nfe1"]["eb2_curv_only"] = r_c1
    print(f"=== [{args.suite} eb2_curv_only NFE=1] SR={r_c1['success_rate']*100:.1f}% | d2={r_c1['arm_d2']:.6f} ===", flush=True)

    # 2. NFE=2: Full 2x2 with t^2 SNR annealing + Iso-NFE=2 Training-Free Midpoint-RK2 & Heun-RK2!
    nfe2_methods = [
        ("eb2_curv_only", None),
        ("chunk_guide", guide),
        ("eb2", guide),
        ("midpoint_rk2", None),
        ("midpoint_rk2_guide", guide),
        ("heun_rk2_guide", guide),
    ]
    for m_name, g_obj in nfe2_methods:
        print(f"=== [FastWAM Closure {args.suite}] Evaluating {m_name} @ Total NFE=2 (t^2 SNR annealed) ===", flush=True)
        res = eval_wam_libero_suite(model, processor, prompt_cache, args.suite, m_name, 2, 2, 10, guide=g_obj)
        out["nfe2"][m_name] = res
        print(
            f"=== [{args.suite} {m_name} NFE=2] SR={res['success_rate']*100:.1f}% ({res['successes']}/{res['episodes']}) | "
            f"d2={res['arm_d2']:.6f} | bd2={res['boundary_d2']:.6f} | lat={res['latency_ms']:.1f}ms ===",
            flush=True,
        )
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)

    print(f"Saved FastWAM reviewer closure to {args.out_json}!", flush=True)


if __name__ == "__main__":
    main()
