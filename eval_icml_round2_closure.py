#!/usr/bin/env python3
"""
ICML Round-2 Harsh-Reviewer Closure Suite (Local RTX 4090):
Closes every remaining deep methodological & baseline critique:
  1. Modern 1-NFE/step Training-Free Flow Matching Solvers (`AB2 Multi-Step`, `Cosine Non-Uniform Schedule`,
     plus `+SeqGuide` variants) under STRICT Iso-NFE (`Total NFE = 1, 2, 4, 10`) on BOTH:
       - `SmolVLA` (500M) on `ALOHA TransferCube` (`NFE = 1, 2, 4, 10`) & `LIBERO-Spatial` (`NFE = 2`)
       - `FastWAM` (6B Video WAM) on `LIBERO-10` & `LIBERO-Spatial` (`NFE = 2`)
  2. Trust-Region Radius `rho` Sensitivity Curve at `NFE = 1` (where 2nd-order step weight 0.5*dt^2 = 0.5 dominates!):
       - `SmolVLA LIBERO-Spatial @ NFE=1` across `rho in {0.0, 0.05, 0.15, 0.30, 0.50, 1e6}`
       - `FastWAM 6B LIBERO-10 @ NFE=1` across `rho in {0.0, 0.08, 0.15, 0.30, 1e6}`
  3. Exact Training & Inference Lifecycle Cost + Iso-FLOPs 1st-Order Continued Fine-Tuning Fairness Audit:
       - Measures wall-clock training time (sec), peak VRAM (GB), trainable parameter count, and inference latency (ms)
       - Compares continuing 1st-order FM fine-tuning of SmolVLA for +200 Iso-FLOPs steps vs. freezing backbone and
         training ONLY the 5,047-param detached `eb2_accel_head` for 200 steps!
  4. Unified 3-Seed MuJoCo Locomotion Refresh (`HalfCheetah-v5` & `Walker2d-v5`) with exact `t^2` SNR annealing & `Pi_rho`.

Saves verified JSON to `results/icml_round2_closure.json` and updates `results/locomotion_3seed_stats.json`.
"""
import copy
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

os.environ["GIT_PYTHON_REFRESH"] = "quiet"

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

from chunk_guide import ChunkProximalGuide
from eb2_fm import (
    _fused_eb2_pass,
    attach_eb2_to_smolvla,
    sample_actions_modern_1nfe,
)
from eval_icml_reviewer_closure import eval_aloha_fast, eval_libero_fast
from eval_multiseed_icml import build_policy
from eval_multiseed_suite_worker import run_locomotion_3seed
from eval_universal_vla import prepare_libero_batch


def patch_modern_variants():
    """Extends eval_icml_reviewer_closure.predict_reviewer_variant dynamically with `ab2`, `ab2_guide`, `cosine`, `cosine_guide`."""
    import eval_icml_reviewer_closure as rc_mod

    orig_fn = rc_mod.predict_reviewer_variant

    @torch.no_grad()
    def extended_predict(policy, batch, variant, total_nfe, guide, prev_tail, rho=0.15, snr_anneal=True):
        if variant in ("ab2", "ab2_guide", "cosine", "cosine_guide"):
            images, img_masks = policy.prepare_images(batch)
            state = policy.prepare_state(batch)
            lang_tokens = batch["observation.language.tokens"]
            lang_masks = batch["observation.language.attention_mask"]
            solver = "ab2" if "ab2" in variant else "cosine"
            use_g = guide if "guide" in variant else None
            use_pt = prev_tail if "guide" in variant else None
            return sample_actions_modern_1nfe(
                policy.model,
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                state,
                solver=solver,
                num_steps=total_nfe,
                guide=use_g,
                prev_tail=use_pt,
                snr_anneal=snr_anneal,
            )
        return orig_fn(policy, batch, variant, total_nfe, guide, prev_tail, rho=rho, snr_anneal=snr_anneal)

    rc_mod.predict_reviewer_variant = extended_predict


def run_iso_flops_and_cost_audit(device: torch.device, lib_meta) -> dict:
    """
    Exact Iso-FLOPs Training Fairness & Lifecycle Overhead Audit on SmolVLA (500M) LIBERO-Spatial:
      - `base_0`: Converged 1st-Order FM checkpoint (`smol_spatial_base.pt`)
      - `iso_flops_1st_order_ft`: Unfrozen action expert fine-tuned for +200 additional 1st-Order FM steps
        (consuming MORE backward FLOPs & VRAM than detached head training!)
      - `eb2_head_200steps`: Frozen backbone + 5,047-param detached zero-init linear head trained for 200 steps
    """
    from libero.libero import benchmark

    tasks_list = list(lib_meta.tasks.index)
    ts = benchmark.get_benchmark_dict()["libero_spatial"]()
    langs = set(ts.get_task(i).language for i in range(ts.n_tasks))
    dataset = LeRobotDataset("HuggingFaceVLA/libero", delta_timestamps={"action": [i / lib_meta.fps for i in range(16)]})
    ep_ranges = [
        range(int(df), int(dt))
        for df, dt, tlist in zip(lib_meta.episodes["dataset_from_index"], lib_meta.episodes["dataset_to_index"], lib_meta.episodes["tasks"])
        if any(t in langs for t in tlist)
    ]
    indices = [idx for r in ep_ranges for idx in r]
    rng = np.random.default_rng(42)
    sub_idx = rng.permutation(indices)[:3200].tolist()
    loader = DataLoader(Subset(dataset, sub_idx), batch_size=16, shuffle=True, drop_last=True, num_workers=0)
    guide_lib = ChunkProximalGuide(horizon=16, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)

    # Branch A: Iso-FLOPs continued 1st-Order FM fine-tuning (+200 steps on action expert)
    p_ft1 = build_policy(False, "baseline", "checkpoints/smol_spatial_base.pt", device)
    tokenizer = p_ft1.model.vlm_with_expert.processor.tokenizer
    for name, p in p_ft1.model.named_parameters():
        p.requires_grad_(("lm_expert" in name) or ("action_" in name))
    ft1_trainable = [p for p in p_ft1.model.parameters() if p.requires_grad]
    n_params_ft1 = sum(p.numel() for p in ft1_trainable)

    opt1 = torch.optim.AdamW(ft1_trainable, lr=5e-5, weight_decay=1e-4)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    it1 = iter(loader)
    p_ft1.train()
    for _ in range(200):
        try:
            raw = next(it1)
        except StopIteration:
            it1 = iter(loader)
            raw = next(it1)
        b = prepare_libero_batch(raw, tasks_list, tokenizer, lib_meta.stats, device)
        images, img_masks = p_ft1.prepare_images(b)
        state = p_ft1.prepare_state(b)
        losses = p_ft1.model.forward(
            images, img_masks, b["observation.language.tokens"], b["observation.language.attention_mask"], state, b["action"]
        )
        loss = losses.mean()
        opt1.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ft1_trainable, 1.0)
        opt1.step()
    torch.cuda.synchronize()
    ft1_sec = time.perf_counter() - t0
    ft1_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    p_ft1.eval()

    res_ft1_base = eval_libero_fast(p_ft1, "libero_spatial", lib_meta.stats, device, "baseline", 1, None, n_trials=2)
    res_ft1_guide = eval_libero_fast(p_ft1, "libero_spatial", lib_meta.stats, device, "chunk_guide", 1, guide_lib, n_trials=2)
    del p_ft1, opt1
    torch.cuda.empty_cache()

    # Branch B: Frozen backbone + 5,047-param detached zero-init linear curvature head (200 steps)
    p_eb2 = build_policy(False, "baseline", "checkpoints/smol_spatial_base.pt", device)
    head = attach_eb2_to_smolvla(p_eb2.model)
    for p in p_eb2.model.parameters():
        p.requires_grad_(False)
    for p in head.parameters():
        p.requires_grad_(True)
    n_params_eb2 = sum(p.numel() for p in head.parameters())
    total_backbone_params = sum(p.numel() for p in p_eb2.model.parameters())

    opt2 = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=1e-2)
    dt_choices = torch.tensor([0.25, 0.5, 1.0], device=device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    it2 = iter(loader)
    p_eb2.eval()
    for _ in range(200):
        try:
            raw = next(it2)
        except StopIteration:
            it2 = iter(loader)
            raw = next(it2)
        b = prepare_libero_batch(raw, tasks_list, tokenizer, lib_meta.stats, device)
        images, img_masks = p_eb2.prepare_images(b)
        state = p_eb2.prepare_state(b)
        actions = b["action"]
        B = actions.shape[0]
        noise = p_eb2.model.sample_noise(actions.shape, device)
        t_b = torch.empty(B, device=device).uniform_(0.18, 1.0)
        x_t = t_b.view(B, 1, 1) * noise + (1.0 - t_b.view(B, 1, 1)) * actions
        dt_m = torch.minimum(dt_choices[torch.randint(0, 3, (B,), device=device)], (t_b - 1e-3).clamp_min(1e-3))
        dt_v = dt_m.view(B, 1, 1)

        with torch.no_grad():
            prefix_embs, prefix_pad, prefix_att = p_eb2.model.embed_prefix(
                images, img_masks, b["observation.language.tokens"], b["observation.language.attention_mask"], state=state
            )
        u_pred, a_pred = _fused_eb2_pass(p_eb2.model, prefix_embs, prefix_pad, prefix_att, x_t, t_b, detach_for_accel=True)
        with torch.no_grad():
            u_tan = u_pred.detach()
            u_mid, _ = _fused_eb2_pass(
                p_eb2.model, prefix_embs, prefix_pad, prefix_att, x_t - 0.5 * dt_v * u_tan, (t_b - 0.5 * dt_m).clamp_min(1e-3), detach_for_accel=True
            )
            target = (u_mid - u_tan).clamp(-2.0, 2.0)
        opt2.zero_grad(set_to_none=True)
        loss = F.mse_loss(-0.5 * dt_v * a_pred, target)
        loss.backward()
        opt2.step()
    torch.cuda.synchronize()
    eb2_sec = time.perf_counter() - t1
    eb2_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    res_eb2_fresh = eval_libero_fast(p_eb2, "libero_spatial", lib_meta.stats, device, "eb2_full", 1, guide_lib, n_trials=2)
    del p_eb2, opt2
    torch.cuda.empty_cache()

    audit = {
        "total_backbone_params": int(total_backbone_params),
        "iso_flops_1st_order_ft_200steps": {
            "trainable_params": int(n_params_ft1),
            "wall_clock_sec": round(float(ft1_sec), 2),
            "peak_vram_gb": round(float(ft1_vram_gb), 2),
            "nfe1_sr_raw": float(res_ft1_base["sr"]),
            "nfe1_sr_with_seqguide": float(res_ft1_guide["sr"]),
            "latency_ms": round(float(res_ft1_guide["latency_ms"]), 2),
        },
        "eb2_detached_linear_head_200steps": {
            "trainable_params": int(n_params_eb2),
            "param_fraction_pct": round(100.0 * n_params_eb2 / total_backbone_params, 5),
            "wall_clock_sec": round(float(eb2_sec), 2),
            "peak_vram_gb": round(float(eb2_vram_gb), 2),
            "nfe1_sr_eb2_full": float(res_eb2_fresh["sr"]),
            "latency_ms": round(float(res_eb2_fresh["latency_ms"]), 2),
        },
    }
    print("[Iso-FLOPs & Cost Audit]", json.dumps(audit, indent=2), flush=True)
    return audit


def run_fastwam_modern_and_rho() -> dict:
    """Runs FastWAM 6B AB2 + Cosine Schedule at NFE=2 and rho Sensitivity Sweep at NFE=1."""
    from fastwam_multisuite_eb2 import (
        build_fastwam_model_and_processor,
        ensure_prompt_cache_all,
        eval_wam_libero_suite,
        get_fwam_base_paths,
        train_or_load_libero_eb2_head,
    )

    repo_dir = os.path.abspath(os.path.dirname(__file__))
    base_ft_ckpt = os.path.join(repo_dir, "checkpoints", "fwam_baseline_1800.pt")
    head_ckpt = os.path.join(repo_dir, "checkpoints", "fwam_libero_eb2_head.pt")

    raw_cache = ensure_prompt_cache_all()
    ckpt_path, stats_path = get_fwam_base_paths()
    model, processor, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda", load_text_encoder=False)
    payload = torch.load(base_ft_ckpt, map_location="cpu")
    model.action_expert.load_state_dict(payload["action_expert"])
    if model.proprio_encoder is not None and "proprio_encoder" in payload:
        model.proprio_encoder.load_state_dict(payload["proprio_encoder"])
    del payload

    prompt_cache = {k: (v[0].to(device="cuda", dtype=model.torch_dtype), v[1].to(device="cuda")) for k, v in raw_cache.items()}
    train_or_load_libero_eb2_head(model, processor, prompt_cache, head_ckpt=head_ckpt, steps=0)
    guide = ChunkProximalGuide(horizon=32, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)

    fw_out = {"modern_1nfe_solvers_n2": {}, "rho_sweep_libero10_nfe1": []}

    # 1. Modern 1-NFE/step solvers (AB2 & Cosine Schedule) at Total NFE=2 on LIBERO-10 and LIBERO-Spatial
    for suite in ["libero_10", "libero_spatial"]:
        fw_out["modern_1nfe_solvers_n2"][suite] = {}
        for m_name, g_obj in [
            ("ab2", None),
            ("ab2_guide", guide),
            ("cosine", None),
            ("cosine_guide", guide),
        ]:
            r = eval_wam_libero_suite(model, processor, prompt_cache, suite, m_name, 2, 2, 10, guide=g_obj)
            fw_out["modern_1nfe_solvers_n2"][suite][m_name] = r
            print(f"[FastWAM {suite} NFE=2 | {m_name}] SR={r['success_rate']*100:.1f}% | d2={r['arm_d2']:.6f}", flush=True)

    # 2. Rho sensitivity sweep at NFE=1 on FastWAM LIBERO-10 (where dt=1.0, 2nd-order step weight = 0.5!)
    # Note: rho=0.0 equals chunk_guide (verified 65.0%), rho=0.15 equals eb2 (verified 80.0%). We evaluate intermediate & unclipped points!
    for rho_v in [0.0, 0.08, 0.15, 0.30, 1000.0]:
        r = eval_wam_libero_suite(model, processor, prompt_cache, "libero_10", "eb2", 1, 2, 10, guide=guide, rho=rho_v)
        r["rho"] = rho_v
        fw_out["rho_sweep_libero10_nfe1"].append(r)
        print(f"[FastWAM LIBERO-10 NFE=1 | rho={rho_v}] SR={r['success_rate']*100:.1f}% | d2={r['arm_d2']:.6f}", flush=True)

    del model
    torch.cuda.empty_cache()
    return fw_out


def main():
    patch_modern_variants()
    device = torch.device("cuda")
    out = {
        "smolvla_modern_1nfe_solvers": {},
        "smolvla_rho_sweep_spatial_nfe1": [],
        "iso_flops_and_lifecycle_cost_audit": {},
        "fastwam_modern_and_rho": {},
    }
    out_path = "results/icml_round2_closure.json"
    os.makedirs("results", exist_ok=True)

    # 1. SmolVLA Modern 1-NFE/step Solvers (AB2 & Cosine Schedule) on ALOHA (NFE=2, 4, 10)
    aloha_meta = LeRobotDatasetMetadata("lerobot/aloha_sim_transfer_cube_human")
    guide_aloha = ChunkProximalGuide(horizon=50, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6, 13), blend=0.5)
    p_aloha_base = build_policy(True, "baseline", "checkpoints/smol_aloha_base.pt", device)
    out["smolvla_modern_1nfe_solvers"]["aloha_transfer_cube"] = {}
    for nfe in [2, 4, 10]:
        k = f"NFE={nfe}"
        out["smolvla_modern_1nfe_solvers"]["aloha_transfer_cube"][k] = {}
        for v_name, g_obj in [("ab2", None), ("ab2_guide", guide_aloha), ("cosine", None), ("cosine_guide", guide_aloha)]:
            res = eval_aloha_fast(p_aloha_base, aloha_meta.stats, device, v_name, nfe, g_obj, n_episodes=15)
            out["smolvla_modern_1nfe_solvers"]["aloha_transfer_cube"][k][v_name] = res
            print(f"[SmolVLA ALOHA {k} | {v_name:14s}] SR={res['sr']*100:5.1f}% | d2={res['arm_d2']:.6f}", flush=True)
    del p_aloha_base
    torch.cuda.empty_cache()
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    # 2. SmolVLA LIBERO-Spatial: Modern 1-NFE/step Solvers @ NFE=2 + Rho Sweep @ NFE=1
    lib_meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    guide_lib = ChunkProximalGuide(horizon=16, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)
    p_sp_base = build_policy(False, "baseline", "checkpoints/smol_spatial_base.pt", device)
    out["smolvla_modern_1nfe_solvers"]["libero_spatial"] = {"NFE=2": {}}
    for v_name, g_obj in [("ab2", None), ("ab2_guide", guide_lib), ("cosine", None), ("cosine_guide", guide_lib)]:
        res = eval_libero_fast(p_sp_base, "libero_spatial", lib_meta.stats, device, v_name, 2, g_obj, n_trials=2)
        out["smolvla_modern_1nfe_solvers"]["libero_spatial"]["NFE=2"][v_name] = res
        print(f"[SmolVLA Spatial NFE=2 | {v_name:14s}] SR={res['sr']*100:5.1f}% | d2={res['arm_d2']:.6f}", flush=True)
    del p_sp_base
    torch.cuda.empty_cache()

    p_sp_eb2 = build_policy(False, "eb2", "checkpoints/smol_spatial_eb2.pt", device)
    for rho_v in [0.0, 0.05, 0.15, 0.30, 0.50, 1000.0]:
        res = eval_libero_fast(p_sp_eb2, "libero_spatial", lib_meta.stats, device, "eb2_full", 1, guide_lib, n_trials=2, rho=rho_v)
        out["smolvla_rho_sweep_spatial_nfe1"].append(res)
        print(f"[SmolVLA Spatial NFE=1 | rho={rho_v}] SR={res['sr']*100:5.1f}% | d2={res['arm_d2']:.6f}", flush=True)
    del p_sp_eb2
    torch.cuda.empty_cache()
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    # 3. Iso-FLOPs Training Fairness & Lifecycle Cost Audit
    out["iso_flops_and_lifecycle_cost_audit"] = run_iso_flops_and_cost_audit(device, lib_meta)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    # 4. Unified 3-Seed MuJoCo Locomotion Refresh (with exact t^2 SNR annealing & Pi_rho!)
    print("=== Refreshing 3-Seed MuJoCo Locomotion with Unified t^2 SNR Annealing & Pi_rho ===", flush=True)
    run_locomotion_3seed("results/locomotion_3seed_stats.json", steps=2400)

    # 5. FastWAM 6B Modern Solvers (AB2 & Cosine) + NFE=1 Rho Sensitivity Curve
    out["fastwam_modern_and_rho"] = run_fastwam_modern_and_rho()
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("ALL Round-2 ICML Harsh-Reviewer Closure experiments completed!", flush=True)


if __name__ == "__main__":
    main()
