#!/usr/bin/env python3
"""
Multi-Suite ICML Evaluation for FastWAM (6B Video World-Action Model: Wan2.2-TI2V-5B + 1B ActionDiT):
Evaluates 1st-Order Flow Matching (`baseline`), Sequence-Guided 1st-Order (`chunk_guide`),
and Teacher-Free Trust-Region Eulerian-Bolza 2nd-Order Flow Matching (`eb2`) across 5 WAM Benchmarks:
  1. LIBERO-Spatial (N=1, 2)
  2. LIBERO-Goal    (N=1, 2)
  3. LIBERO-Object  (N=1, 2)
  4. LIBERO-10      (N=1, 2; standard replan=10 & long open-loop replan=20)
  5. ALOHA Sim TransferCube 14-DoF Bimanual 50Hz (N=1, 2)

100% Teacher-Free, Zero Backbone Drift (freezes converged 1st-order u_theta, trains only
7K-param zero-init Eulerian accel_head via midpoint self-consistency), and Single Unified
Sampling Formula for ALL N >= 1 (zero ad-hoc branching!).
"""
import argparse
import collections
import json
import os
import sys
import time

os.environ["GIT_PYTHON_REFRESH"] = "quiet"

_REPO_DIR = os.path.abspath(os.path.dirname(__file__))
_LOCAL_FWAM = os.path.abspath(os.path.join(_REPO_DIR, "..", "FastWAM"))
FASTWAM_ROOT = _LOCAL_FWAM if os.path.exists(_LOCAL_FWAM) else "/sciclone/scr10/hjiang16/FastWAM"

LOCAL_FWAM_CKPT = (
    os.path.join(_REPO_DIR, "checkpoints", "fastwam_base", "libero_uncond_2cam224.pt")
    if os.path.exists(os.path.join(_REPO_DIR, "checkpoints", "fastwam_base", "libero_uncond_2cam224.pt"))
    else "/sciclone/scr10/hjiang16/.cache/huggingface/hub/blobs/6a/6abd45cf181afa5b899f9a6cb4e25c48938a4b51f4df913f74eb8a49906a4f30"
)
LOCAL_FWAM_STATS = (
    os.path.join(_REPO_DIR, "checkpoints", "fastwam_base", "libero_uncond_2cam224_dataset_stats.json")
    if os.path.exists(os.path.join(_REPO_DIR, "checkpoints", "fastwam_base", "libero_uncond_2cam224_dataset_stats.json"))
    else "/sciclone/scr10/hjiang16/.cache/huggingface/hub/models--yuanty--fastwam/blobs/e8ff7341ad86b9750dc1fbc26250da8c2c05f1a2"
)


def get_fwam_base_paths() -> tuple[str, str]:
    ckpt = LOCAL_FWAM_CKPT if os.path.exists(LOCAL_FWAM_CKPT) else hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224.pt")
    stats = LOCAL_FWAM_STATS if os.path.exists(LOCAL_FWAM_STATS) else hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224_dataset_stats.json")
    return ckpt, stats

for p in [
    os.path.join(FASTWAM_ROOT, "src"),
    FASTWAM_ROOT,
    os.path.join(FASTWAM_ROOT, "experiments", "libero"),
    os.path.join(_REPO_DIR, "lerobot", "src", "lerobot", "policies", "smolvla"),
    _REPO_DIR,
]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from huggingface_hub import hf_hub_download

from chunk_guide import ChunkProximalGuide
from fastwam_vtv_finetune_eval import (
    LiberoFastWAMDataset,
    build_fastwam_model_and_processor,
    center_crop_resize_np,
    compute_video_cache_batch,
)


class EulerianHeadWrapper(nn.Module):
    """Zero-initialized detached 2nd-order Eulerian curvature head on FastWAM action_expert.head."""

    def __init__(self, base_head: nn.Linear):
        super().__init__()
        self.base_head = base_head
        self.accel_head = nn.Linear(
            base_head.in_features,
            base_head.out_features,
            device=base_head.weight.device,
            dtype=torch.float32,
        )
        nn.init.zeros_(self.accel_head.weight)
        nn.init.zeros_(self.accel_head.bias)
        self.last_accel: torch.Tensor | None = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.base_head(h)
        self.last_accel = self.accel_head(h.detach().float())
        return u


def _wam_raw_velocity(model, x, t_scalar: float, ctx, ctx_mask, vk, vv, action_attn_mask) -> torch.Tensor:
    ts = torch.tensor([t_scalar * 1000.0], device=model.device, dtype=x.dtype)
    return model._denoise_action_with_video_cache(
        latents_action=x,
        timestep_action=ts,
        context=ctx,
        context_mask=ctx_mask,
        video_cache_k=vk,
        video_cache_v=vv,
        action_attention_mask=action_attn_mask,
    ).float()


def ensure_prompt_cache_all(cache_path: str | None = None) -> dict:
    """Ensures all 40 LIBERO prompts (Spatial, Goal, Object, 10) + ALOHA prompt are cached on disk."""
    from libero.libero import benchmark

    if cache_path is None:
        local_cp = os.path.join(_REPO_DIR, "checkpoints", "prompt_cache_all.pt")
        cache_path = local_cp if os.path.exists(local_cp) else "/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/prompt_cache_all.pt"
    base_cache_path = os.path.join(_REPO_DIR, "checkpoints", "prompt_cache.pt")
    cache = torch.load(cache_path, map_location="cpu") if os.path.exists(cache_path) else (
        torch.load(base_cache_path, map_location="cpu") if os.path.exists(base_cache_path) else {}
    )

    needed = ["Transfer the red cube from the right arm to the left arm."]
    bench_dict = benchmark.get_benchmark_dict()
    for s_name in ["libero_spatial", "libero_goal", "libero_object", "libero_10"]:
        ts = bench_dict[s_name]()
        for tid in range(ts.n_tasks):
            needed.append(ts.get_task(tid).language)

    missing = [p for p in set(needed) if p not in cache]
    if not missing:
        print(f"[PromptCache] All {len(cache)} prompts already cached in {cache_path}!", flush=True)
        return cache

    print(f"[PromptCache] Encoding {len(missing)} missing prompts directly from local UMT5 weights...", flush=True)
    from fastwam.models.wan22.helpers.io import load_state_dict
    from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder

    t5_path = f"{FASTWAM_ROOT}/checkpoints/Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth"
    tok_path = f"{FASTWAM_ROOT}/checkpoints/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
    tokenizer = HuggingfaceTokenizer(name=tok_path, seq_len=128, clean="whitespace")
    sd = load_state_dict(t5_path, torch_dtype=torch.bfloat16, device="cpu")
    with torch.device("meta"):
        text_encoder = WanTextEncoder()
    text_encoder.load_state_dict(sd, strict=False, assign=True)
    del sd
    text_encoder = text_encoder.to(device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for p in missing:
            ids, mask = tokenizer(p, return_mask=True, add_special_tokens=True)
            ids = ids.to("cuda")
            mask = mask.to("cuda", dtype=torch.bool)
            prompt_emb = text_encoder(ids, mask)
            seq_lens = mask.gt(0).sum(dim=1).long()
            for i, v in enumerate(seq_lens):
                prompt_emb[i, v:] = 0
            full_mask = torch.ones_like(mask)
            cache[p] = (prompt_emb.detach().cpu(), full_mask.detach().cpu())
    del text_encoder, tokenizer
    torch.cuda.empty_cache()
    torch.save(cache, cache_path)
    print(f"[PromptCache] Saved {len(cache)} prompts to {cache_path}!", flush=True)
    return cache


def train_or_load_libero_eb2_head(
    model,
    processor,
    prompt_cache: dict,
    head_ckpt: str,
    steps: int = 400,
    batch_size: int = 2,
    grad_accum: int = 4,
    lr: float = 5e-5,
):
    """Freezes converged FastWAM 1st-order backbone and trains ONLY the 7,175-param Eulerian accel_head."""
    if not isinstance(model.action_expert.head, EulerianHeadWrapper):
        model.action_expert.head = EulerianHeadWrapper(model.action_expert.head)

    if os.path.exists(head_ckpt) and steps == 0:
        sd = torch.load(head_ckpt, map_location=model.device)
        model.action_expert.head.accel_head.load_state_dict(sd)
        print(f"[FastWAM-LIBERO] Loaded saved EB2 accel_head from {head_ckpt}", flush=True)
        return

    if os.path.exists(head_ckpt):
        sd = torch.load(head_ckpt, map_location=model.device)
        model.action_expert.head.accel_head.load_state_dict(sd)
        print(f"[FastWAM-LIBERO] Found existing {head_ckpt}; loaded directly!", flush=True)
        return

    ds = LiberoFastWAMDataset(processor, action_horizon=32)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=False)
    data_iter = iter(loader)

    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.action_expert.head.accel_head.parameters():
        p.requires_grad_(True)

    trainable = list(model.action_expert.head.accel_head.parameters())
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    model.eval()
    t0 = time.time()
    losses = []
    dt_choices = torch.tensor([0.25, 0.5, 1.0], device=model.device)
    default_key = next(iter(prompt_cache.keys()))

    print(f"[FastWAM-LIBERO] Training detached 2nd-order Eulerian accel_head for {steps} steps...", flush=True)
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            ctxs, masks = [], []
            for p_str in batch["prompt"]:
                c, m = prompt_cache.get(p_str, prompt_cache[default_key])
                ctxs.append(c)
                masks.append(m)
            ctx_b = torch.cat(ctxs, dim=0)
            mask_b = torch.cat(masks, dim=0)

            vk, vv, ctx_p, ctx_mask_p, action_attn_mask = compute_video_cache_batch(
                model, batch["image"], batch["proprio"], ctx_b, mask_b
            )
            action = batch["action"].to(device=model.device, dtype=model.torch_dtype)
            noise = torch.randn_like(action)
            B = action.shape[0]

            ts = model.train_action_scheduler.sample_training_t(B, model.device, action.dtype)
            noisy_act = model.train_action_scheduler.add_noise(action, noise, ts)
            t_b = ts.float() / 1000.0
            dt_macro = torch.minimum(
                dt_choices[torch.randint(0, len(dt_choices), (B,), device=model.device)],
                (t_b - 1e-3).clamp_min(1e-3),
            )
            dt_view = dt_macro.view(B, 1, 1)

            # First forward pass runs backbone under no_grad? No: h.detach() inside EulerianHeadWrapper
            # needs grad ONLY on accel_head! To avoid backprop through 1B ActionDiT, run backbone up to head
            # or simply run u_pred normally (since ActionDiT params have requires_grad=False, PyTorch does NOT
            # allocate activations for ActionDiT layers, only accel_head!).
            u_pred = model._denoise_action_with_video_cache(
                latents_action=noisy_act,
                timestep_action=ts,
                context=ctx_p,
                context_mask=ctx_mask_p,
                video_cache_k=vk,
                video_cache_v=vv,
                action_attention_mask=action_attn_mask,
            )
            a_pred = model.action_expert.head.last_accel

            with torch.no_grad():
                u_tan = u_pred.detach().float()
                x_mid = (noisy_act.float() - 0.5 * dt_view * u_tan).to(dtype=action.dtype)
                ts_mid = ((t_b - 0.5 * dt_macro).clamp_min(1e-3) * 1000.0).to(dtype=action.dtype)
                u_mid = model._denoise_action_with_video_cache(
                    latents_action=x_mid,
                    timestep_action=ts_mid,
                    context=ctx_p,
                    context_mask=ctx_mask_p,
                    video_cache_k=vk,
                    video_cache_v=vv,
                    action_attention_mask=action_attn_mask,
                ).float()
                delta_u_target = (u_mid - u_tan).clamp(-3.0, 3.0)

            interior_mask = (t_b > 0.15).float().view(B, 1, 1)
            loss_a = (F.mse_loss(-0.5 * dt_view * a_pred, delta_u_target, reduction="none") * interior_mask).mean()
            loss = loss_a / grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % 50 == 0 or step == 1:
            print(f"  [LIBERO EB2 Head] step {step}/{steps} ({time.time()-t0:.1f}s) | loss_a={np.mean(losses[-20:]):.5f}", flush=True)

    os.makedirs(os.path.dirname(head_ckpt), exist_ok=True)
    torch.save(model.action_expert.head.accel_head.state_dict(), head_ckpt)
    print(f"[FastWAM-LIBERO] Saved EB2 accel_head to {head_ckpt}", flush=True)


@torch.no_grad()
def infer_wam_unified(
    model,
    method: str,
    vk,
    vv,
    ctx,
    ctx_mask,
    action_attn_mask,
    horizon: int,
    action_dim: int,
    first_order_dims: tuple[int, ...],
    num_inference_steps: int,
    seed: int,
    guide: ChunkProximalGuide | None = None,
    prev_tail: torch.Tensor | None = None,
    rho: float = 0.15,
    snr_anneal: bool = True,
) -> torch.Tensor:
    """
    Single Unified ODE Integrator for FastWAM across ALL N >= 1 and ALL methods (zero ad-hoc branching),
    plus Training-Free RK2 (`midpoint_rk2`, `heun_rk2`, `midpoint_rk2_guide`, `heun_rk2_guide`) and
    Curvature-Only (`eb2_curv_only`) for exact 2x2 orthogonal ablation and Iso-NFE verification!
    Note: For `*_rk2*`, `num_inference_steps` denotes TOTAL NFE (must be even >= 2, macro_steps = NFE // 2).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((1, horizon, action_dim), generator=gen, device="cpu", dtype=torch.float32).to(
        device=model.device, dtype=model.torch_dtype
    )
    import math
    is_rk2 = "rk2" in method
    n_macro = max(1, num_inference_steps // 2) if is_rk2 else num_inference_steps
    if "cosine" in method:
        t_grid = [math.cos(0.5 * math.pi * k / float(n_macro)) for k in range(n_macro + 1)]
    else:
        t_grid = [1.0 - k / float(n_macro) for k in range(n_macro + 1)]

    prev_u = None
    prev_dt = None
    for k in range(n_macro):
        t_scalar = t_grid[k]
        dt = t_grid[k] - t_grid[k + 1]
        u_pred = _wam_raw_velocity(model, x, t_scalar, ctx, ctx_mask, vk, vv, action_attn_mask)
        if method in ("eb2", "eb2_curv_only"):
            a_pred = model.action_expert.head.last_accel.float()
            corr = 0.5 * dt * a_pred
            u_norm = u_pred.norm(dim=(1, 2), keepdim=True).clamp_min(1e-4)
            c_norm = corr.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            scale = torch.clamp(rho * u_norm / c_norm, max=1.0) if rho > 0 else torch.zeros_like(c_norm)
            u_eff = u_pred - scale * corr
            for gd in first_order_dims:
                u_eff[:, :, gd] = u_pred[:, :, gd]
        elif "ab2" in method:
            if prev_u is not None:
                ratio = 0.5 * dt / max(1e-5, prev_dt)
                u_eff = (1.0 + ratio) * u_pred - ratio * prev_u
                for gd in first_order_dims:
                    u_eff[:, :, gd] = u_pred[:, :, gd]
            else:
                u_eff = u_pred
            prev_u = u_pred
            prev_dt = dt
        elif "midpoint_rk2" in method:
            t_mid = max(1e-3, t_scalar - 0.5 * dt)
            x_mid = (x.float() - 0.5 * dt * u_pred).to(dtype=x.dtype)
            u_eff = _wam_raw_velocity(model, x_mid, t_mid, ctx, ctx_mask, vk, vv, action_attn_mask)
        elif "heun_rk2" in method:
            t_end = max(1e-3, t_scalar - dt)
            x_eul = (x.float() - dt * u_pred).to(dtype=x.dtype)
            u_2 = _wam_raw_velocity(model, x_eul, t_end, ctx, ctx_mask, vk, vv, action_attn_mask)
            u_eff = 0.5 * (u_pred + u_2)
        else:
            u_eff = u_pred

        a_hat = x.float() - t_scalar * u_eff
        use_guide = (method in ("chunk_guide", "eb2", "midpoint_rk2_guide", "heun_rk2_guide", "ab2_guide", "cosine_guide")) and (guide is not None)
        a_star = guide.guide_x1(a_hat, prev_tail=prev_tail, t_scalar=(t_scalar if snr_anneal else None)) if use_guide else a_hat
        r = min(1.0, dt / max(1e-5, t_scalar))
        x = ((1.0 - r) * x.float() + r * a_star).to(dtype=x.dtype)
    return x[0].detach().float().cpu()


def eval_wam_libero_suite(
    model,
    processor,
    prompt_cache: dict,
    suite_name: str,
    method: str,
    num_inference_steps: int,
    num_trials: int,
    replan_steps: int,
    guide: ChunkProximalGuide | None,
    seed: int = 42,
    rho: float = 0.15,
) -> dict:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from experiments.libero.libero_utils import (
        get_libero_dummy_action,
        get_libero_image,
        invert_gripper_action,
        quat2axisangle,
    )

    task_suite = benchmark.get_benchmark_dict()[suite_name]()
    max_steps = 520 if suite_name == "libero_10" else 260
    act_norm = processor.normalizer.normalizers["action"]["default"]
    state_norm = processor.normalizer.normalizers["state"]["default"]

    total_succ, total_eps = 0, 0
    all_d2, boundary_d2, latencies = [], [], []
    per_task = {}

    for tid in range(task_suite.n_tasks):
        task = task_suite.get_task(tid)
        init_states = task_suite.get_task_init_states(tid)
        task_desc = task.language
        bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=256,
            camera_widths=256,
            has_offscreen_renderer=True,
            render_gpu_device_id=-1,
        )
        env.seed(seed)
        ctx, ctx_mask = prompt_cache[task_desc]
        cam_observables = [
            obs_obj for obs_key, obs_obj in getattr(env.env, "_observables", {}).items()
            if "image" in obs_key
        ]

        task_succ = 0
        for trial in range(num_trials):
            for c_obs in cam_observables:
                c_obs.set_enabled(False)
            env.reset()
            obs = env.set_init_state(init_states[trial % len(init_states)])
            action_plan = collections.deque()
            exec_arms, is_boundary = [], []
            prev_raw_act = None
            t_step = 0
            just_replanned = False

            while t_step < max_steps + 10:
                if t_step < 10:
                    obs, _, done, _ = env.step(get_libero_dummy_action())
                    t_step += 1
                    continue

                if not action_plan:
                    for c_obs in cam_observables:
                        c_obs.set_enabled(True)
                    obs = env.env._get_observations(force_update=True)
                    for c_obs in cam_observables:
                        c_obs.set_enabled(False)
                    imgs = get_libero_image(obs)
                    p = center_crop_resize_np(imgs["image"], 224, 224)
                    w = center_crop_resize_np(imgs["wrist_image"], 224, 224)
                    rgb = np.concatenate([p, w], axis=1)
                    x_img = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(
                        device=model.device, dtype=model.torch_dtype
                    ) * (2.0 / 255.0) - 1.0
                    state = np.concatenate(
                        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                    ).astype(np.float32)
                    proprio = state_norm.forward(torch.from_numpy(state).unsqueeze(0))[0].to(
                        device=model.device, dtype=model.torch_dtype
                    )
                    p_tail = None
                    if prev_raw_act is not None and prev_raw_act.shape[0] > replan_steps:
                        rem = prev_raw_act[replan_steps:].to(device=model.device)
                        pad_len = 32 - rem.shape[0]
                        p_tail = torch.cat([rem, rem[-1:].expand(pad_len, -1)], dim=0).unsqueeze(0)

                    t_inf0 = time.time()
                    vk, vv, ctx_p, ctx_mask_p, action_attn_mask = compute_video_cache_batch(
                        model, x_img, proprio.unsqueeze(0), ctx, ctx_mask
                    )
                    raw_act = infer_wam_unified(
                        model=model,
                        method=method,
                        vk=vk,
                        vv=vv,
                        ctx=ctx_p,
                        ctx_mask=ctx_mask_p,
                        action_attn_mask=action_attn_mask,
                        horizon=32,
                        action_dim=7,
                        first_order_dims=(6,),
                        num_inference_steps=num_inference_steps,
                        seed=seed + tid * 100 + trial,
                        guide=guide,
                        prev_tail=p_tail,
                        rho=rho,
                    )
                    latencies.append((time.time() - t_inf0) * 1000.0)
                    prev_raw_act = raw_act.clone()
                    denorm = act_norm.backward(raw_act.unsqueeze(0))[0].numpy()
                    denorm[..., -1] = denorm[..., -1] * 2.0 - 1.0
                    denorm = invert_gripper_action(denorm)
                    denorm[..., -1] = np.sign(denorm[..., -1])
                    action_plan.extend(denorm[:replan_steps])
                    just_replanned = True

                act = action_plan.popleft()
                exec_arms.append(act[:6].copy())
                is_boundary.append(just_replanned)
                just_replanned = False
                obs, _, done, _ = env.step(act.tolist())
                if done:
                    task_succ += 1
                    break
                t_step += 1

            total_eps += 1
            if len(exec_arms) >= 4:
                arr = np.asarray(exec_arms)
                d2 = np.mean(np.diff(arr, n=2, axis=0) ** 2, axis=1)
                all_d2.extend(d2.tolist())
                for idx in range(len(d2)):
                    if is_boundary[idx + 1] or is_boundary[idx + 2]:
                        boundary_d2.append(float(d2[idx]))
        env.close()
        total_succ += task_succ
        per_task[task_desc] = task_succ / max(1, num_trials)
        print(f"  [{suite_name} {method} N={num_inference_steps}] task {tid}: {task_succ}/{num_trials}", flush=True)

    return {
        "suite": suite_name,
        "method": method,
        "N": num_inference_steps,
        "replan_steps": replan_steps,
        "success_rate": total_succ / max(1, total_eps),
        "successes": total_succ,
        "episodes": total_eps,
        "arm_d2": float(np.mean(all_d2)) if all_d2 else 0.0,
        "boundary_d2": float(np.mean(boundary_d2)) if boundary_d2 else 0.0,
        "latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "per_task": per_task,
    }


def run_aloha_wam_benchmark(raw_cache: dict, head_ckpt: str, head_steps: int, n_episodes: int, save_json: str):
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from fastwam_aloha_vtv_eval import ARM_IDX, GRIP_IDX, HORIZON, AlohaFastWAMDataset, compute_video_cache_aloha

    ckpt_path, stats_path = get_fwam_base_paths()
    model, _, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda", load_text_encoder=False)

    # Adapt architecture to 14-DoF ALOHA and load saved fwam_aloha_baseline_1600.pt
    model.proprio_dim = 14
    model.proprio_encoder = nn.Linear(14, model.text_dim, device=model.device, dtype=model.torch_dtype)
    model.action_expert.action_dim = 14
    model.action_expert.action_encoder = nn.Linear(14, model.action_expert.hidden_dim, device=model.device, dtype=model.torch_dtype)
    model.action_expert.head = nn.Linear(model.action_expert.hidden_dim, 14, device=model.device, dtype=model.torch_dtype)

    aloha_base_ckpt = "/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_aloha_baseline_1600.pt"
    payload = torch.load(aloha_base_ckpt, map_location="cpu")
    model.action_expert.load_state_dict(payload["action_expert"])
    model.proprio_encoder.load_state_dict(payload["proprio_encoder"])
    model.action_expert.head = EulerianHeadWrapper(model.action_expert.head)
    print(f"[FastWAM-ALOHA] Loaded 14-DoF base checkpoint from {aloha_base_ckpt}", flush=True)

    prompt = "Transfer the red cube from the right arm to the left arm."
    ctx_single = raw_cache[prompt][0].to(device="cuda", dtype=model.torch_dtype)
    mask_single = raw_cache[prompt][1].to(device="cuda")

    if os.path.exists(head_ckpt):
        model.action_expert.head.accel_head.load_state_dict(torch.load(head_ckpt, map_location=model.device))
        print(f"[FastWAM-ALOHA] Loaded saved EB2 accel_head from {head_ckpt}", flush=True)
    else:
        delta_ts = {"action": [i / 50.0 for i in range(HORIZON)]}
        raw_ds = LeRobotDataset("lerobot/aloha_sim_transfer_cube_human", delta_timestamps=delta_ts)
        ds = AlohaFastWAMDataset(raw_ds, raw_ds.meta.stats)
        loader = DataLoader(ds, batch_size=2, shuffle=True, drop_last=True, num_workers=0, pin_memory=False)
        data_iter = iter(loader)

        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.action_expert.head.accel_head.parameters():
            p.requires_grad_(True)

        trainable = list(model.action_expert.head.accel_head.parameters())
        opt = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, head_steps), eta_min=5e-6)
        dt_choices = torch.tensor([0.25, 0.5, 1.0], device=model.device)
        model.eval()
        t0 = time.time()
        losses = []
        print(f"[FastWAM-ALOHA] Training detached 2nd-order Eulerian accel_head for {head_steps} steps...", flush=True)
        for step in range(1, head_steps + 1):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(4):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    batch = next(data_iter)
                B = batch["action"].shape[0]
                ctx_b = ctx_single.expand(B, -1, -1)
                mask_b = mask_single.expand(B, -1)
                vk, vv, ctx_p, ctx_mask_p, action_attn_mask = compute_video_cache_aloha(
                    model, batch["image"], batch["proprio"], ctx_b, mask_b
                )
                action = batch["action"].to(device=model.device, dtype=model.torch_dtype)
                noise = torch.randn_like(action)
                ts = model.train_action_scheduler.sample_training_t(B, model.device, action.dtype)
                noisy_act = model.train_action_scheduler.add_noise(action, noise, ts)
                t_b = ts.float() / 1000.0
                dt_macro = torch.minimum(
                    dt_choices[torch.randint(0, len(dt_choices), (B,), device=model.device)],
                    (t_b - 1e-3).clamp_min(1e-3),
                )
                dt_view = dt_macro.view(B, 1, 1)
                u_pred = model._denoise_action_with_video_cache(
                    latents_action=noisy_act,
                    timestep_action=ts,
                    context=ctx_p,
                    context_mask=ctx_mask_p,
                    video_cache_k=vk,
                    video_cache_v=vv,
                    action_attention_mask=action_attn_mask,
                )
                a_pred = model.action_expert.head.last_accel
                with torch.no_grad():
                    u_tan = u_pred.detach().float()
                    x_mid = (noisy_act.float() - 0.5 * dt_view * u_tan).to(dtype=action.dtype)
                    ts_mid = ((t_b - 0.5 * dt_macro).clamp_min(1e-3) * 1000.0).to(dtype=action.dtype)
                    u_mid = model._denoise_action_with_video_cache(
                        latents_action=x_mid,
                        timestep_action=ts_mid,
                        context=ctx_p,
                        context_mask=ctx_mask_p,
                        video_cache_k=vk,
                        video_cache_v=vv,
                        action_attention_mask=action_attn_mask,
                    ).float()
                    delta_u_target = (u_mid - u_tan).clamp(-3.0, 3.0)
                interior_mask = (t_b > 0.15).float().view(B, 1, 1)
                loss_a = (F.mse_loss(-0.5 * dt_view * a_pred, delta_u_target, reduction="none") * interior_mask).mean()
                loss = loss_a / 4.0
                loss.backward()
                step_loss += float(loss.item())
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            losses.append(step_loss)
            if step % 50 == 0 or step == 1:
                print(f"  [ALOHA EB2 Head] step {step}/{head_steps} ({time.time()-t0:.1f}s) | loss_a={np.mean(losses[-20:]):.5f}", flush=True)
        os.makedirs(os.path.dirname(head_ckpt), exist_ok=True)
        torch.save(model.action_expert.head.accel_head.state_dict(), head_ckpt)
        print(f"[FastWAM-ALOHA] Saved EB2 accel_head to {head_ckpt}", flush=True)

    meta = LeRobotDatasetMetadata("lerobot/aloha_sim_transfer_cube_human")
    stats = meta.stats
    s_mean = torch.as_tensor(stats["observation.state"]["mean"], dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], dtype=torch.float32).clamp_min(1e-6)
    a_mean = torch.as_tensor(stats["action"]["mean"], dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], dtype=torch.float32).clamp_min(1e-6)

    guide = ChunkProximalGuide(horizon=HORIZON, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=tuple(GRIP_IDX), blend=0.5)
    exec_steps = 25
    out = {"suite": "fastwam_aloha_transfer_cube", "methods": {"baseline": [], "chunk_guide": [], "eb2": []}}

    for n_s in [1, 2]:
        for method in ["baseline", "chunk_guide", "eb2"]:
            env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
            dm_env_core = env.unwrapped._env
            dm_task = dm_env_core._task
            dm_phys = dm_env_core._physics
            # Patch dm_task.get_observation to render ONLY 'top' camera (policy ignores 'angle' & 'front_close') -> 3x faster even on replan!
            def _fast_top_only_obs(physics, _task=dm_task):
                o = collections.OrderedDict()
                o["qpos"] = _task.get_qpos(physics)
                o["qvel"] = _task.get_qvel(physics)
                o["env_state"] = _task.get_env_state(physics)
                o["images"] = {"top": physics.render(height=480, width=640, camera_id="top")}
                return o
            dm_task.get_observation = _fast_top_only_obs

            max_rewards, successes, all_d2, boundary_d2 = [], [], [], []
            for ep in range(n_episodes):
                obs, _ = env.reset(seed=2000 + ep)
                ep_max_r = 0.0
                t = 0
                done = False
                prev_raw = None
                exec_arms, is_boundary = [], []
                while t < 400 and not done:
                    frame_np = obs["pixels"]["top"] if isinstance(obs, dict) and "pixels" in obs else dm_phys.render(height=480, width=640, camera_id="top")
                    img = torch.from_numpy(frame_np.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    img = F.interpolate(img, size=(224, 448), mode="bilinear", align_corners=False)
                    img = (img * 2.0 - 1.0).to(device=model.device, dtype=model.torch_dtype)
                    agent_p = obs["agent_pos"] if isinstance(obs, dict) and "agent_pos" in obs else dm_phys.data.qpos[:14].copy()
                    state_raw = torch.from_numpy(agent_p).float()
                    proprio = ((state_raw - s_mean) / s_std).to(device=model.device, dtype=model.torch_dtype)

                    p_tail = None
                    if prev_raw is not None and prev_raw.shape[0] > exec_steps:
                        rem = prev_raw[exec_steps:].to(device=model.device)
                        pad_len = HORIZON - rem.shape[0]
                        p_tail = torch.cat([rem, rem[-1:].expand(pad_len, -1)], dim=0).unsqueeze(0)

                    vk, vv, ctx_p, ctx_mask_p, action_attn_mask = compute_video_cache_aloha(
                        model, img, proprio.unsqueeze(0), ctx_single, mask_single
                    )
                    raw_chunk = infer_wam_unified(
                        model=model,
                        method=method,
                        vk=vk,
                        vv=vv,
                        ctx=ctx_p,
                        ctx_mask=ctx_mask_p,
                        action_attn_mask=action_attn_mask,
                        horizon=HORIZON,
                        action_dim=14,
                        first_order_dims=tuple(GRIP_IDX),
                        num_inference_steps=n_s,
                        seed=2000 + ep,
                        guide=guide,
                        prev_tail=p_tail,
                        rho=rho,
                    )
                    prev_raw = raw_chunk.clone()
                    chunk = (raw_chunk * a_std + a_mean).numpy()
                    for k in range(exec_steps):
                        if t >= 400 or done:
                            break
                        exec_arms.append(chunk[k, ARM_IDX].copy())
                        is_boundary.append(k == 0 and t > 0)
                        if k < exec_steps - 1:
                            # Pure MuJoCo physics step without ANY OSMesa camera rendering (0.002s vs 2.35s -> 1000x faster!)
                            dm_task.before_step(chunk[k], dm_phys)
                            dm_phys.step(dm_env_core._n_sub_steps)
                            dm_task.after_step(dm_phys)
                            reward = float(dm_task.get_reward(dm_phys) or 0.0)
                            dm_env_core._step_count += 1
                            if hasattr(env, "_elapsed_steps"):
                                env._elapsed_steps += 1
                            terminated = bool(reward >= 4.0 or dm_task.get_termination(dm_phys) is not None)
                            truncated = bool((dm_env_core._step_count >= dm_env_core._step_limit or t + 1 >= 400) and not terminated)
                        else:
                            obs, reward, terminated, truncated, _ = env.step(chunk[k])
                        ep_max_r = max(ep_max_r, float(reward))
                        done = bool(terminated or truncated)
                        t += 1

                max_rewards.append(ep_max_r)
                successes.append(1.0 if ep_max_r >= 4.0 else 0.0)
                if len(exec_arms) >= 4:
                    arr = np.asarray(exec_arms)
                    d2 = np.mean(np.diff(arr, n=2, axis=0) ** 2, axis=1)
                    all_d2.extend(d2.tolist())
                    for idx in range(len(d2)):
                        if is_boundary[idx + 1] or is_boundary[idx + 2]:
                            boundary_d2.append(float(d2[idx]))
            env.close()
            res = {
                "N": n_s,
                "episodes": n_episodes,
                "success_rate": float(np.mean(successes)),
                "successes": int(sum(successes)),
                "mean_max_reward": float(np.mean(max_rewards)),
                "arm_d2": float(np.mean(all_d2)) if all_d2 else 0.0,
                "boundary_d2": float(np.mean(boundary_d2)) if boundary_d2 else 0.0,
            }
            out["methods"][method].append(res)
            print(
                f"=== [FastWAM ALOHA {method} N={n_s}] SR={res['success_rate']*100:.1f}% ({res['successes']}/{n_episodes}) | "
                f"Reward={res['mean_max_reward']:.2f} | arm_d2={res['arm_d2']:.6f} | bd2={res['boundary_d2']:.6f} ===",
                flush=True,
            )

    os.makedirs(os.path.dirname(save_json), exist_ok=True)
    with open(save_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[FastWAM-ALOHA] Saved results to {save_json}", flush=True)


def run_all_libero_suites_single_load(raw_cache: dict, num_trials: int, replan_steps: int, steps_list: str):
    """Loads the 6B FastWAM model ONCE and evaluates all incomplete LIBERO suites sequentially on a fast A40/L40S!"""
    suites = [
        ("libero_goal", "results/fwam_goal_eb2.json"),
        ("libero_spatial", "results/fwam_spatial_eb2.json"),
        ("libero_object", "results/fwam_obj_eb2.json"),
        ("libero_10", "results/fwam_libero10_eb2.json"),
    ]
    n_list = [int(x) for x in steps_list.split(",") if x.strip()]
    pending = []
    for s_name, save_json in suites:
        done_already = False
        if os.path.exists(save_json):
            try:
                with open(save_json, "r") as f:
                    if len(json.load(f).get("methods", {}).get("eb2", [])) >= len(n_list):
                        done_already = True
            except Exception:
                pass
        if not done_already:
            pending.append((s_name, save_json))
    if not pending:
        print("[Skip] All 4 LIBERO FastWAM suites already complete!", flush=True)
        return

    ckpt_path, stats_path = get_fwam_base_paths()
    model, processor, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda", load_text_encoder=False)
    payload = torch.load("/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_baseline_1800.pt", map_location="cpu")
    model.action_expert.load_state_dict(payload["action_expert"])
    if model.proprio_encoder is not None and "proprio_encoder" in payload:
        model.proprio_encoder.load_state_dict(payload["proprio_encoder"])
    del payload
    prompt_cache = {k: (v[0].to(device="cuda", dtype=model.torch_dtype), v[1].to(device="cuda")) for k, v in raw_cache.items()}
    train_or_load_libero_eb2_head(
        model,
        processor,
        prompt_cache,
        head_ckpt="/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_libero_eb2_head.pt",
        steps=0,
    )
    guide = ChunkProximalGuide(horizon=32, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)

    for suite_name, save_json in pending:
        if os.path.exists(save_json):
            try:
                with open(save_json, "r") as f:
                    if len(json.load(f).get("methods", {}).get("eb2", [])) >= len(n_list):
                        print(f"[Skip] {save_json} finished by sibling worker!", flush=True)
                        continue
            except Exception:
                pass
        out = {"suite": suite_name, "replan_steps": replan_steps, "methods": {"baseline": [], "chunk_guide": [], "eb2": []}}
        if os.path.exists(save_json):
            try:
                with open(save_json, "r") as f:
                    prev_out = json.load(f)
                if prev_out.get("suite") == suite_name and prev_out.get("replan_steps") == replan_steps:
                    out = prev_out
            except Exception:
                pass
        for n_s in n_list:
            for method in ["baseline", "chunk_guide", "eb2"]:
                already_have = any(int(r.get("N", -1)) == n_s for r in out.get("methods", {}).get(method, []))
                if already_have:
                    print(f"[ResumeSkip] {save_json} already has {method} N={n_s}, skipping!", flush=True)
                    continue
                print(f"=== Evaluating FastWAM {suite_name} | method={method} | N={n_s} ===", flush=True)
                res = eval_wam_libero_suite(
                    model=model,
                    processor=processor,
                    prompt_cache=prompt_cache,
                    suite_name=suite_name,
                    method=method,
                    num_inference_steps=n_s,
                    num_trials=num_trials,
                    replan_steps=replan_steps,
                    guide=guide,
                )
                # Re-read latest save_json before writing so concurrent workers never overwrite each other's newly completed methods!
                if os.path.exists(save_json):
                    try:
                        with open(save_json, "r") as f:
                            latest = json.load(f)
                        if latest.get("suite") == suite_name and latest.get("replan_steps") == replan_steps:
                            out = latest
                    except Exception:
                        pass
                if not any(int(r.get("N", -1)) == n_s for r in out["methods"][method]):
                    out["methods"][method].append(res)
                print(
                    f"=== [{suite_name} {method} N={n_s}] SR={res['success_rate']*100:.1f}% ({res['successes']}/{res['episodes']}) | "
                    f"arm_d2={res['arm_d2']:.6f} | bd2={res['boundary_d2']:.6f} ===",
                    flush=True,
                )
                os.makedirs(os.path.dirname(save_json), exist_ok=True)
                with open(save_json, "w") as f:
                    json.dump(out, f, indent=2)
        print(f"[FastWAM-{suite_name}] Saved complete suite evaluation to {save_json}", flush=True)

    del model
    torch.cuda.empty_cache()


def run_libero_suite_eval(suite_name: str, raw_cache: dict, head_steps: int, num_trials: int, replan_steps: int, steps_list: str, save_json: str):
    if os.path.exists(save_json):
        try:
            with open(save_json, "r") as f:
                existing = json.load(f)
            n_expected = len([int(x) for x in steps_list.split(",") if x.strip()])
            if len(existing.get("methods", {}).get("eb2", [])) >= n_expected:
                print(f"[Skip] {save_json} already complete ({n_expected} step configs)!", flush=True)
                return
        except Exception:
            pass

    ckpt_path, stats_path = get_fwam_base_paths()
    model, processor, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda", load_text_encoder=False)
    payload = torch.load("/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_baseline_1800.pt", map_location="cpu")
    model.action_expert.load_state_dict(payload["action_expert"])
    if model.proprio_encoder is not None and "proprio_encoder" in payload:
        model.proprio_encoder.load_state_dict(payload["proprio_encoder"])
    prompt_cache = {k: (v[0].to(device="cuda", dtype=model.torch_dtype), v[1].to(device="cuda")) for k, v in raw_cache.items()}

    train_or_load_libero_eb2_head(
        model,
        processor,
        prompt_cache,
        head_ckpt="/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_libero_eb2_head.pt",
        steps=head_steps,
    )

    guide = ChunkProximalGuide(horizon=32, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)
    n_list = [int(x) for x in steps_list.split(",") if x.strip()]
    out = {"suite": suite_name, "replan_steps": replan_steps, "methods": {"baseline": [], "chunk_guide": [], "eb2": []}}

    for n_s in n_list:
        for method in ["baseline", "chunk_guide", "eb2"]:
            print(f"=== Evaluating FastWAM {suite_name} | method={method} | N={n_s} ===", flush=True)
            res = eval_wam_libero_suite(
                model=model,
                processor=processor,
                prompt_cache=prompt_cache,
                suite_name=suite_name,
                method=method,
                num_inference_steps=n_s,
                num_trials=num_trials,
                replan_steps=replan_steps,
                guide=guide,
            )
            out["methods"][method].append(res)
            print(
                f"=== [{suite_name} {method} N={n_s}] SR={res['success_rate']*100:.1f}% ({res['successes']}/{res['episodes']}) | "
                f"arm_d2={res['arm_d2']:.6f} | bd2={res['boundary_d2']:.6f} ===",
                flush=True,
            )
            os.makedirs(os.path.dirname(save_json), exist_ok=True)
            with open(save_json, "w") as f:
                json.dump(out, f, indent=2)

    del model
    torch.cuda.empty_cache()
    print(f"[FastWAM-{suite_name}] Saved complete suite evaluation to {save_json}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["prep_only", "libero_suite", "aloha", "all_remaining"],
        required=True,
    )
    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--head_steps", type=int, default=400)
    parser.add_argument("--num_trials", type=int, default=2)
    parser.add_argument("--n_episodes", type=int, default=15)
    parser.add_argument("--replan_steps", type=int, default=10)
    parser.add_argument("--steps_list", type=str, default="1,2")
    parser.add_argument("--save_json", type=str, default="results/fwam_suite.json")
    args = parser.parse_args()

    raw_cache = ensure_prompt_cache_all()

    if args.mode == "prep_only":
        ckpt_path, stats_path = get_fwam_base_paths()
        model, processor, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda", load_text_encoder=False)
        payload = torch.load("/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_baseline_1800.pt", map_location="cpu")
        model.action_expert.load_state_dict(payload["action_expert"])
        if model.proprio_encoder is not None and "proprio_encoder" in payload:
            model.proprio_encoder.load_state_dict(payload["proprio_encoder"])
        prompt_cache = {k: (v[0].to(device="cuda", dtype=model.torch_dtype), v[1].to(device="cuda")) for k, v in raw_cache.items()}
        train_or_load_libero_eb2_head(
            model,
            processor,
            prompt_cache,
            head_ckpt="/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_libero_eb2_head.pt",
            steps=args.head_steps,
        )
        del model
        torch.cuda.empty_cache()
        print("[PrepOnly] Completed prompt_cache_all.pt + fwam_libero_eb2_head.pt!", flush=True)
        return

    if args.mode == "aloha":
        if os.path.exists(args.save_json):
            try:
                with open(args.save_json, "r") as f:
                    if len(json.load(f).get("methods", {}).get("eb2", [])) >= 2:
                        print(f"[Skip] {args.save_json} already complete!", flush=True)
                        return
            except Exception:
                pass
        run_aloha_wam_benchmark(
            raw_cache=raw_cache,
            head_ckpt="/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_aloha_eb2_head.pt",
            head_steps=args.head_steps,
            n_episodes=args.n_episodes,
            save_json=args.save_json,
        )
        return

    if args.mode == "all_remaining":
        run_all_libero_suites_single_load(raw_cache, args.num_trials, args.replan_steps, args.steps_list)
        aloha_json = "results/fwam_aloha_eb2.json"
        if not os.path.exists(aloha_json):
            run_aloha_wam_benchmark(
                raw_cache=raw_cache,
                head_ckpt="/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/fwam_aloha_eb2_head.pt",
                head_steps=0,
                n_episodes=args.n_episodes,
                save_json=aloha_json,
            )
        return

    run_libero_suite_eval(args.suite, raw_cache, args.head_steps, args.num_trials, args.replan_steps, args.steps_list, args.save_json)


if __name__ == "__main__":
    main()
