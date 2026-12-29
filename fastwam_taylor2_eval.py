#!/usr/bin/env python3
"""
Unified 2nd-Order Framework (Taylor2-FM + Discrete Bolza ChunkGuide) on FastWAM (WAM):
  1. Preserves FastWAM's video-action alignment 100% untouched (no v_t input noise).
  2. Wraps `model.action_expert.head` with a zero-initialized 2nd-order acceleration head
     `accel_head` (producing u_theta and a_theta in a single forward pass).
  3. Trains 600 steps from `checkpoints/fwam_baseline_1800.pt` with full 1st-order L_u +
     2nd-order Taylor curvature L_a anchored to the frozen 1st-order teacher.
  4. Evaluates both `taylor2` and `taylor2_guide` on LIBERO-10 stress tests
     (`standard_n2` and `long_openloop_r20_n2`).
"""
import argparse
import collections
import copy
import json
import os
import sys
import time

FASTWAM_ROOT = "/sciclone/scr10/hjiang16/FastWAM"
for p in [
    f"{FASTWAM_ROOT}/src",
    FASTWAM_ROOT,
    f"{FASTWAM_ROOT}/experiments/libero",
    "/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src/lerobot/policies/smolvla",
    "/sciclone/scr10/hjiang16/vtvfm_vla",
]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from huggingface_hub import hf_hub_download
from libero.libero import benchmark
from experiments.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    quat2axisangle,
)

from chunk_guide import ChunkProximalGuide
from fastwam_vtv_finetune_eval import (
    LiberoFastWAMDataset,
    build_fastwam_model_and_processor,
    center_crop_resize_np,
    compute_video_cache_batch,
)


class Taylor2HeadWrapper(nn.Module):
    """Wraps FastWAM action_expert.head to emit 1st-order u and cache 2nd-order a."""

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
        self.last_accel = self.accel_head(h.float())
        return u


@torch.no_grad()
def infer_action_taylor2(
    model,
    input_image: torch.Tensor,
    proprio: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    num_inference_steps: int = 2,
    seed: int = 42,
    guide: ChunkProximalGuide | None = None,
    prev_tail: torch.Tensor | None = None,
) -> torch.Tensor:
    model.eval()
    vk, vv, ctx, ctx_mask, action_attn_mask = compute_video_cache_batch(
        model, input_image, proprio.unsqueeze(0), context, context_mask
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((1, 32, 7), generator=gen, device="cpu", dtype=torch.float32).to(
        device=model.device, dtype=model.torch_dtype
    )
    dt = 1.0 / float(num_inference_steps)
    for k in range(num_inference_steps):
        t_scalar = 1.0 - k * dt
        ts = torch.tensor([t_scalar * 1000.0], device=model.device, dtype=x.dtype)
        u_pred = model._denoise_action_with_video_cache(
            latents_action=x,
            timestep_action=ts,
            context=ctx,
            context_mask=ctx_mask,
            video_cache_k=vk,
            video_cache_v=vv,
            action_attention_mask=action_attn_mask,
        ).float()
        a_pred = model.action_expert.head.last_accel.float()
        u_eff = u_pred - 0.5 * dt * a_pred
        if guide is not None and t_scalar > 1e-4:
            x1_hat = x.float() - t_scalar * u_eff
            x1_g = guide.guide_x1(x1_hat, prev_tail=prev_tail)
            u_eff = (x.float() - x1_g) / t_scalar
        x = (x.float() - dt * u_eff).to(dtype=x.dtype)
    return x[0].detach().float().cpu()


def run_stress_eval(
    model,
    processor,
    prompt_cache: dict,
    num_trials: int,
    num_inference_steps: int,
    replan_steps: int,
    guide: ChunkProximalGuide | None = None,
    seed: int = 42,
):
    task_suite = benchmark.get_benchmark_dict()["libero_10"]()
    max_steps = 520
    act_norm = processor.normalizer.normalizers["action"]["default"]
    state_norm = processor.normalizer.normalizers["state"]["default"]

    total_succ, total_eps = 0, 0
    all_d2, boundary_d2 = [], []
    per_task = {}

    for tid in range(10):
        task = task_suite.get_task(tid)
        init_states = task_suite.get_task_init_states(tid)
        env, task_desc = get_libero_env(task, resolution=256, seed=seed)
        ctx, ctx_mask = prompt_cache[task_desc]

        task_succ = 0
        for trial in range(num_trials):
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
                    if guide is not None and prev_raw_act is not None and prev_raw_act.shape[0] > replan_steps:
                        rem = prev_raw_act[replan_steps:].to(device=model.device)
                        pad_len = 32 - rem.shape[0]
                        p_tail = torch.cat([rem, rem[-1:].expand(pad_len, -1)], dim=0).unsqueeze(0)

                    raw_act = infer_action_taylor2(
                        model=model,
                        input_image=x_img,
                        proprio=proprio,
                        context=ctx,
                        context_mask=ctx_mask,
                        num_inference_steps=num_inference_steps,
                        seed=seed + trial,
                        guide=guide,
                        prev_tail=p_tail,
                    )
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
                d2 = np.diff(arr, n=2, axis=0) ** 2
                all_d2.extend(d2.mean(axis=1).tolist())
                b_mask = np.asarray(is_boundary[2:], dtype=bool)
                if b_mask.any():
                    boundary_d2.extend(d2[b_mask].mean(axis=1).tolist())
        env.close()
        total_succ += task_succ
        per_task[str(tid)] = {"success": task_succ, "trials": num_trials}
        print(f"  [replan={replan_steps} guide={guide is not None}] task {tid}: {task_succ}/{num_trials}", flush=True)

    return {
        "replan_steps": replan_steps,
        "N": num_inference_steps,
        "success_rate": total_succ / max(1, total_eps),
        "successes": total_succ,
        "episodes": total_eps,
        "arm_d2": float(np.mean(all_d2)) if all_d2 else 0.0,
        "boundary_d2": float(np.mean(boundary_d2)) if boundary_d2 else 0.0,
        "per_task": per_task,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_ckpt", type=str, default="checkpoints/fwam_baseline_1800.pt")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--num_trials", type=int, default=5)
    parser.add_argument("--save_ckpt", type=str, default="checkpoints/fwam_taylor2_600.pt")
    parser.add_argument("--save_json", type=str, default="results/fwam_stress_taylor2.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt_path = hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224.pt")
    stats_path = hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224_dataset_stats.json")
    prompt_cache_path = "/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/prompt_cache.pt"
    use_cached_prompts = os.path.exists(prompt_cache_path)
    model, processor, _ = build_fastwam_model_and_processor(
        ckpt_path, stats_path, device="cuda", load_text_encoder=not use_cached_prompts
    )

    payload = torch.load(args.init_ckpt, map_location="cpu")
    model.action_expert.load_state_dict(payload["action_expert"])
    if model.proprio_encoder is not None and "proprio_encoder" in payload:
        model.proprio_encoder.load_state_dict(payload["proprio_encoder"])
    print(f"Loaded 1st-order init checkpoint from {args.init_ckpt}", flush=True)

    # Frozen 1st-order teacher copy of action_expert only (shares frozen video_expert & cache!)
    teacher_expert = copy.deepcopy(model.action_expert).eval()
    for p in teacher_expert.parameters():
        p.requires_grad_(False)

    # Wrap action_expert.head with zero-initialized 2nd-order acceleration head
    model.action_expert.head = Taylor2HeadWrapper(model.action_expert.head)

    task_suite = benchmark.get_benchmark_dict()["libero_10"]()
    if use_cached_prompts:
        raw_cache = torch.load(prompt_cache_path, map_location="cpu")
        prompt_cache = {
            k: (v[0].to(device="cuda", dtype=model.torch_dtype), v[1].to(device="cuda"))
            for k, v in raw_cache.items()
        }
    else:
        prompt_cache = {}
        with torch.no_grad():
            for tid in range(task_suite.n_tasks):
                p = task_suite.get_task(tid).language
                c, m = model.encode_prompt(p)
                prompt_cache[p] = (c.detach(), m.detach())
        if model.text_encoder is not None:
            model.text_encoder.to("cpu")
            torch.cuda.empty_cache()

    ds = LiberoFastWAMDataset(processor, action_horizon=32)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    data_iter = iter(loader)

    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.action_expert.parameters():
        p.requires_grad_(True)
    if model.proprio_encoder is not None:
        for p in model.proprio_encoder.parameters():
            p.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

    model.train()
    t0 = time.time()
    losses = []
    print(f"Training FastWAM Taylor2-FM: steps={args.steps}, bs={args.batch_size}x{args.grad_accum}", flush=True)
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            ctxs, masks = [], []
            for p_str in batch["prompt"]:
                if p_str not in prompt_cache:
                    model.text_encoder.to(model.device)
                    with torch.no_grad():
                        c, m = model.encode_prompt(p_str)
                    prompt_cache[p_str] = (c.detach(), m.detach())
                    model.text_encoder.to("cpu")
                c, m = prompt_cache[p_str]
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

            # 1. Full-batch 1st-order FM loss
            t_b = torch.rand((B,), device=model.device, dtype=torch.float32) * 0.998 + 0.001
            t_view = t_b.view(B, 1, 1)
            x_t = (t_view * noise.float() + (1.0 - t_view) * action.float()).to(dtype=action.dtype)
            u_target = (noise.float() - action.float())
            ts = (t_b * 1000.0).to(dtype=action.dtype)

            u_pred = model._denoise_action_with_video_cache(
                latents_action=x_t,
                timestep_action=ts,
                context=ctx_p,
                context_mask=ctx_mask_p,
                video_cache_k=vk,
                video_cache_v=vv,
                action_attention_mask=action_attn_mask,
            ).float()
            a_pred = model.action_expert.head.last_accel.float()
            loss_u = F.mse_loss(u_pred, u_target)

            # 2. 2nd-order Taylor curvature loss anchored to frozen teacher_expert
            dt_choices = torch.tensor([0.25, 0.5, 1.0], device=model.device)
            dt_macro = torch.minimum(dt_choices[torch.randint(0, len(dt_choices), (B,), device=model.device)], t_b)
            dt_view = dt_macro.view(B, 1, 1).clamp_min(1e-3)

            with torch.no_grad():
                orig_expert = model.action_expert
                model.action_expert = teacher_expert
                x_roll = x_t.float().clone()
                sub_dt = dt_view / 4.0
                for s in range(4):
                    t_sub = ((t_b - s * (dt_macro / 4.0)) * 1000.0).to(dtype=action.dtype)
                    u_sub = model._denoise_action_with_video_cache(
                        latents_action=x_roll.to(dtype=action.dtype),
                        timestep_action=t_sub,
                        context=ctx_p,
                        context_mask=ctx_mask_p,
                        video_cache_k=vk,
                        video_cache_v=vv,
                        action_attention_mask=action_attn_mask,
                    ).float()
                    x_roll = x_roll - sub_dt * u_sub
                model.action_expert = orig_expert
                u_eff_target = (x_t.float() - x_roll) / dt_view

            u_eff_pred = u_pred.detach() - 0.5 * dt_view * a_pred
            loss_a = F.mse_loss(u_eff_pred, u_eff_target)
            loss = (loss_u + 0.5 * loss_a) / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % 100 == 0 or step == 1:
            print(f"[FastWAM Taylor2] Step {step}/{args.steps} ({time.time()-t0:.1f}s) | loss={np.mean(losses[-20:]):.4f}", flush=True)

    os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
    save_dict = {"action_expert": model.action_expert.state_dict()}
    if model.proprio_encoder is not None:
        save_dict["proprio_encoder"] = model.proprio_encoder.state_dict()
    torch.save(save_dict, args.save_ckpt)

    guide = ChunkProximalGuide(horizon=32, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)
    out = {"mode": "fastwam_taylor2", "steps": args.steps, "tests": {}}
    for label, g, replan in [
        ("taylor2_standard_n2", None, 10),
        ("taylor2_long_r20_n2", None, 20),
        ("taylor2_guide_standard_n2", guide, 10),
        ("taylor2_guide_long_r20_n2", guide, 20),
    ]:
        print(f"=== Evaluating {label} ===", flush=True)
        res = run_stress_eval(model, processor, prompt_cache, args.num_trials, 2, replan, guide=g)
        out["tests"][label] = res
        print(f"=== {label}: SR={res['success_rate']*100:.1f}% ({res['successes']}/{res['episodes']}), arm_d2={res['arm_d2']:.6f}, bd2={res['boundary_d2']:.6f} ===", flush=True)

    os.makedirs(os.path.dirname(args.save_json), exist_ok=True)
    with open(args.save_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results to {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
