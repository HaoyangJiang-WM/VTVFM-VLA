#!/usr/bin/env python3
"""
FastWAM 1st-Order Baseline vs. 2nd-Order Stochastic Bolza VTV-FM (Scheme B)
Finetuning & Closed-Loop LIBERO Evaluation.

Preserves 100% of pretrained Wan2.2-TI2V-5B video_expert + ActionDiT weights,
freezes video_expert / VAE / text_encoder, and finetunes action_expert + proprio_encoder
on HuggingFaceVLA/libero, followed by closed-loop LIBERO rollout evaluation.
"""
import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path

# Ensure FastWAM and local vtv_fm_bridge are importable (cross-platform Linux cluster & local Windows RTX 4090)
_LOCAL_FWAM = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "FastWAM"))
FASTWAM_ROOT = _LOCAL_FWAM if os.path.exists(_LOCAL_FWAM) else "/sciclone/scr10/hjiang16/FastWAM"
_REPO_DIR = os.path.abspath(os.path.dirname(__file__))
for p in [
    os.path.join(FASTWAM_ROOT, "src"),
    FASTWAM_ROOT,
    os.path.join(FASTWAM_ROOT, "experiments", "libero"),
    os.path.join(_REPO_DIR, "lerobot", "src", "lerobot", "policies", "smolvla"),
]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from huggingface_hub import hf_hub_download

from vtv_fm_bridge import SpatioTemporalVariationalBridge
from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from experiments.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    quat2axisangle,
)
from libero.libero import benchmark


class VTVActionEncoder(nn.Module):
    """Zero-initialized velocity injection wrapper around ActionDiT.action_encoder."""

    def __init__(self, base_encoder: nn.Linear, action_dim: int = 7):
        super().__init__()
        self.base_encoder = base_encoder
        self.vel_encoder = nn.Linear(
            action_dim,
            base_encoder.out_features,
            bias=False,
            device=base_encoder.weight.device,
            dtype=base_encoder.weight.dtype,
        )
        nn.init.zeros_(self.vel_encoder.weight)
        self.action_dim = action_dim

    def forward(self, xv: torch.Tensor) -> torch.Tensor:
        xv = xv.to(dtype=self.base_encoder.weight.dtype)
        x_t = xv[..., : self.action_dim]
        v_t = xv[..., self.action_dim :]
        return self.base_encoder(x_t) + self.vel_encoder(v_t)


def center_crop_resize_np(img: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = img.shape[:2]
    target_aspect = width / float(height)
    cur_aspect = w / float(h)
    if cur_aspect > target_aspect:
        new_w = int(round(h * target_aspect))
        x0 = (w - new_w) // 2
        img = img[:, x0 : x0 + new_w]
    elif cur_aspect < target_aspect:
        new_h = int(round(w / target_aspect))
        y0 = (h - new_h) // 2
        img = img[y0 : y0 + new_h, :]
    return np.array(Image.fromarray(img).resize((width, height), resample=Image.BILINEAR))


def build_fastwam_model_and_processor(
    ckpt_path: str, stats_path: str, device: str = "cuda", load_text_encoder: bool = True
):
    for name, fn in [
        ("eval", eval),
        ("max", lambda x: max(x)),
        ("split", lambda s, idx: s.split("/")[int(idx)]),
    ]:
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, fn)

    with initialize_config_dir(version_base=None, config_dir=f"{FASTWAM_ROOT}/configs"):
        cfg = compose(
            config_name="sim_libero",
            overrides=[
                "task=libero_uncond_2cam224_1e-4",
                f"ckpt={ckpt_path}",
                "model.skip_dit_load_from_pretrain=true",
                "model.redirect_common_files=false",
                f"model.load_text_encoder={str(load_text_encoder).lower()}",
                f"EVALUATION.dataset_stats_path={stats_path}",
                "EVALUATION.sigma_shift=1.0",
            ],
        )

    model = instantiate(cfg.model, device=device, model_dtype=torch.bfloat16)
    model.load_checkpoint(ckpt_path)
    model.to(device=device, dtype=torch.bfloat16)
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    processor: FastWAMProcessor = instantiate(cfg.data.train.processor)
    stats = load_dataset_stats_from_json(str(stats_path))
    processor.set_normalizer_from_stats(stats)
    return model, processor, cfg


class LiberoFastWAMDataset(torch.utils.data.Dataset):
    """Wraps HuggingFaceVLA/libero with exact FastWAMProcessor normalization."""

    def __init__(self, processor: FastWAMProcessor, action_horizon: int = 32):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        delta_ts = {"action": [i / 10.0 for i in range(action_horizon)]}
        self.ds = LeRobotDataset("HuggingFaceVLA/libero", delta_timestamps=delta_ts)
        self.processor = processor
        self.action_horizon = action_horizon
        self.act_norm = processor.normalizer.normalizers["action"]["default"]
        self.state_norm = processor.normalizer.normalizers["state"]["default"]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        # Images: [3, H, W] float in [0, 1] -> resize 224x224 -> concat horizontal -> [-1, 1]
        img = item["observation.images.image"]
        wrist = item.get("observation.images.wrist_image", item.get("observation.images.image2"))
        if img.shape[-2:] != (224, 224):
            img = F.interpolate(img.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)[0]
        if wrist.shape[-2:] != (224, 224):
            wrist = F.interpolate(wrist.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)[0]
        cat_img = torch.cat([img, wrist], dim=-1) * 2.0 - 1.0  # [3, 224, 448]

        # Proprio: [8]
        state = item["observation.state"].float().unsqueeze(0)  # [1, 8]
        proprio = self.state_norm.forward(state)[0]  # [8]

        # Action: [H, 7], flip gripper from [-1, +1] -> [0, 1] matching FastWAM dataloader
        action = item["action"].float().clone()  # [H, 7]
        action[..., -1] = (1.0 - action[..., -1]) / 2.0
        action_norm = self.act_norm.forward(action.unsqueeze(0))[0]  # [H, 7]

        prompt = item.get("task", "complete the manipulation task")
        if not isinstance(prompt, str):
            prompt = str(prompt)
        return {
            "image": cat_img,
            "proprio": proprio,
            "action": action_norm,
            "prompt": prompt,
        }


def compute_video_cache_batch(model, images, proprio, context, context_mask):
    """Frozen video_expert + VAE prefill under torch.no_grad()."""
    with torch.no_grad():
        # images: [B, 3, H, W] -> [B, 3, 1, H, W]
        imgs_5d = images.to(device=model.device, dtype=model.torch_dtype).unsqueeze(2)
        first_frame_latents = model.vae.model.encode(imgs_5d, model.vae.scale)
        fuse_flag = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))

        ctx, ctx_mask = model._append_proprio_to_context(
            context=context,
            context_mask=context_mask,
            proprio=proprio.to(device=model.device, dtype=model.torch_dtype),
        )
        t_video = torch.zeros((first_frame_latents.shape[0],), dtype=first_frame_latents.dtype, device=model.device)
        (
            video_tokens,
            _tv,
            video_t_mod,
            video_context,
            video_context_mask,
            video_freqs,
            _fv,
            _hv,
            _wv,
            tokens_per_frame,
        ) = model.video_expert.prepare(
            x=first_frame_latents,
            timestep=t_video,
            context=ctx,
            context_mask=ctx_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_tokens.shape[1])
        attn_mask = model._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=32,
            video_tokens_per_frame=tokens_per_frame,
            device=video_tokens.device,
        )
        video_attn_mask = attn_mask[:video_seq_len, :video_seq_len]
        action_attn_mask = attn_mask[video_seq_len:, :]
        vk, vv = model.mot.prefill_video_cache_tensor(
            video_tokens=video_tokens,
            video_freqs=video_freqs,
            video_t_mod=video_t_mod,
            video_context=video_context,
            video_context_mask=video_context_mask,
            video_attention_mask=video_attn_mask,
        )
    return vk, vv, ctx, ctx_mask, action_attn_mask


def infer_action_vtv(
    model,
    mode: str,
    bridge: SpatioTemporalVariationalBridge | None,
    input_image: torch.Tensor,
    proprio: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    num_inference_steps: int,
    sigma_shift: float = 1.0,
    seed: int = 42,
    infer_sigma_v: float = 0.05,
    v0_warm: torch.Tensor | None = None,
):
    """Unified inference for baseline (1st-order Euler) and scheme_b (2nd-order Bolza x1 + 1st-order gripper)."""
    model.eval()
    with torch.no_grad():
        vk, vv, ctx, ctx_mask, action_attn_mask = compute_video_cache_batch(
            model, input_image, proprio.unsqueeze(0), context, context_mask
        )
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn((1, 32, 7), generator=gen, device="cpu", dtype=torch.float32).to(
            device=model.device, dtype=model.torch_dtype
        )

        if mode == "baseline":
            ts, deltas = model.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=model.device,
                dtype=x.dtype,
                shift_override=sigma_shift,
            )
            for step_t, delta in zip(ts, deltas):
                t_b = step_t.unsqueeze(0).to(device=model.device, dtype=x.dtype)
                pred = model._denoise_action_with_video_cache(
                    latents_action=x,
                    timestep_action=t_b,
                    context=ctx,
                    context_mask=ctx_mask,
                    video_cache_k=vk,
                    video_cache_v=vv,
                    action_attention_mask=action_attn_mask,
                )
                x = model.infer_action_scheduler.step(pred, delta, x)
            return x[0].detach().float().cpu()

        # Scheme B with x1 prediction + analytical Bolza re-anchoring: t goes from 0 -> 1 (sigma = 1 - t)
        v = bridge.sample_v0(x.shape, x.device, dtype=x.dtype) * (infer_sigma_v / max(1e-6, bridge.sigma_v))
        if v0_warm is not None:
            v[:, :, :6] = v[:, :, :6] + v0_warm.to(device=x.device, dtype=x.dtype)
        v[:, :, 6] = 0.0  # 1st-order gripper
        dt = 1.0 / float(num_inference_steps)
        for k in range(num_inference_steps):
            t_cur = k * dt
            tau = max(1e-4, 1.0 - t_cur)
            ts_cur = torch.tensor([(1.0 - t_cur) * 1000.0], device=model.device, dtype=x.dtype)
            xv_cur = torch.cat([x, v], dim=-1)
            pred = model._denoise_action_with_video_cache(
                latents_action=xv_cur,
                timestep_action=ts_cur,
                context=ctx,
                context_mask=ctx_mask,
                video_cache_k=vk,
                video_cache_v=vv,
                action_attention_mask=action_attn_mask,
            )
            # x1_hat = x_t - (1 - t) * pred (aligned with FastWAM 1st-order pred = noise - x1)
            x1_hat = x - tau * pred

            if k == num_inference_steps - 1:
                x = x1_hat
                break

            s_step = torch.tensor([dt / tau], device=model.device, dtype=torch.float32)
            x_arm_next, v_arm_next_s, _ = bridge.interpolate(
                x[:, :, :6], v[:, :, :6] * tau, x1_hat[:, :, :6], s_step
            )
            v_arm_next = v_arm_next_s / tau
            x_grip_next = x[:, :, 6:7] + dt * (-pred[:, :, 6:7])
            x = torch.cat([x_arm_next, x_grip_next], dim=-1).to(dtype=x.dtype)
            v = torch.cat([v_arm_next, torch.zeros_like(x_grip_next)], dim=-1).to(dtype=x.dtype)
        return x[0].detach().float().cpu()


def eval_libero_closed_loop(
    model,
    processor: FastWAMProcessor,
    mode: str,
    bridge: SpatioTemporalVariationalBridge | None,
    prompt_cache: dict,
    suite_name: str,
    task_ids: list[int],
    num_trials: int,
    num_inference_steps: int,
    replan_steps: int = 10,
    seed: int = 42,
    infer_sigma_v: float = 0.05,
    warm_start_gain: float = 0.3,
):
    bench_dict = benchmark.get_benchmark_dict()
    task_suite = bench_dict[suite_name]()
    max_steps = 520 if suite_name == "libero_10" else 300
    act_norm = processor.normalizer.normalizers["action"]["default"]
    state_norm = processor.normalizer.normalizers["state"]["default"]

    total_succ = 0
    total_eps = 0
    arm_d2_list = []
    per_task = {}

    for tid in task_ids:
        task = task_suite.get_task(tid)
        init_states = task_suite.get_task_init_states(tid)
        env, task_desc = get_libero_env(task, resolution=256, seed=seed)
        if task_desc not in prompt_cache:
            raise KeyError(f"Prompt not in cache: {task_desc}")
        ctx, ctx_mask = prompt_cache[task_desc]

        task_succ = 0
        for trial in range(num_trials):
            env.reset()
            obs = env.set_init_state(init_states[trial % len(init_states)])
            action_plan = collections.deque()
            exec_arms = []
            prev_raw_act = None
            t_step = 0
            done = False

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
                    )
                    x_img = x_img * (2.0 / 255.0) - 1.0

                    state = np.concatenate(
                        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                    ).astype(np.float32)
                    proprio = state_norm.forward(torch.from_numpy(state).unsqueeze(0))[0].to(
                        device=model.device, dtype=model.torch_dtype
                    )

                    v0_warm = None
                    if mode == "scheme_b" and warm_start_gain > 0.0 and prev_raw_act is not None:
                        # Residual normalized velocity from previous chunk's unexecuted tail
                        tail = prev_raw_act[replan_steps:, :6]  # [22, 6]
                        v_res = torch.zeros((1, 32, 6), dtype=torch.float32)
                        v_res[:, : tail.shape[0], :] = (tail - tail[0:1, :]) * warm_start_gain
                        v0_warm = v_res

                    raw_act = infer_action_vtv(
                        model=model,
                        mode=mode,
                        bridge=bridge,
                        input_image=x_img,
                        proprio=proprio,
                        context=ctx,
                        context_mask=ctx_mask,
                        num_inference_steps=num_inference_steps,
                        seed=42 + trial,
                        infer_sigma_v=infer_sigma_v,
                        v0_warm=v0_warm,
                    )
                    prev_raw_act = raw_act.clone()
                    denorm = act_norm.backward(raw_act.unsqueeze(0))[0].numpy()
                    denorm[..., -1] = denorm[..., -1] * 2.0 - 1.0
                    denorm = invert_gripper_action(denorm)
                    denorm[..., -1] = np.sign(denorm[..., -1])
                    action_plan.extend(denorm[:replan_steps])

                act = action_plan.popleft()
                exec_arms.append(act[:6].copy())
                obs, _, done, _ = env.step(act.tolist())
                if done:
                    task_succ += 1
                    break
                t_step += 1

            total_eps += 1
            if len(exec_arms) >= 4:
                arr = np.asarray(exec_arms)
                d2 = np.diff(arr, n=2, axis=0)
                arm_d2_list.append(float(np.mean(d2**2)))

        total_succ += task_succ
        per_task[tid] = {"task": task_desc, "success": task_succ, "trials": num_trials}
        print(f"  [Eval N={num_inference_steps}] {suite_name} task {tid}: {task_succ}/{num_trials}", flush=True)
        env.close()

    return {
        "suite": suite_name,
        "N": num_inference_steps,
        "success_rate": total_succ / max(1, total_eps),
        "successes": total_succ,
        "episodes": total_eps,
        "arm_d2": float(np.mean(arm_d2_list)) if arm_d2_list else 0.0,
        "per_task": per_task,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "scheme_b"], required=True)
    parser.add_argument("--train_steps", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--task_ids", type=str, default="0,1,2,3,4")
    parser.add_argument("--num_trials", type=int, default=5)
    parser.add_argument("--eval_n", type=str, default="2,5")
    parser.add_argument("--save_json", type=str, required=True)
    parser.add_argument("--save_ckpt", type=str, default="")
    parser.add_argument("--load_ckpt", type=str, default="")
    parser.add_argument("--infer_sigma_v", type=float, default=0.05)
    parser.add_argument("--warm_start_gain", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt_path = hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224.pt")
    stats_path = hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224_dataset_stats.json")
    model, processor, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda")

    # Pre-encode all benchmark + dataset task prompts once, then offload text_encoder to CPU
    bench_dict = benchmark.get_benchmark_dict()
    task_suite = bench_dict[args.suite]()
    task_ids = [int(x) for x in args.task_ids.split(",")]
    prompts = set()
    for tid in range(task_suite.n_tasks):
        prompts.add(task_suite.get_task(tid).language)

    ds = LiberoFastWAMDataset(processor, action_horizon=32)
    if hasattr(ds.ds, "meta") and hasattr(ds.ds.meta, "tasks"):
        for t in ds.ds.meta.tasks.values() if isinstance(ds.ds.meta.tasks, dict) else ds.ds.meta.tasks:
            prompts.add(str(t))

    prompt_cache = {}
    with torch.no_grad():
        for p in prompts:
            ctx, ctx_mask = model.encode_prompt(p)
            prompt_cache[p] = (ctx.detach(), ctx_mask.detach())
    if model.text_encoder is not None:
        model.text_encoder.to("cpu")
        torch.cuda.empty_cache()
    print(f"Cached {len(prompt_cache)} prompts, text_encoder offloaded to CPU.", flush=True)

    # Freeze video_expert & vae; train only action_expert + proprio_encoder
    for p in model.video_expert.parameters():
        p.requires_grad_(False)
    for p in model.vae.parameters():
        p.requires_grad_(False)
    model.video_expert.eval()
    model.vae.eval()
    model.action_expert.use_gradient_checkpointing = True

    bridge = None
    if args.mode == "scheme_b":
        bridge = SpatioTemporalVariationalBridge(
            horizon=32, sigma_v=0.25, gp_lengthscale=3.0, alpha=0.5, gamma=0.5, lam=2.0
        )
        model.action_expert.action_encoder = VTVActionEncoder(model.action_expert.action_encoder, action_dim=7)

    trainable_params = list(model.action_expert.parameters())
    if model.proprio_encoder is not None:
        trainable_params.extend(list(model.proprio_encoder.parameters()))

    losses = []
    if args.load_ckpt:
        payload = torch.load(args.load_ckpt, map_location="cpu")
        model.action_expert.load_state_dict(payload["action_expert"])
        if model.proprio_encoder is not None and "proprio_encoder" in payload:
            model.proprio_encoder.load_state_dict(payload["proprio_encoder"])
        print(f"Loaded finetuned checkpoint from {args.load_ckpt}", flush=True)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.train_steps), eta_min=args.lr * 0.1
        )

        loader = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True
        )
        data_iter = iter(loader)

        print(f"Starting finetuning: mode={args.mode}, steps={args.train_steps}, bs={args.batch_size}x{args.grad_accum}", flush=True)
        t0 = time.time()
        model.action_expert.train()
        if model.proprio_encoder is not None:
            model.proprio_encoder.train()

        for step in range(1, args.train_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.grad_accum):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    batch = next(data_iter)

                # Encode prompts on the fly if unseen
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

                if args.mode == "baseline":
                    ts = model.train_action_scheduler.sample_training_t(B, model.device, action.dtype)
                    noisy_act = model.train_action_scheduler.add_noise(action, noise, ts)
                    target = model.train_action_scheduler.training_target(action, noise, ts)
                    pred = model._denoise_action_with_video_cache(
                        latents_action=noisy_act,
                        timestep_action=ts,
                        context=ctx_p,
                        context_mask=ctx_mask_p,
                        video_cache_k=vk,
                        video_cache_v=vv,
                        action_attention_mask=action_attn_mask,
                    )
                    w = model.train_action_scheduler.training_weight(ts).view(B, 1, 1)
                    loss = ((pred.float() - target.float()) ** 2 * w).mean() / args.grad_accum
                else:
                    # Scheme B: t in [0.001, 0.999]
                    t = torch.rand((B,), device=model.device, dtype=torch.float32) * 0.998 + 0.001
                    v0 = bridge.sample_v0(action.shape, model.device, dtype=action.dtype)
                    x_t, v_t, a_t = bridge.interpolate(noise, v0, action, t)
                    t_view = t.view(B, 1, 1)
                    eps_gp = bridge.sample_v0(action.shape, model.device, dtype=action.dtype) / 0.25
                    v_t = v_t + 0.35 * torch.sqrt((t_view * (1.0 - t_view)).clamp_min(0.0)) * eps_gp
                    u_t = a_t.clone()

                    # Hybrid manifold: gripper dim 6 is 1st-order FM
                    x_t[:, :, 6] = (1.0 - t_view[:, :, 0]) * noise[:, :, 6] + t_view[:, :, 0] * action[:, :, 6]
                    v_t[:, :, 6] = 0.0
                    u_t[:, :, 6] = action[:, :, 6] - noise[:, :, 6]

                    # Velocity dropout (15%) to prevent velocity shortcutting
                    if torch.rand(1).item() < 0.15:
                        v_t = torch.zeros_like(v_t)

                    ts = ((1.0 - t) * 1000.0).to(dtype=action.dtype)
                    xv_t = torch.cat([x_t, v_t], dim=-1).to(dtype=action.dtype)
                    pred = model._denoise_action_with_video_cache(
                        latents_action=xv_t,
                        timestep_action=ts,
                        context=ctx_p,
                        context_mask=ctx_mask_p,
                        video_cache_k=vk,
                        video_cache_v=vv,
                        action_attention_mask=action_attn_mask,
                    )
                    x1_hat = x_t.float() - (1.0 - t_view.float()) * pred.float()
                    loss = F.mse_loss(x1_hat, action.float()) / args.grad_accum

                loss.backward()
                step_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            lr_scheduler.step()
            losses.append(step_loss)
            if step % 50 == 0 or step == 1:
                print(f"[Step {step}/{args.train_steps}] loss={np.mean(losses[-20:]):.5f} elapsed={time.time()-t0:.1f}s", flush=True)

        if args.save_ckpt:
            os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
            ckpt_out = {"action_expert": model.action_expert.state_dict()}
            if model.proprio_encoder is not None:
                ckpt_out["proprio_encoder"] = model.proprio_encoder.state_dict()
            torch.save(ckpt_out, args.save_ckpt)
            print(f"Saved finetuned checkpoint to {args.save_ckpt}", flush=True)

    # Closed-loop evaluation
    eval_ns = [int(n) for n in args.eval_n.split(",")]
    results = {
        "mode": args.mode,
        "train_steps": args.train_steps,
        "final_loss": float(np.mean(losses[-50:])) if losses else None,
        "evals": [],
    }
    for n_steps in eval_ns:
        res = eval_libero_closed_loop(
            model=model,
            processor=processor,
            mode=args.mode,
            bridge=bridge,
            prompt_cache=prompt_cache,
            suite_name=args.suite,
            task_ids=task_ids,
            num_trials=args.num_trials,
            num_inference_steps=n_steps,
            seed=args.seed,
            infer_sigma_v=args.infer_sigma_v,
            warm_start_gain=args.warm_start_gain,
        )
        results["evals"].append(res)
        print(f"=== SUMMARY mode={args.mode} N={n_steps}: SR={res['success_rate']*100:.1f}% ({res['successes']}/{res['episodes']}), arm_d2={res['arm_d2']:.6f} ===", flush=True)

    os.makedirs(os.path.dirname(args.save_json), exist_ok=True)
    with open(args.save_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
