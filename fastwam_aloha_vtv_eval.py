#!/usr/bin/env python3
"""
Fair Same-Init Comparison on FastWAM (Wan2.2-TI2V-5B + 1.02B ActionDiT):
1st-Order Flow Matching vs. 2nd-Order Stochastic Bolza VTV-FM (Scheme B)
on ALOHA Sim Bimanual 14-DOF (50Hz, gym_aloha/AlohaTransferCube-v0).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")

FASTWAM_ROOT = "/sciclone/scr10/hjiang16/FastWAM"
for p in [
    f"{FASTWAM_ROOT}/src",
    FASTWAM_ROOT,
    "/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src/lerobot/policies/smolvla",
    "/sciclone/scr10/hjiang16/vtvfm_vla",
]:
    if p not in sys.path:
        sys.path.insert(0, p)

import gymnasium as gym
import gym_aloha  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from vtv_fm_bridge import SpatioTemporalVariationalBridge
from fastwam_vtv_finetune_eval import VTVActionEncoder, build_fastwam_model_and_processor


ARM_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP_IDX = [6, 13]
HORIZON = 50


def compute_video_cache_aloha(model, images, proprio, context, context_mask):
    with torch.no_grad():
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
            action_seq_len=HORIZON,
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


class AlohaFastWAMDataset(torch.utils.data.Dataset):
    def __init__(self, ds: LeRobotDataset, stats: dict):
        self.ds = ds
        self.s_mean = torch.as_tensor(stats["observation.state"]["mean"], dtype=torch.float32)
        self.s_std = torch.as_tensor(stats["observation.state"]["std"], dtype=torch.float32).clamp_min(1e-6)
        self.a_mean = torch.as_tensor(stats["action"]["mean"], dtype=torch.float32)
        self.a_std = torch.as_tensor(stats["action"]["std"], dtype=torch.float32).clamp_min(1e-6)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        img = item["observation.images.top"].float()
        if img.max() > 1.5:
            img = img / 255.0
        img = F.interpolate(img.unsqueeze(0), size=(224, 448), mode="bilinear", align_corners=False)[0]
        img = img * 2.0 - 1.0  # [-1, 1]

        state = (item["observation.state"].float() - self.s_mean) / self.s_std
        action = (item["action"].float() - self.a_mean) / self.a_std
        pad = item.get("action_is_pad", torch.zeros(HORIZON, dtype=torch.bool))
        return {"image": img, "proprio": state, "action": action, "action_is_pad": pad}


def infer_aloha_chunk(
    model,
    mode: str,
    bridge: SpatioTemporalVariationalBridge | None,
    img: torch.Tensor,
    proprio: torch.Tensor,
    ctx: torch.Tensor,
    ctx_mask: torch.Tensor,
    num_inference_steps: int,
    seed: int = 42,
    infer_sigma_v: float = 0.05,
    v0_warm: torch.Tensor | None = None,
):
    model.eval()
    with torch.no_grad():
        vk, vv, ctx_p, ctx_mask_p, action_attn_mask = compute_video_cache_aloha(
            model, img, proprio.unsqueeze(0), ctx, ctx_mask
        )
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn((1, HORIZON, 14), generator=gen, device="cpu", dtype=torch.float32).to(
            device=model.device, dtype=model.torch_dtype
        )

        if mode == "baseline":
            ts, deltas = model.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=model.device,
                dtype=x.dtype,
                shift_override=1.0,
            )
            for step_t, delta in zip(ts, deltas):
                t_b = step_t.unsqueeze(0).to(device=model.device, dtype=x.dtype)
                pred = model._denoise_action_with_video_cache(
                    latents_action=x,
                    timestep_action=t_b,
                    context=ctx_p,
                    context_mask=ctx_mask_p,
                    video_cache_k=vk,
                    video_cache_v=vv,
                    action_attention_mask=action_attn_mask,
                )
                x = model.infer_action_scheduler.step(pred, delta, x)
            return x[0].detach().float().cpu()

        # Scheme B: 2nd-order Bolza x1 re-anchoring on ARM_IDX, 1st-order Euler on GRIP_IDX
        v = bridge.sample_v0(x.shape, x.device, dtype=x.dtype) * (infer_sigma_v / max(1e-6, bridge.sigma_v))
        if v0_warm is not None:
            v[:, :, ARM_IDX] = v[:, :, ARM_IDX] + v0_warm.to(device=x.device, dtype=x.dtype)
        v[:, :, GRIP_IDX] = 0.0

        dt = 1.0 / float(num_inference_steps)
        for k in range(num_inference_steps):
            t_cur = k * dt
            tau = max(1e-4, 1.0 - t_cur)
            ts_cur = torch.tensor([(1.0 - t_cur) * 1000.0], device=model.device, dtype=x.dtype)
            xv_cur = torch.cat([x, v], dim=-1)
            pred = model._denoise_action_with_video_cache(
                latents_action=xv_cur,
                timestep_action=ts_cur,
                context=ctx_p,
                context_mask=ctx_mask_p,
                video_cache_k=vk,
                video_cache_v=vv,
                action_attention_mask=action_attn_mask,
            )
            x1_hat = x - tau * pred
            if k == num_inference_steps - 1:
                x = x1_hat
                break

            s_step = torch.tensor([dt / tau], device=model.device, dtype=torch.float32)
            x_arm_next, v_arm_next_s, _ = bridge.interpolate(
                x[:, :, ARM_IDX], v[:, :, ARM_IDX] * tau, x1_hat[:, :, ARM_IDX], s_step
            )
            v_arm_next = v_arm_next_s / tau
            x_next = x.clone()
            x_next[:, :, ARM_IDX] = x_arm_next.to(dtype=x.dtype)
            x_next[:, :, GRIP_IDX] = x[:, :, GRIP_IDX] + dt * (-pred[:, :, GRIP_IDX])
            v_next = torch.zeros_like(v)
            v_next[:, :, ARM_IDX] = v_arm_next.to(dtype=x.dtype)
            x, v = x_next, v_next
        return x[0].detach().float().cpu()


def eval_aloha_closed_loop(
    model,
    mode: str,
    bridge,
    stats: dict,
    ctx: torch.Tensor,
    ctx_mask: torch.Tensor,
    n_episodes: int = 15,
    num_inference_steps: int = 5,
    exec_steps: int = 25,
    max_steps: int = 400,
    infer_sigma_v: float = 0.05,
    warm_start_gain: float = 0.3,
):
    s_mean = torch.as_tensor(stats["observation.state"]["mean"], dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], dtype=torch.float32).clamp_min(1e-6)
    a_mean = torch.as_tensor(stats["action"]["mean"], dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], dtype=torch.float32).clamp_min(1e-6)

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
    max_rewards, successes = [], []
    all_d2, boundary_d2 = [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=2000 + ep)
        ep_max_r = 0.0
        t = 0
        done = False
        prev_raw = None
        exec_arms = []
        is_boundary = []

        while t < max_steps and not done:
            frame_np = obs["pixels"]["top"]
            img = torch.from_numpy(frame_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            img = F.interpolate(img, size=(224, 448), mode="bilinear", align_corners=False)
            img = (img * 2.0 - 1.0).to(device=model.device, dtype=model.torch_dtype)

            state_raw = torch.from_numpy(obs["agent_pos"]).float()
            proprio = ((state_raw - s_mean) / s_std).to(device=model.device, dtype=model.torch_dtype)

            v0_warm = None
            if mode == "scheme_b" and warm_start_gain > 0.0 and prev_raw is not None:
                tail = prev_raw[exec_steps:, ARM_IDX]
                v_res = torch.zeros((1, HORIZON, len(ARM_IDX)), dtype=torch.float32)
                v_res[:, : tail.shape[0], :] = (tail - tail[0:1, :]) * warm_start_gain
                v0_warm = v_res

            raw_chunk = infer_aloha_chunk(
                model=model,
                mode=mode,
                bridge=bridge,
                img=img,
                proprio=proprio,
                ctx=ctx,
                ctx_mask=ctx_mask,
                num_inference_steps=num_inference_steps,
                seed=2000 + ep,
                infer_sigma_v=infer_sigma_v,
                v0_warm=v0_warm,
            )
            prev_raw = raw_chunk.clone()
            chunk = (raw_chunk * a_std + a_mean).numpy()

            for k in range(exec_steps):
                if t >= max_steps or done:
                    break
                exec_arms.append(chunk[k, ARM_IDX].copy())
                is_boundary.append(k == 0 and t > 0)
                obs, reward, terminated, truncated, _ = env.step(chunk[k])
                ep_max_r = max(ep_max_r, float(reward))
                done = terminated or truncated
                t += 1

        max_rewards.append(ep_max_r)
        successes.append(1.0 if ep_max_r >= 4.0 else 0.0)
        if len(exec_arms) >= 4:
            arr = np.asarray(exec_arms)
            d2 = np.diff(arr, n=2, axis=0)
            d2_sq = np.mean(d2**2, axis=1)
            all_d2.extend(d2_sq.tolist())
            for idx in range(len(d2_sq)):
                if is_boundary[idx + 1] or is_boundary[idx + 2]:
                    boundary_d2.append(float(d2_sq[idx]))

        print(f"  [ALOHA N={num_inference_steps}] ep={ep+1}/{n_episodes} max_r={ep_max_r:.1f} succ={ep_max_r>=4.0}", flush=True)

    env.close()
    return {
        "N": num_inference_steps,
        "episodes": n_episodes,
        "success_rate": float(np.mean(successes)),
        "successes": int(sum(successes)),
        "mean_max_reward": float(np.mean(max_rewards)),
        "arm_d2": float(np.mean(all_d2)) if all_d2 else 0.0,
        "boundary_d2": float(np.mean(boundary_d2)) if boundary_d2 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "scheme_b"], required=True)
    parser.add_argument("--train_steps", type=int, default=1600)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--n_episodes", type=int, default=15)
    parser.add_argument("--eval_n", type=str, default="2,5")
    parser.add_argument("--save_ckpt", type=str, default="")
    parser.add_argument("--save_json", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ckpt_path = hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224.pt")
    stats_path = hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224_dataset_stats.json")
    prompt_cache_path = "/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/prompt_cache.pt"
    use_cached_prompts = os.path.exists(prompt_cache_path)
    model, _, _ = build_fastwam_model_and_processor(
        ckpt_path, stats_path, device="cuda", load_text_encoder=not use_cached_prompts
    )

    prompt = "Transfer the red cube from the right arm to the left arm."
    if use_cached_prompts:
        raw_cache = torch.load(prompt_cache_path, map_location="cpu")
        ctx_single = raw_cache[prompt][0].to(device="cuda", dtype=model.torch_dtype)
        mask_single = raw_cache[prompt][1].to(device="cuda")
    else:
        with torch.no_grad():
            ctx_single, mask_single = model.encode_prompt(prompt)
        if model.text_encoder is not None:
            model.text_encoder.to("cpu")
            torch.cuda.empty_cache()

    # Freeze video_expert & vae
    for p in model.video_expert.parameters():
        p.requires_grad_(False)
    for p in model.vae.parameters():
        p.requires_grad_(False)
    model.video_expert.eval()
    model.vae.eval()
    model.action_expert.use_gradient_checkpointing = True

    # Adapt FastWAM to 14-DoF ALOHA with identical init for baseline & scheme_b
    torch.manual_seed(args.seed)
    model.proprio_dim = 14
    model.proprio_encoder = nn.Linear(14, model.text_dim, device=model.device, dtype=model.torch_dtype)
    model.action_expert.action_dim = 14
    base_enc = nn.Linear(14, model.action_expert.hidden_dim, device=model.device, dtype=model.torch_dtype)
    model.action_expert.head = nn.Linear(model.action_expert.hidden_dim, 14, device=model.device, dtype=model.torch_dtype)

    bridge = None
    if args.mode == "baseline":
        model.action_expert.action_encoder = base_enc
    else:
        bridge = SpatioTemporalVariationalBridge(
            horizon=HORIZON, sigma_v=0.25, gp_lengthscale=3.0, alpha=0.5, gamma=0.5, lam=2.0
        )
        model.action_expert.action_encoder = VTVActionEncoder(base_enc, action_dim=14)

    delta_ts = {"action": [i / 50.0 for i in range(HORIZON)]}
    raw_ds = LeRobotDataset("lerobot/aloha_sim_transfer_cube_human", delta_timestamps=delta_ts)
    aloha_stats = raw_ds.meta.stats
    ds = AlohaFastWAMDataset(raw_ds, aloha_stats)

    trainable_params = list(model.action_expert.parameters()) + list(model.proprio_encoder.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.train_steps), eta_min=args.lr * 0.1
    )

    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True
    )
    data_iter = iter(loader)

    print(f"Starting FastWAM-ALOHA training: mode={args.mode}, steps={args.train_steps}", flush=True)
    t0 = time.time()
    losses = []
    model.action_expert.train()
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

            B = batch["action"].shape[0]
            ctx_b = ctx_single.expand(B, -1, -1)
            mask_b = mask_single.expand(B, -1)

            vk, vv, ctx_p, ctx_mask_p, action_attn_mask = compute_video_cache_aloha(
                model, batch["image"], batch["proprio"], ctx_b, mask_b
            )
            action = batch["action"].to(device=model.device, dtype=model.torch_dtype)
            pad = batch["action_is_pad"].to(device=model.device)
            valid = (~pad).float().unsqueeze(-1)  # [B, H, 1]
            noise = torch.randn_like(action)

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
                loss = (((pred.float() - target.float()) ** 2) * w * valid).sum() / valid.sum().clamp_min(1.0) / 14.0 / args.grad_accum
            else:
                t = torch.rand((B,), device=model.device, dtype=torch.float32) * 0.998 + 0.001
                v0 = bridge.sample_v0(action.shape, model.device, dtype=action.dtype)
                x_t, v_t, _ = bridge.interpolate(noise, v0, action, t)
                t_view = t.view(B, 1, 1)
                eps_gp = bridge.sample_v0(action.shape, model.device, dtype=action.dtype) / 0.25
                v_t = v_t + 0.35 * torch.sqrt((t_view * (1.0 - t_view)).clamp_min(0.0)) * eps_gp

                # Hybrid manifold: 1st-order grippers [6, 13]
                for g in GRIP_IDX:
                    x_t[:, :, g] = (1.0 - t_view[:, :, 0]) * noise[:, :, g] + t_view[:, :, 0] * action[:, :, g]
                    v_t[:, :, g] = 0.0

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
                loss = (((x1_hat - action.float()) ** 2) * valid).sum() / valid.sum().clamp_min(1.0) / 14.0 / args.grad_accum

            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        lr_scheduler.step()
        losses.append(step_loss)
        if step % 100 == 0 or step == 1:
            print(f"[Step {step}/{args.train_steps}] loss={np.mean(losses[-20:]):.5f} elapsed={time.time()-t0:.1f}s", flush=True)

    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
        torch.save(
            {
                "action_expert": model.action_expert.state_dict(),
                "proprio_encoder": model.proprio_encoder.state_dict(),
            },
            args.save_ckpt,
        )

    eval_ns = [int(n) for n in args.eval_n.split(",")]
    results = {"mode": args.mode, "train_steps": args.train_steps, "final_loss": float(np.mean(losses[-50:])), "evals": []}
    for n_steps in eval_ns:
        res = eval_aloha_closed_loop(
            model=model,
            mode=args.mode,
            bridge=bridge,
            stats=aloha_stats,
            ctx=ctx_single,
            ctx_mask=mask_single,
            n_episodes=args.n_episodes,
            num_inference_steps=n_steps,
        )
        results["evals"].append(res)
        print(
            f"=== ALOHA SUMMARY mode={args.mode} N={n_steps}: SR={res['success_rate']*100:.1f}% ({res['successes']}/{res['episodes']}), "
            f"reward={res['mean_max_reward']:.3f}, arm_d2={res['arm_d2']:.6f}, boundary_d2={res['boundary_d2']:.6f} ===",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.save_json), exist_ok=True)
    with open(args.save_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
