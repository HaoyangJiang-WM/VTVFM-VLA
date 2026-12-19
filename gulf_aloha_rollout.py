"""
ALOHA Sim Bimanual 14-DOF + Dual-Gripper Closed-Loop Benchmark (lerobot/aloha_sim_transfer_cube_human):
Compares:
- Baseline FM (1st-order)
- Scheme A: Hermite GP (v0, v1 ~ GP, x1-pred, Hybrid grippers=(6, 13))
- Scheme B: VTV Stochastic (VTV variational drift + interior Brownian bridge, x1-pred, Hybrid grippers=(6, 13))
  with configurable lambda, stoch_sigma, warm_start_gain, exec_steps, and num_steps_eval.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import transformers
if hasattr(transformers, "PreTrainedModel") and hasattr(transformers.PreTrainedModel, "set_use_kernels"):
    transformers.PreTrainedModel.set_use_kernels = lambda *args, **kwargs: None

import gymnasium as gym
import gym_aloha  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std.clamp_min(1e-6)


def unnormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x * std + mean


def prepare_batch(raw_batch, tokenizer, stats, device):
    img = raw_batch["observation.images.top"].to(device=device, dtype=torch.float32)
    if img.max() > 1.5:
        img = img / 255.0
    img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)

    state_raw = raw_batch["observation.state"].to(device=device, dtype=torch.float32)
    act_raw = raw_batch["action"].to(device=device, dtype=torch.float32)

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    state = normalize(state_raw, s_mean, s_std)
    actions = normalize(act_raw, a_mean, a_std)

    B = img.shape[0]
    prompts = ["Transfer the red cube from the right arm to the left arm."] * B
    tok = tokenizer(prompts, return_tensors="pt", padding="max_length", max_length=24, truncation=True)

    batch = {
        "observation.images.top": img,
        "observation.state": state,
        "observation.language.tokens": tok["input_ids"].to(device),
        "observation.language.attention_mask": tok["attention_mask"].to(device=device, dtype=torch.bool),
        "action": actions,
    }
    if "action_is_pad" in raw_batch:
        batch["action_is_pad"] = raw_batch["action_is_pad"].to(device)
    return batch


def eval_static(policy, val_loader, tokenizer, stats, device):
    policy.eval()
    res = {}
    arm_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    grip_idx = [6, 13]
    for n_steps in (5, 10):
        policy.config.num_steps = n_steps
        arm_mses, grip_mses, d2_list = [], [], []
        with torch.no_grad():
            for raw_batch in val_loader:
                batch = prepare_batch(raw_batch, tokenizer, stats, device)
                pred = policy.predict_action_chunk(batch)  # (B, H, 14)
                gt = batch["action"]
                arm_mses.append(F.mse_loss(pred[:, :, arm_idx], gt[:, :, arm_idx]).item())
                grip_mses.append(F.mse_loss(pred[:, :, grip_idx], gt[:, :, grip_idx]).item())
                accel = pred[:, 2:, arm_idx] - 2.0 * pred[:, 1:-1, arm_idx] + pred[:, :-2, arm_idx]
                d2_list.append(accel.pow(2).mean().item())
        res[str(n_steps)] = {
            "arm_mse": sum(arm_mses) / len(arm_mses),
            "grip_mse": sum(grip_mses) / len(grip_mses),
            "arm_d2": sum(d2_list) / len(d2_list),
        }
    policy.train()
    return res


def eval_closed_loop_aloha(
    policy,
    tokenizer,
    stats,
    device,
    n_episodes: int = 15,
    max_steps: int = 400,
    exec_steps: int = 25,
    num_steps_eval: int = 5,
    use_warm_start: bool = False,
    save_gif: str | None = None,
):
    policy.eval()
    policy.config.num_steps = num_steps_eval

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    tok = tokenizer(
        ["Transfer the red cube from the right arm to the left arm."],
        return_tensors="pt",
        padding="max_length",
        max_length=24,
        truncation=True,
    )
    lang_tokens = tok["input_ids"].to(device)
    lang_mask = tok["attention_mask"].to(device=device, dtype=torch.bool)

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
    max_rewards, successes = [], []
    gif_frames = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=2000 + ep)
        ep_max_r = 0.0
        t = 0
        done = False
        prev_leftover = None
        while t < max_steps and not done:
            frame_np = obs["pixels"]["top"]
            if save_gif and ep == 0 and (t % 4 == 0):
                gif_frames.append(frame_np.copy())
            img = torch.from_numpy(frame_np).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
            img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)
            state_raw = torch.from_numpy(obs["agent_pos"]).unsqueeze(0).to(device=device, dtype=torch.float32)
            state = normalize(state_raw, s_mean, s_std)
            batch = {
                "observation.images.top": img,
                "observation.state": state,
                "observation.language.tokens": lang_tokens,
                "observation.language.attention_mask": lang_mask,
            }
            with torch.no_grad():
                kwargs = {"prev_chunk_left_over": prev_leftover} if (use_warm_start and prev_leftover is not None) else {}
                chunk_norm = policy.predict_action_chunk(batch, **kwargs)  # (1, H, 14)
                if use_warm_start and chunk_norm.shape[1] > exec_steps:
                    prev_leftover = chunk_norm[:, exec_steps:, :].detach()
                chunk = unnormalize(chunk_norm, a_mean, a_std)[0].cpu().numpy()

            for k in range(exec_steps):
                if t >= max_steps or done:
                    break
                if save_gif and ep == 0 and k > 0 and (t % 4 == 0):
                    gif_frames.append(obs["pixels"]["top"].copy())
                obs, reward, terminated, truncated, info = env.step(chunk[k])
                ep_max_r = max(ep_max_r, float(reward))
                done = terminated or truncated
                t += 1
        max_rewards.append(ep_max_r)
        successes.append(1.0 if ep_max_r >= 4.0 else 0.0)

    env.close()
    if save_gif and len(gif_frames) > 0:
        from PIL import Image
        imgs = [Image.fromarray(f).resize((320, 240)) for f in gif_frames]
        imgs[0].save(save_gif, save_all=True, append_images=imgs[1:], duration=80, loop=0)
        print(f"Saved rollout GIF to {save_gif} ({len(imgs)} frames)", flush=True)
    policy.train()
    return {
        "mean_max_reward": sum(max_rewards) / len(max_rewards),
        "success_rate": sum(successes) / len(successes),
        "n_episodes": n_episodes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "scheme_a", "scheme_b"], required=True)
    parser.add_argument("--lam", type=float, default=0.0)
    parser.add_argument("--stoch_sigma", type=float, default=1.0)
    parser.add_argument("--sigma_v", type=float, default=0.5)
    parser.add_argument("--warm_start", type=float, default=0.0)
    parser.add_argument("--exec_steps", type=int, default=25)
    parser.add_argument("--num_steps_eval", type=int, default=5)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gp_lengthscale", type=float, default=5.0)
    parser.add_argument("--no_hybrid", action="store_true")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--save_gif", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    chunk_size = 50
    meta = LeRobotDatasetMetadata("lerobot/aloha_sim_transfer_cube_human")
    delta_timestamps = {"action": [i / meta.fps for i in range(chunk_size)]}
    dataset = LeRobotDataset("lerobot/aloha_sim_transfer_cube_human", delta_timestamps=delta_timestamps)
    n_total = len(dataset)
    n_train = int(n_total * 0.85)

    train_loader = DataLoader(
        Subset(dataset, list(range(0, n_train))),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(dataset, list(range(n_train, min(n_total, n_train + 256)))),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=2,
    )

    if args.mode == "baseline":
        cfg_kwargs = dict(use_vtv_fm=False)
    elif args.mode == "scheme_a":
        cfg_kwargs = dict(
            use_vtv_fm=True,
            vtv_sigma_v=1.0,
            vtv_gp_lengthscale=5.0,
            vtv_first_order_dims=(6, 13),
            vtv_v_dropout=0.0,
            vtv_pred_type="x1",
            vtv_bridge_mode="hermite_gp",
        )
    else:  # scheme_b
        cfg_kwargs = dict(
            use_vtv_fm=True,
            vtv_sigma_v=args.sigma_v,
            vtv_lambda=args.lam,
            vtv_gp_lengthscale=args.gp_lengthscale,
            vtv_first_order_dims=() if args.no_hybrid else (6, 13),
            vtv_v_dropout=0.0,
            vtv_pred_type="x1",
            vtv_bridge_mode="vtv_stochastic",
            vtv_stoch_sigma=args.stoch_sigma,
            vtv_warm_start_gain=args.warm_start,
        )

    cfg = SmolVLAConfig(
        load_vlm_weights=True,
        train_expert_only=True,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        max_action_dim=16,
        max_state_dim=16,
        num_steps=10,
        device="cuda",
        input_features={
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(14,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(14,)),
        },
        **cfg_kwargs,
    )

    policy = SmolVLAPolicy(cfg).to(device)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    train_iter = iter(train_loader)
    t0 = time.time()
    policy.train()
    for step in range(1, args.steps + 1):
        try:
            raw_batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            raw_batch = next(train_iter)
        batch = prepare_batch(raw_batch, tokenizer, meta.stats, device)
        optimizer.zero_grad()
        loss, _ = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0:
            print(f"[ALOHA {args.mode}] Step {step}/{args.steps} ({time.time()-t0:.1f}s) | loss={loss.item():.4f}", flush=True)

    static_res = eval_static(policy, val_loader, tokenizer, meta.stats, device)
    rollout_res = eval_closed_loop_aloha(
        policy,
        tokenizer,
        meta.stats,
        device,
        n_episodes=15,
        exec_steps=args.exec_steps,
        num_steps_eval=args.num_steps_eval,
        use_warm_start=(args.warm_start > 0.0),
        save_gif=args.save_gif,
    )
    out = {
        "mode": args.mode,
        "lam": args.lam,
        "stoch_sigma": args.stoch_sigma,
        "warm_start": args.warm_start,
        "exec_steps": args.exec_steps,
        "num_steps_eval": args.num_steps_eval,
        "steps": args.steps,
        "static": static_res,
        "closed_loop_aloha": rollout_res,
    }
    print(f"[ALOHA {args.mode}] FINAL: {json.dumps(out)}", flush=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
