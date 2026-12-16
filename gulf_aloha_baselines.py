"""
ALOHA Sim Paper Baselines (ACT, Diffusion Policy, VQ-BeT, pi0.5) on lerobot/aloha_sim_transfer_cube_human.
Uses the exact same train/val split, normalization, static metrics, and 15-episode MuJoCo closed-loop
rollout protocol as gulf_aloha_rollout.py for apples-to-apples comparison.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import gym_aloha  # noqa: F401
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.vqbet.configuration_vqbet import VQBeTConfig
from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std.clamp_min(1e-6)


def unnormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x * std + mean


def prepare_batch(raw_batch, stats, device, policy_type: str, tokenizer=None):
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
    is_pad = (
        raw_batch["action_is_pad"].to(device=device, dtype=torch.bool)
        if "action_is_pad" in raw_batch
        else torch.zeros(actions.shape[:2], device=device, dtype=torch.bool)
    )

    if policy_type in ("diffusion", "vqbet"):
        img = img.unsqueeze(1)
        state = state.unsqueeze(1)

    batch = {
        "observation.images.top": img,
        "observation.state": state,
        "action": actions,
        "action_is_pad": is_pad,
    }
    if policy_type == "pi05":
        B = img.shape[0]
        if tokenizer is not None:
            tok = tokenizer(
                ["Transfer the red cube from the right arm to the left arm."] * B,
                return_tensors="pt",
                padding="max_length",
                max_length=48,
                truncation=True,
            )
            batch["observation.language.tokens"] = tok["input_ids"].to(device)
            batch["observation.language.attention_mask"] = tok["attention_mask"].to(device=device, dtype=torch.bool)
        else:
            batch["observation.language.tokens"] = torch.ones((B, 48), dtype=torch.long, device=device)
            batch["observation.language.attention_mask"] = torch.ones((B, 48), dtype=torch.bool, device=device)
    return batch


def eval_static(policy, val_loader, stats, device, policy_type: str, tokenizer=None):
    policy.eval()
    arm_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    grip_idx = [6, 13]
    arm_mses, grip_mses, d2_list = [], [], []
    with torch.no_grad():
        for raw_batch in val_loader:
            batch = prepare_batch(raw_batch, stats, device, policy_type, tokenizer=tokenizer)
            if policy_type == "vqbet":
                b_vq = {
                    "observation.images": batch["observation.images.top"].unsqueeze(2),
                    "observation.state": batch["observation.state"],
                }
                pred = policy.vqbet(b_vq, rollout=True)[:, : policy.config.action_chunk_size]
            else:
                pred = policy.predict_action_chunk(batch)  # (B, H, 14)
            gt = batch["action"]
            H = min(pred.shape[1], gt.shape[1])
            pred = pred[:, :H].float()
            gt = gt[:, :H].float()
            arm_mses.append(F.mse_loss(pred[:, :, arm_idx], gt[:, :, arm_idx]).item())
            grip_mses.append(F.mse_loss(pred[:, :, grip_idx], gt[:, :, grip_idx]).item())
            if H >= 3:
                accel = pred[:, 2:, arm_idx] - 2.0 * pred[:, 1:-1, arm_idx] + pred[:, :-2, arm_idx]
                d2_list.append(accel.pow(2).mean().item())
    policy.train()
    return {
        "arm_mse": sum(arm_mses) / len(arm_mses),
        "grip_mse": sum(grip_mses) / len(grip_mses),
        "arm_d2": sum(d2_list) / len(d2_list) if d2_list else 0.0,
    }


def eval_closed_loop_aloha(
    policy, stats, device, policy_type: str, tokenizer=None, n_episodes: int = 15, max_steps: int = 400, exec_steps: int = 25, save_gif: str | None = None
):
    policy.eval()
    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    lang_tokens = lang_mask = None
    if policy_type == "pi05":
        if tokenizer is not None:
            tok = tokenizer(
                ["Transfer the red cube from the right arm to the left arm."],
                return_tensors="pt",
                padding="max_length",
                max_length=48,
                truncation=True,
            )
            lang_tokens = tok["input_ids"].to(device)
            lang_mask = tok["attention_mask"].to(device=device, dtype=torch.bool)
        else:
            lang_tokens = torch.ones((1, 48), dtype=torch.long, device=device)
            lang_mask = torch.ones((1, 48), dtype=torch.bool, device=device)

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
    max_rewards, successes = [], []
    gif_frames = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=2000 + ep)
        ep_max_r = 0.0
        t = 0
        done = False
        while t < max_steps and not done:
            frame_np = obs["pixels"]["top"]
            if save_gif and ep == 0 and (t % 4 == 0):
                gif_frames.append(frame_np.copy())
            img = torch.from_numpy(frame_np).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
            img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)
            state_raw = torch.from_numpy(obs["agent_pos"]).unsqueeze(0).to(device=device, dtype=torch.float32)
            state = normalize(state_raw, s_mean, s_std)
            if policy_type in ("diffusion", "vqbet"):
                img = img.unsqueeze(1)
                state = state.unsqueeze(1)
            batch = {
                "observation.images.top": img,
                "observation.state": state,
            }
            if policy_type == "pi05":
                batch["observation.language.tokens"] = lang_tokens
                batch["observation.language.attention_mask"] = lang_mask

            with torch.no_grad():
                if policy_type == "vqbet":
                    b_vq = {
                        "observation.images": batch["observation.images.top"].unsqueeze(2),
                        "observation.state": batch["observation.state"],
                    }
                    chunk_norm = policy.vqbet(b_vq, rollout=True)[:, : policy.config.action_chunk_size].float()
                else:
                    chunk_norm = policy.predict_action_chunk(batch).float()  # (1, H, 14)
                chunk = unnormalize(chunk_norm, a_mean, a_std)[0].cpu().numpy()

            for k in range(min(exec_steps, len(chunk))):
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
    parser.add_argument("--policy", choices=["act", "diffusion", "vqbet", "pi05"], required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--exec_steps", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--save_gif", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)

    if args.policy == "diffusion":
        chunk_size = 48
    elif args.policy == "vqbet":
        chunk_size = 15
    else:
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

    input_features = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(14,)),
    }
    output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(14,)),
    }

    tokenizer = None
    if args.policy == "act":
        cfg = ACTConfig(
            n_obs_steps=1,
            chunk_size=chunk_size,
            n_action_steps=args.exec_steps,
            input_features=input_features,
            output_features=output_features,
            device="cuda",
        )
        policy = ACTPolicy(cfg).to(device)
        lr = 1e-4
    elif args.policy == "diffusion":
        cfg = DiffusionConfig(
            n_obs_steps=1,
            horizon=chunk_size,
            n_action_steps=args.exec_steps,
            drop_n_last_frames=0,
            noise_scheduler_type="DDIM",
            num_inference_steps=10,
            crop_shape=None,
            input_features=input_features,
            output_features=output_features,
            device="cuda",
        )
        policy = DiffusionPolicy(cfg).to(device)
        lr = 1e-4
    elif args.policy == "vqbet":
        cfg = VQBeTConfig(
            n_obs_steps=1,
            n_action_pred_token=1,
            action_chunk_size=chunk_size,
            n_vqvae_training_steps=500,
            crop_shape=None,
            input_features=input_features,
            output_features=output_features,
            device="cuda",
        )
        policy = VQBeTPolicy(cfg).to(device)
        lr = 1e-4
    else:  # pi05
        cfg = PI05Config.from_pretrained("lerobot/pi05_base")
        cfg.input_features = input_features
        cfg.output_features = output_features
        cfg.n_obs_steps = 1
        cfg.chunk_size = chunk_size
        cfg.n_action_steps = args.exec_steps
        cfg.num_inference_steps = 5
        cfg.train_expert_only = True
        cfg.dtype = torch.bfloat16
        cfg.device = "cuda"
        policy = PI05Policy.from_pretrained("lerobot/pi05_base", config=cfg).to(device)
        lr = 1e-4

    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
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
        batch = prepare_batch(raw_batch, meta.stats, device, args.policy, tokenizer=tokenizer)
        optimizer.zero_grad()
        loss, _ = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0:
            print(f"[ALOHA {args.policy}] Step {step}/{args.steps} ({time.time()-t0:.1f}s) | loss={loss.item():.4f}", flush=True)

    static_res = eval_static(policy, val_loader, meta.stats, device, args.policy, tokenizer=tokenizer)
    rollout_res = eval_closed_loop_aloha(
        policy, meta.stats, device, args.policy, tokenizer=tokenizer, n_episodes=15, exec_steps=args.exec_steps, save_gif=args.save_gif
    )
    out = {"policy": args.policy, "steps": args.steps, "static": static_res, "closed_loop_aloha": rollout_res}
    print(f"[ALOHA {args.policy}] FINAL: {json.dumps(out)}", flush=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
