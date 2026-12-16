"""
PushT 5000-step Training + Closed-Loop gym_pusht Rollout + Best-of-8 Multimodal Eval (A40).
"""
import argparse
import json
import os
import time
from pathlib import Path

import gymnasium as gym
import gym_pusht  # noqa: F401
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
    img = raw_batch["observation.image"].to(device=device, dtype=torch.float32)
    if img.max() > 1.5:
        img = img / 255.0

    state_raw = raw_batch["observation.state"].to(device=device, dtype=torch.float32)
    act_raw = raw_batch["action"].to(device=device, dtype=torch.float32)

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    state = normalize(state_raw, s_mean, s_std)
    actions = normalize(act_raw, a_mean, a_std)

    B = img.shape[0]
    prompts = ["Push the T-shaped block onto the green target."] * B
    tok = tokenizer(prompts, return_tensors="pt", padding="max_length", max_length=24, truncation=True)

    batch = {
        "observation.image": img,
        "observation.state": state,
        "observation.language.tokens": tok["input_ids"].to(device),
        "observation.language.attention_mask": tok["attention_mask"].to(device=device, dtype=torch.bool),
        "action": actions,
    }
    if "action_is_pad" in raw_batch:
        batch["action_is_pad"] = raw_batch["action_is_pad"].to(device)
    return batch


def eval_static_and_best_of_k(policy, val_loader, tokenizer, stats, device, k_samples: int = 8):
    policy.eval()
    res = {}
    for n_steps in (2, 5, 10):
        policy.config.num_steps = n_steps
        mean_mses, best_mses, d2_list = [], [], []
        with torch.no_grad():
            for raw_batch in val_loader:
                batch = prepare_batch(raw_batch, tokenizer, stats, device)
                gt = batch["action"]
                preds = []
                for _ in range(k_samples):
                    p = policy.predict_action_chunk(batch)
                    preds.append(p)
                preds_t = torch.stack(preds, dim=0)  # (K, B, H, 2)
                per_sample_mse = (preds_t - gt.unsqueeze(0)).pow(2).mean(dim=(2, 3))  # (K, B)
                mean_mses.append(per_sample_mse.mean().item())
                best_mses.append(per_sample_mse.min(dim=0).values.mean().item())
                accel = preds_t[0, :, 2:, :] - 2.0 * preds_t[0, :, 1:-1, :] + preds_t[0, :, :-2, :]
                d2_list.append(accel.pow(2).mean().item())
        res[str(n_steps)] = {
            "mean_mse": sum(mean_mses) / len(mean_mses),
            "best_of_8_mse": sum(best_mses) / len(best_mses),
            "d2": sum(d2_list) / len(d2_list),
        }
    policy.train()
    return res


def eval_closed_loop_pusht(policy, tokenizer, stats, device, n_episodes: int = 20, max_steps: int = 300, exec_steps: int = 8):
    policy.eval()
    policy.config.num_steps = 5

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    tok = tokenizer(
        ["Push the T-shaped block onto the green target."],
        return_tensors="pt",
        padding="max_length",
        max_length=24,
        truncation=True,
    )
    lang_tokens = tok["input_ids"].to(device)
    lang_mask = tok["attention_mask"].to(device=device, dtype=torch.bool)

    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    max_rewards = []
    successes = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=1000 + ep)
        ep_max_r = 0.0
        t = 0
        done = False
        while t < max_steps and not done:
            img = torch.from_numpy(obs["pixels"]).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
            state_raw = torch.from_numpy(obs["agent_pos"]).unsqueeze(0).to(device=device, dtype=torch.float32)
            state = normalize(state_raw, s_mean, s_std)
            batch = {
                "observation.image": img,
                "observation.state": state,
                "observation.language.tokens": lang_tokens,
                "observation.language.attention_mask": lang_mask,
            }
            with torch.no_grad():
                chunk_norm = policy.predict_action_chunk(batch)  # (1, H, 2)
                chunk = unnormalize(chunk_norm, a_mean, a_std)[0].cpu().numpy()

            for k in range(exec_steps):
                if t >= max_steps or done:
                    break
                act = np.clip(chunk[k], 0.0, 512.0)
                obs, reward, terminated, truncated, info = env.step(act)
                ep_max_r = max(ep_max_r, float(reward))
                done = terminated or truncated
                t += 1
        max_rewards.append(ep_max_r)
        successes.append(1.0 if ep_max_r >= 0.95 else 0.0)

    env.close()
    policy.train()
    return {
        "mean_max_reward": sum(max_rewards) / len(max_rewards),
        "success_rate": sum(successes) / len(successes),
        "n_episodes": n_episodes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "vtv"], required=True)
    parser.add_argument("--sigma_v", type=float, default=0.0)
    parser.add_argument("--v_dropout", type=float, default=0.0)
    parser.add_argument("--pred_type", choices=["delta", "x1"], default="delta")
    parser.add_argument("--bridge_mode", choices=["vtv", "hermite_gp", "vtv_stochastic"], default="vtv")
    parser.add_argument("--stoch_sigma", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)

    chunk_size = 16
    meta = LeRobotDatasetMetadata("lerobot/pusht")
    delta_timestamps = {"action": [i / meta.fps for i in range(chunk_size)]}
    dataset = LeRobotDataset("lerobot/pusht", delta_timestamps=delta_timestamps)
    n_total = len(dataset)
    n_train = int(n_total * 0.85)

    nw = 0 if os.name == "nt" else 4
    train_loader = DataLoader(
        Subset(dataset, list(range(0, n_train))),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=nw,
        pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(dataset, list(range(n_train, min(n_total, n_train + 256)))),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0 if os.name == "nt" else 2,
    )

    use_vtv = args.mode == "vtv"
    cfg = SmolVLAConfig(
        use_vtv_fm=use_vtv,
        vtv_sigma_v=args.sigma_v,
        vtv_lambda=0.0,
        vtv_gp_lengthscale=3.0 if (use_vtv and args.sigma_v > 0.0) else 0.0,
        vtv_v_dropout=args.v_dropout,
        vtv_pred_type=args.pred_type,
        vtv_bridge_mode=args.bridge_mode,
        vtv_stoch_sigma=args.stoch_sigma,
        load_vlm_weights=True,
        train_expert_only=True,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        max_action_dim=8,
        max_state_dim=8,
        num_steps=10,
        device="cuda",
        input_features={
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
        },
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
            print(f"[{args.mode} sv={args.sigma_v}] Step {step}/{args.steps} ({time.time()-t0:.1f}s) | loss={loss.item():.4f}", flush=True)

    static_res = eval_static_and_best_of_k(policy, val_loader, tokenizer, meta.stats, device, k_samples=8)
    rollout_res = eval_closed_loop_pusht(policy, tokenizer, meta.stats, device, n_episodes=20)
    out = {
        "mode": args.mode,
        "sigma_v": args.sigma_v,
        "steps": args.steps,
        "static_and_best8": static_res,
        "closed_loop_pusht": rollout_res,
    }
    print(f"[{args.mode} sv={args.sigma_v}] FINAL: {json.dumps(out)}", flush=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
