"""
Faithful SmolVLA adaptations of FlowMP (arXiv:2503.06135) and Legato (RSS, arXiv:2602.12978)
on ALOHA Sim (lerobot/aloha_sim_transfer_cube_human), using the exact same 3,000-step + 15-episode
MuJoCo closed-loop evaluation protocol as gulf_aloha_rollout.py.
"""
import argparse
import json
import math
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
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks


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


def forward_v_pred(policy: SmolVLAPolicy, batch: dict, x_t: torch.Tensor, time_t: torch.Tensor) -> torch.Tensor:
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch["observation.language.tokens"]
    lang_masks = batch["observation.language.attention_mask"]

    m = policy.model
    prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    suffix_embs, suffix_pad_masks, suffix_att_masks = m.embed_suffix(x_t, time_t)
    pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
    att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
    att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
    position_ids = torch.cumsum(pad_masks, dim=1) - 1
    (_, suffix_out), _ = m.vlm_with_expert.forward(
        attention_mask=att_2d_masks,
        position_ids=position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, suffix_embs],
        use_cache=False,
    )
    suffix_out = suffix_out[:, -policy.config.chunk_size :].to(dtype=torch.float32)
    return m.action_out_proj(suffix_out)


def compute_flowmp_loss(policy: SmolVLAPolicy, batch: dict) -> torch.Tensor:
    actions = policy.prepare_action(batch)  # (B, H, max_action_dim)
    B, H, D = actions.shape
    noise = policy.model.sample_noise(actions.shape, actions.device)
    time_t = policy.model.sample_time(B, actions.device)
    t_view = time_t[:, None, None]

    # FlowConvention.NOISE_AT_ONE: x_t = (1 - t) * actions + t * noise, u_t = noise - actions
    x_t = (1.0 - t_view) * actions + t_view * noise
    u_t = noise - actions

    v_pred = forward_v_pred(policy, batch, x_t, time_t)
    fm_loss = F.mse_loss(v_pred, u_t)

    # FlowMP 1st & 2nd order physical trajectory derivative consistency on predicted x1_hat = x_t - t * v_pred
    x1_hat = x_t - t_view * v_pred
    d1_hat = x1_hat[:, 1:, :14] - x1_hat[:, :-1, :14]
    d1_gt = actions[:, 1:, :14] - actions[:, :-1, :14]
    d2_hat = x1_hat[:, 2:, :14] - 2.0 * x1_hat[:, 1:-1, :14] + x1_hat[:, :-2, :14]
    d2_gt = actions[:, 2:, :14] - 2.0 * actions[:, 1:-1, :14] + actions[:, :-2, :14]
    return fm_loss + 0.5 * F.mse_loss(d1_hat, d1_gt) + 0.5 * F.mse_loss(d2_hat, d2_gt)


def make_legato_mask(B: int, H: int, device: torch.device, prefix_len: torch.Tensor | None = None) -> torch.Tensor:
    """Per-horizon continuation schedule m_h in [0, 1]: 0 on known prefix, cosine ramp to 1."""
    if prefix_len is None:
        # 30% fresh start (k=0), 70% random prefix k in [5, 25]
        k = torch.randint(5, 26, (B,), device=device)
        fresh = torch.rand(B, device=device) < 0.3
        k = torch.where(fresh, torch.zeros_like(k), k)
    else:
        k = prefix_len.to(device)
    h_idx = torch.arange(H, device=device, dtype=torch.float32).unsqueeze(0)  # (1, H)
    k_f = k.float().unsqueeze(1).clamp_min(1.0)
    # Cosine ramp from 0 at h=0 to 1 at h>=k (when k==0, mask is identically 1)
    ratio = (h_idx / k_f).clamp(0.0, 1.0)
    ramp = 0.5 * (1.0 - torch.cos(math.pi * ratio))
    m = torch.where((k == 0).unsqueeze(1), torch.ones_like(ramp), ramp)
    return m.unsqueeze(-1)  # (B, H, 1)


def compute_legato_loss(policy: SmolVLAPolicy, batch: dict) -> torch.Tensor:
    actions = policy.prepare_action(batch)
    B, H, _ = actions.shape
    noise = policy.model.sample_noise(actions.shape, actions.device)
    time_t = policy.model.sample_time(B, actions.device)
    m_h = make_legato_mask(B, H, actions.device)  # (B, H, 1)
    t_eff = time_t[:, None, None] * m_h  # (B, H, 1)

    x_t = (1.0 - t_eff) * actions + t_eff * noise
    u_t = (noise - actions) * m_h
    v_pred = forward_v_pred(policy, batch, x_t, time_t)
    return F.mse_loss(v_pred, u_t)


@torch.no_grad()
def sample_legato_chunk(policy: SmolVLAPolicy, batch: dict, prev_leftover: torch.Tensor | None) -> torch.Tensor:
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch["observation.language.tokens"]
    lang_masks = batch["observation.language.attention_mask"]
    m = policy.model
    bsize = state.shape[0]
    device = state.device

    prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    _, past_key_values = m.vlm_with_expert.forward(
        attention_mask=prefix_att_2d_masks,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=policy.config.use_cache,
    )

    H = policy.config.chunk_size
    D = policy.config.max_action_dim
    x = m.sample_noise((bsize, H, D), device)
    if prev_leftover is not None:
        L = min(prev_leftover.shape[1], H)
        k_tensor = torch.full((bsize,), L, device=device, dtype=torch.long)
        m_h = make_legato_mask(bsize, H, device, prefix_len=k_tensor)
        x_pref = torch.zeros_like(x)
        x_pref[:, :L, : prev_leftover.shape[2]] = prev_leftover[:, :L, :]
        x = (1.0 - m_h) * x_pref + m_h * x

    num_steps = policy.config.num_steps
    dt = -1.0 / num_steps
    for step in range(num_steps):
        t_val = 1.0 + step * dt
        timestep = torch.full((bsize,), t_val, device=device, dtype=torch.float32)
        v_pred = m.denoise_step(
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=past_key_values,
            x_t=x,
            timestep=timestep,
        )
        x = x + dt * v_pred
    return x[:, :, :14]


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
                pred = policy.predict_action_chunk(batch)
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
    policy, method: str, tokenizer, stats, device, n_episodes: int = 15, max_steps: int = 400, exec_steps: int = 25, save_gif: str | None = None
):
    policy.eval()
    policy.config.num_steps = 5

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
                if method == "legato":
                    chunk_norm = sample_legato_chunk(policy, batch, prev_leftover)
                    prev_leftover = chunk_norm[:, exec_steps:, :].detach()
                else:
                    chunk_norm = policy.predict_action_chunk(batch)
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
    parser.add_argument("--method", choices=["flowmp", "legato"], required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--save_gif", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)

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

    cfg = SmolVLAConfig(
        use_vtv_fm=False,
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
        loss = compute_flowmp_loss(policy, batch) if args.method == "flowmp" else compute_legato_loss(policy, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0:
            print(f"[ALOHA {args.method}] Step {step}/{args.steps} ({time.time()-t0:.1f}s) | loss={loss.item():.4f}", flush=True)

    static_res = eval_static(policy, val_loader, tokenizer, meta.stats, device)
    rollout_res = eval_closed_loop_aloha(
        policy, args.method, tokenizer, meta.stats, device, n_episodes=15, exec_steps=25, save_gif=args.save_gif
    )
    out = {"method": args.method, "steps": args.steps, "static": static_res, "closed_loop_aloha": rollout_res}
    print(f"[ALOHA {args.method}] FINAL: {json.dumps(out)}", flush=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
