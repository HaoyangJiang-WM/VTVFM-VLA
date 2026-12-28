#!/usr/bin/env python3
"""
Cross-Model Generalization (Track 1):
Plugs MinimalVTVFM (2nd-order drop-in) into PI05 (lerobot/pi05_base) on ALOHA Sim 14-DoF 50Hz.
Compares 1st-order PI05 Baseline vs. 2nd-order PI05 + MinimalVTVFM (same pretrained base, same steps & LR).
"""
import argparse
import json
import os
import sys
import time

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
from transformers import AutoTokenizer

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, make_att_2d_masks

from minimal_vtv_fm import MinimalVTVFM, VelocityInjectLinear
from chunk_guide import ChunkProximalGuide


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std.clamp_min(1e-6)


def unnormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x * std + mean


def prepare_pi05_batch(raw_batch, tokenizer, stats, device, max_action_dim=32):
    img = raw_batch["observation.images.top"].to(device=device, dtype=torch.float32)
    if img.max() > 1.5:
        img = img / 255.0
    img = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False)
    img = img * 2.0 - 1.0  # [-1, 1] for PaliGemma SigLIP

    state_raw = raw_batch["observation.state"].to(device=device, dtype=torch.float32)
    act_raw = raw_batch["action"].to(device=device, dtype=torch.float32)

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    state = normalize(state_raw, s_mean, s_std)
    actions = normalize(act_raw, a_mean, a_std)

    B, H, D = actions.shape
    if D < max_action_dim:
        pad = torch.zeros((B, H, max_action_dim - D), device=device, dtype=actions.dtype)
        actions = torch.cat([actions, pad], dim=-1)
    if state.shape[-1] < max_action_dim:
        spad = torch.zeros((B, max_action_dim - state.shape[-1]), device=device, dtype=state.dtype)
        state = torch.cat([state, spad], dim=-1)

    prompts = ["Task: Transfer the red cube from the right arm to the left arm.\nAction: "] * B
    if tokenizer is not None:
        tok = tokenizer(prompts, return_tensors="pt", padding="max_length", max_length=48, truncation=True)
        tokens = tok["input_ids"].to(device)
        masks = tok["attention_mask"].to(device=device, dtype=torch.bool)
    else:
        tokens = torch.full((B, 16), 2, dtype=torch.long, device=device)
        masks = torch.ones((B, 16), dtype=torch.bool, device=device)

    return {
        "images": [img],
        "img_masks": [torch.ones(B, dtype=torch.bool, device=device)],
        "tokens": tokens,
        "masks": masks,
        "states": state,
        "actions": actions,
        "action_is_pad": raw_batch.get("action_is_pad", torch.zeros((B, H), dtype=torch.bool)).to(device),
    }


def pi05_denoise_with_cache(pi05_model, prefix_pad_masks, past_key_values, x_in, model_time):
    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = pi05_model.embed_suffix(x_in, model_time)
    if (
        pi05_model.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
        == torch.bfloat16
    ):
        suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
    suffix_len = suffix_pad_masks.shape[1]
    batch_size = prefix_pad_masks.shape[0]
    prefix_len = prefix_pad_masks.shape[1]
    prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
    suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
    full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
    full_att_2d_masks_4d = pi05_model._prepare_attention_masks_4d(full_att_2d_masks)
    pi05_model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
    outputs_embeds, _ = pi05_model.paligemma_with_expert.forward(
        attention_mask=full_att_2d_masks_4d,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=[None, suffix_embs],
        use_cache=False,
        adarms_cond=[None, adarms_cond],
    )
    if hasattr(past_key_values, "crop") and hasattr(past_key_values, "get_seq_length"):
        extra = past_key_values.get_seq_length() - prefix_len
        if extra > 0:
            past_key_values.crop(-extra)
    suffix_out = outputs_embeds[1][:, -pi05_model.config.chunk_size :].to(dtype=torch.float32)
    return pi05_model.action_out_proj(suffix_out)


@torch.no_grad()
def eval_pi05_aloha(policy, vtv: MinimalVTVFM | None, tokenizer, stats, device, mode: str, n_episodes: int = 15, num_steps: int = 5):
    policy.eval()
    pi05_model = policy.model
    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    if tokenizer is not None:
        tok = tokenizer(
            ["Task: Transfer the red cube from the right arm to the left arm.\nAction: "],
            return_tensors="pt",
            padding="max_length",
            max_length=48,
            truncation=True,
        )
        tokens = tok["input_ids"].to(device)
        masks = tok["attention_mask"].to(device=device, dtype=torch.bool)
    else:
        tokens = torch.full((1, 16), 2, dtype=torch.long, device=device)
        masks = torch.ones((1, 16), dtype=torch.bool, device=device)

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
    arm_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    max_rewards, successes, all_d2 = [], [], []
    exec_steps = 25
    max_steps = 400
    guide = (
        ChunkProximalGuide(horizon=50, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6, 13), blend=0.5)
        if mode == "chunk_guide"
        else None
    )

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=2000 + ep)
        ep_max_r = 0.0
        t = 0
        done = False
        exec_arms = []
        prev_tail = None
        while t < max_steps and not done:
            frame_np = obs["pixels"]["top"]
            img = torch.from_numpy(frame_np).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
            img = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False) * 2.0 - 1.0
            state_raw = torch.from_numpy(obs["agent_pos"]).unsqueeze(0).to(device=device, dtype=torch.float32)
            state = normalize(state_raw, s_mean, s_std)

            prefix_embs, prefix_pad_masks, prefix_att_masks = pi05_model.embed_prefix(
                [img], [torch.ones(1, dtype=torch.bool, device=device)], tokens, masks, None, None
            )
            if (
                pi05_model.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
                == torch.bfloat16
            ):
                prefix_embs = prefix_embs.to(dtype=torch.bfloat16)
            prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_4d = pi05_model._prepare_attention_masks_4d(prefix_att_2d)
            pi05_model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
            _, past_kv = pi05_model.paligemma_with_expert.forward(
                attention_mask=prefix_4d,
                position_ids=prefix_pos,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )

            gen = torch.Generator(device="cpu").manual_seed(2000 + ep + t)
            x = torch.randn((1, pi05_model.config.chunk_size, 32), generator=gen, dtype=torch.float32).to(device)
            dt = 1.0 / float(num_steps)
            if mode in ("baseline", "chunk_guide"):
                for k in range(num_steps):
                    t_cur = 1.0 - k * dt
                    ts = torch.tensor([t_cur], device=device, dtype=torch.float32)
                    u_pred = pi05_denoise_with_cache(pi05_model, prefix_pad_masks, past_kv, x, ts)
                    if guide is not None and t_cur > 1e-4:
                        x1_hat = x[:, :, :14] - t_cur * u_pred[:, :, :14]
                        x1_g = guide.guide_x1(x1_hat, prev_tail=prev_tail)
                        u_pred = u_pred.clone()
                        u_pred[:, :, :14] = (x[:, :, :14] - x1_g) / t_cur
                    x = x - dt * u_pred
                if guide is not None and x.shape[1] > exec_steps:
                    rem = x[:, exec_steps:, :14]
                    pad_len = x.shape[1] - rem.shape[1]
                    prev_tail = torch.cat([rem, rem[:, -1:, :].expand(-1, pad_len, -1)], dim=1)
            else:
                v = vtv.sample_v0(x.shape, device, dtype=torch.float32)
                for k in range(num_steps):
                    t_cur = k * dt
                    ts = torch.tensor([1.0 - t_cur], device=device, dtype=torch.float32)
                    xv = torch.cat([x, v], dim=-1)
                    u_pred = pi05_denoise_with_cache(pi05_model, prefix_pad_masks, past_kv, xv, ts)
                    x, v = vtv.step_reanchor(x, v, u_pred, t_cur, dt, is_last=(k == num_steps - 1))

            chunk = unnormalize(x[:, :, :14], a_mean, a_std)[0].cpu().numpy()
            for k in range(exec_steps):
                if t >= max_steps or done:
                    break
                exec_arms.append(chunk[k, arm_idx].copy())
                obs, reward, terminated, truncated, _ = env.step(chunk[k])
                ep_max_r = max(ep_max_r, float(reward))
                done = terminated or truncated
                t += 1

        max_rewards.append(ep_max_r)
        successes.append(1.0 if ep_max_r >= 4.0 else 0.0)
        if len(exec_arms) >= 4:
            arr = np.asarray(exec_arms)
            all_d2.append(float(np.mean(np.diff(arr, n=2, axis=0) ** 2)))
        print(f"  [PI05 {mode} N={num_steps}] ep={ep+1}/{n_episodes} max_r={ep_max_r:.1f}", flush=True)

    env.close()
    return {
        "N": num_steps,
        "success_rate": float(np.mean(successes)),
        "successes": int(sum(successes)),
        "episodes": n_episodes,
        "mean_max_reward": float(np.mean(max_rewards)),
        "arm_d2": float(np.mean(all_d2)) if all_d2 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "chunk_guide", "scheme_b"], required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--n_episodes", type=int, default=15)
    parser.add_argument("--eval_n", type=str, default="2,5")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--save_ckpt", type=str, default="")
    parser.add_argument("--load_ckpt", type=str, default="")
    parser.add_argument("--init_ckpt", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    meta = LeRobotDatasetMetadata("lerobot/aloha_sim_transfer_cube_human")
    chunk_size = 50
    delta_ts = {"action": [i / meta.fps for i in range(chunk_size)]}
    dataset = LeRobotDataset("lerobot/aloha_sim_transfer_cube_human", delta_timestamps=delta_ts)
    n_train = int(len(dataset) * 0.85)
    train_loader = DataLoader(
        Subset(dataset, list(range(0, n_train))),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
    )

    policy = PI05Policy.from_pretrained("lerobot/pi05_base").to(device)
    try:
        tokenizer = AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")
    except Exception:
        tokenizer = None
        print("Using fixed task token IDs (gated paligemma tokenizer unavailable).", flush=True)

    # Freeze PaliGemma VLM; train Action Expert + action projections
    for p in policy.model.paligemma_with_expert.paligemma.parameters():
        p.requires_grad_(False)

    vtv = None
    if args.mode == "scheme_b":
        vtv = MinimalVTVFM(
            horizon=chunk_size,
            first_order_dims=(6, 13),
            sigma_v=0.5,
            lam=2.0,
            stoch_sigma=0.7,
            gp_lengthscale=5.0,
        )
        policy.model.action_in_proj = VelocityInjectLinear(policy.model.action_in_proj, action_dim=32)

    trainable_names = {n for n, p in policy.named_parameters() if p.requires_grad}
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)

    losses = []
    pi05_model = policy.model

    if args.load_ckpt and os.path.exists(args.load_ckpt):
        ckpt = torch.load(args.load_ckpt, map_location=device, weights_only=True)
        missing, unexpected = policy.load_state_dict(ckpt, strict=False)
        print(f"Loaded checkpoint from {args.load_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    else:
        if args.init_ckpt and os.path.exists(args.init_ckpt):
            ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=True)
            policy.load_state_dict(ckpt, strict=False)
            print(f"Initialized weights from {args.init_ckpt} for continued training", flush=True)
        data_iter = iter(train_loader)
        t0 = time.time()
        policy.train()

        print(f"Starting PI05-ALOHA training: mode={args.mode}, steps={args.steps}, bs={args.batch_size}x{args.grad_accum}, trainable={sum(p.numel() for p in trainable)/1e6:.1f}M", flush=True)
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.grad_accum):
                try:
                    raw = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    raw = next(data_iter)

                b = prepare_pi05_batch(raw, tokenizer, meta.stats, device, max_action_dim=32)
                actions = b["actions"]
                B = actions.shape[0]
                noise = torch.randn_like(actions)

                if args.mode == "baseline":
                    t_b = torch.rand((B,), device=device, dtype=torch.float32) * 0.998 + 0.001
                    t_view = t_b.view(B, 1, 1)
                    x_t = t_view * noise + (1.0 - t_view) * actions
                    u_target = noise - actions
                    model_time = t_b
                    x_in = x_t
                else:
                    t_b = torch.rand((B,), device=device, dtype=torch.float32) * 0.998 + 0.001
                    x_t, v_t, model_time = vtv.make_train_inputs(noise, actions, t_b)
                    x_in = torch.cat([x_t, v_t], dim=-1)

                prefix_embs, prefix_pad_masks, prefix_att_masks = pi05_model.embed_prefix(
                    b["images"], b["img_masks"], b["tokens"], b["masks"], None, None
                )
                suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = pi05_model.embed_suffix(x_in, model_time)
                if (
                    pi05_model.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
                    == torch.bfloat16
                ):
                    suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
                    prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

                pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
                att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
                att_2d = make_att_2d_masks(pad_masks, att_masks)
                pos_ids = torch.cumsum(pad_masks, dim=1) - 1
                att_4d = pi05_model._prepare_attention_masks_4d(att_2d)

                def fwd(pe, se, a4, pid, ac):
                    (_, so), _ = pi05_model.paligemma_with_expert.forward(
                        attention_mask=a4, position_ids=pid, past_key_values=None,
                        inputs_embeds=[pe, se], use_cache=False, adarms_cond=[None, ac]
                    )
                    return so

                suffix_out = pi05_model._apply_checkpoint(fwd, prefix_embs, suffix_embs, att_4d, pos_ids, adarms_cond)
                suffix_out = suffix_out[:, -chunk_size :].to(dtype=torch.float32)
                pred_u = pi05_model.action_out_proj(suffix_out)

                valid = (~b["action_is_pad"]).float().unsqueeze(-1)
                if args.mode == "baseline":
                    loss = (((pred_u[:, :, :14] - u_target[:, :, :14]) ** 2) * valid).sum() / valid.sum().clamp_min(1.0) / 14.0 / args.grad_accum
                else:
                    x1_hat = x_t.float() - (1.0 - t_b.view(B, 1, 1)) * pred_u.float()
                    loss = (((x1_hat[:, :, :14] - actions[:, :, :14].float()) ** 2) * valid).sum() / valid.sum().clamp_min(1.0) / 14.0 / args.grad_accum

                loss.backward()
                step_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(step_loss)
            if step % 100 == 0 or step == 1:
                print(f"[PI05 {args.mode}] Step {step}/{args.steps} ({time.time()-t0:.1f}s) | loss={np.mean(losses[-20:]):.4f}", flush=True)

        if args.save_ckpt:
            os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
            state = {k: v.detach().cpu() for k, v in policy.state_dict().items() if k in trainable_names}
            torch.save(state, args.save_ckpt)
            print(f"Saved trainable checkpoint to {args.save_ckpt}", flush=True)

    results = {"model": "pi05_base", "mode": args.mode, "steps": args.steps, "final_loss": float(np.mean(losses[-50:])) if losses else 0.0, "evals": []}
    for n_steps in [int(x) for x in args.eval_n.split(",")]:
        res = eval_pi05_aloha(policy, vtv, tokenizer, meta.stats, device, args.mode, n_episodes=args.n_episodes, num_steps=n_steps)
        results["evals"].append(res)
        print(f"=== PI05 SUMMARY mode={args.mode} N={n_steps}: SR={res['success_rate']*100:.1f}% ({res['successes']}/{res['episodes']}), reward={res['mean_max_reward']:.3f}, arm_d2={res['arm_d2']:.6f} ===", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
