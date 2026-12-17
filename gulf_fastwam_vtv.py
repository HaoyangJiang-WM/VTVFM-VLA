"""
FastWAM (Wan2.2-TI2V-5B World-Action Model) 1st-Order Baseline vs 2nd-Order VTV-FM (Scheme B + Bolza lam=2.0)
on LIBERO-Spatial (HuggingFaceVLA/libero).
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.transform_utils import quat2axisangle

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.fastwam.configuration_fastwam import FastWAMConfig
from lerobot.policies.fastwam.modeling_fastwam import FastWAMPolicy, _batch_to_infer_kwargs
from lerobot.policies.smolvla.vtv_fm_bridge import SpatioTemporalVariationalBridge


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std.clamp_min(1e-6)


def unnormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x * std + mean


def prepare_batch(raw_batch, tasks_list, stats, device):
    img1 = raw_batch["observation.images.image"].to(device=device, dtype=torch.float32)
    img2 = raw_batch["observation.images.image2"].to(device=device, dtype=torch.float32)
    if img1.max() > 1.5:
        img1 = img1 / 255.0
    if img2.max() > 1.5:
        img2 = img2 / 255.0
    img1 = F.interpolate(img1, size=(224, 224), mode="bilinear", align_corners=False)
    img2 = F.interpolate(img2, size=(224, 224), mode="bilinear", align_corners=False)

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    state = normalize(raw_batch["observation.state"].to(device=device, dtype=torch.float32), s_mean, s_std)
    actions = normalize(raw_batch["action"].to(device=device, dtype=torch.float32), a_mean, a_std)

    t_idx = raw_batch["task_index"].tolist()
    prompts = [tasks_list[i] for i in t_idx]

    batch = {
        "observation.images.image": img1,
        "observation.images.image2": img2,
        "observation.state": state,
        "action": actions,
        "task": prompts,
    }
    if "action_is_pad" in raw_batch:
        batch["action_is_pad"] = raw_batch["action_is_pad"].to(device)
    return batch


def attach_vtv_to_fastwam(policy: FastWAMPolicy, lam: float = 2.0, stoch_sigma: float = 0.35):
    ae = policy.model.action_expert
    ae.v_encoder = nn.Linear(ae.action_dim, ae.hidden_dim, bias=False).to(
        device=ae.action_encoder.weight.device, dtype=ae.action_encoder.weight.dtype
    )
    nn.init.zeros_(ae.v_encoder.weight)
    ae._v_t = None

    orig_pre_dit = ae.pre_dit

    def hooked_pre_dit(action_tokens, timestep, context, context_mask=None):
        out = orig_pre_dit(action_tokens=action_tokens, timestep=timestep, context=context, context_mask=context_mask)
        if ae._v_t is not None:
            v_in = ae._v_t.to(device=out["tokens"].device, dtype=ae.v_encoder.weight.dtype)
            out["tokens"] = out["tokens"] + ae.v_encoder(v_in)
        return out

    ae.pre_dit = hooked_pre_dit
    bridge = SpatioTemporalVariationalBridge(horizon=32, sigma_v=0.25, gp_lengthscale=2.0, alpha=0.0, gamma=0.0, lam=lam)
    return bridge


def vtv_fastwam_loss(policy: FastWAMPolicy, bridge: SpatioTemporalVariationalBridge, batch: dict, stoch_sigma: float = 0.35):
    sample = policy._batch_to_training_sample(batch)
    inputs = policy.model.build_inputs(sample, tiled=False)
    action = inputs["action"]  # (B, H, 7)
    B, H, D = action.shape
    device = action.device

    noise = torch.randn_like(action)
    v0 = bridge.sample_v0(action.shape, device, dtype=action.dtype)
    t = torch.rand(B, device=device, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
    x_t, v_t, _ = bridge.interpolate(noise, v0, action, t)

    # Scheme B: interior Brownian-bridge velocity diffusion
    t_view = t.view(B, 1, 1)
    eps_gp = bridge.sample_v0(action.shape, device, dtype=action.dtype) / 0.25
    v_t = v_t + stoch_sigma * torch.sqrt((t_view * (1.0 - t_view)).clamp_min(0.0)) * eps_gp

    # Hybrid product manifold: keep gripper dim (6) on 1st-order straight-line FM
    x_t[:, :, 6] = (1.0 - t_view[:, :, 0]) * noise[:, :, 6] + t_view[:, :, 0] * action[:, :, 6]
    v_t[:, :, 6] = 0.0

    # Dummy video targets since lambda_video == 0
    timestep_video = torch.zeros(B, device=device, dtype=inputs["input_latents"].dtype)
    targets = {
        "latents": inputs["input_latents"],
        "noisy_action": x_t.to(dtype=action.dtype),
        "timestep_video": timestep_video,
        "timestep_action": (t * 1000.0).to(dtype=action.dtype),
    }
    policy.model.action_expert._v_t = v_t
    _, pred_x1 = policy.model._run_training_mot(inputs=inputs, targets=targets)
    policy.model.action_expert._v_t = None
    return F.mse_loss(pred_x1.float(), action.float())


@torch.no_grad()
def vtv_fastwam_predict(policy: FastWAMPolicy, bridge: SpatioTemporalVariationalBridge, batch: dict, lam: float = 2.0, num_steps: int = 5):
    m = policy.model
    infer_kwargs = _batch_to_infer_kwargs(batch=batch, config=policy.config)
    input_image = infer_kwargs["input_image"]
    height, width = input_image.shape[-2], input_image.shape[-1]
    input_image, _, _ = m._normalize_infer_input_image(input_image)
    proprio = m._normalize_infer_proprio(infer_kwargs.get("proprio"))
    context, context_mask = m._prepare_infer_context(
        infer_kwargs.get("prompt"), infer_kwargs.get("context"), infer_kwargs.get("context_mask"), proprio
    )
    input_image = input_image.to(device=m.device, dtype=m.torch_dtype)
    first_frame_latents = m._encode_input_image_latents_tensor(input_image=input_image, tiled=False)
    fuse_flag = bool(getattr(m.video_expert, "fuse_vae_embedding_in_latents", False))
    timestep_video = torch.zeros((1,), dtype=first_frame_latents.dtype, device=m.device)
    video_pre = m.video_expert.pre_dit(
        x=first_frame_latents,
        timestep=timestep_video,
        context=context,
        context_mask=context_mask,
        action=None,
        fuse_vae_embedding_in_latents=fuse_flag,
    )
    video_seq_len = int(video_pre["tokens"].shape[1])
    attention_mask = m._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=32,
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=video_pre["tokens"].device,
    )
    video_kv_cache = m.mot.prefill_video_cache(
        video_tokens=video_pre["tokens"],
        video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"],
        video_context_payload={"context": video_pre["context"], "mask": video_pre["context_mask"]},
        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
    )
    action_kv = m.mot.prepare_action_kv_context(video_kv_cache, video_pre["freqs"])

    device = first_frame_latents.device
    x = torch.randn((1, 32, 7), device=device, dtype=torch.float32)
    v = bridge.sample_v0(x.shape, device, dtype=torch.float32)
    v[:, :, 6] = 0.0

    dt = 1.0 / num_steps
    for step in range(num_steps):
        t_val = step * dt
        tau = max(1e-5, 1.0 - t_val)
        r = min(1.0, dt / tau)
        ts = torch.full((1,), t_val * 1000.0, device=device, dtype=m.torch_dtype)
        m.action_expert._v_t = v
        x1_hat = m._predict_action_noise_with_cache(
            latents_action=x.to(dtype=m.torch_dtype),
            timestep_action=ts,
            context=context,
            context_mask=context_mask,
            video_kv_cache=action_kv,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
        ).float()
        m.action_expert._v_t = None

        delta_rem = x1_hat - x - v * tau
        lam_t = lam * tau
        denom = 4.0 + lam_t
        a0_t = (6.0 * (2.0 + lam_t) * delta_rem + 2.0 * lam_t * (v * tau)) / denom
        a1_t = (-6.0 * lam_t * delta_rem - 4.0 * lam_t * (v * tau)) / denom
        dv = (a0_t * (r - 0.5 * r**2) + a1_t * (0.5 * r**2)) / tau
        dx = v * dt + a0_t * (0.5 * r**2 - (1.0 / 6.0) * r**3) + a1_t * ((1.0 / 6.0) * r**3)

        x_grip = x[:, :, 6] + r * (x1_hat[:, :, 6] - x[:, :, 6])
        v = v + dv
        x = x + dx
        v[:, :, 6] = 0.0
        x[:, :, 6] = x_grip

    return x


def eval_closed_loop_libero(policy, bridge, mode: str, stats, device, n_trials_per_task: int = 2, max_steps: int = 220, exec_steps: int = 8):
    policy.eval()
    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    ts = benchmark.get_benchmark_dict()["libero_spatial"]()
    successes = []
    for task_id in range(ts.n_tasks):
        task = ts.get_task(task_id)
        init_states = ts.get_task_init_states(task_id)
        env = OffScreenRenderEnv(
            bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
            camera_heights=224,
            camera_widths=224,
        )
        for trial in range(n_trials_per_task):
            env.seed(trial)
            env.reset()
            obs = env.set_init_state(init_states[trial % len(init_states)])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            t, ep_succ = 0, False
            while t < max_steps and not ep_succ:
                img1 = torch.from_numpy(obs["agentview_image"][::-1, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
                img2 = torch.from_numpy(obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
                state_np = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
                state = normalize(torch.from_numpy(state_np).unsqueeze(0).to(device=device), s_mean, s_std)
                batch = {
                    "observation.images.image": img1,
                    "observation.images.image2": img2,
                    "observation.state": state,
                    "task": [task.language],
                }
                with torch.no_grad():
                    chunk_norm = policy.predict_action_chunk(batch) if mode == "baseline" else vtv_fastwam_predict(policy, bridge, batch)
                    chunk = unnormalize(chunk_norm, a_mean, a_std)[0].cpu().numpy()
                for k in range(exec_steps):
                    if t >= max_steps or ep_succ:
                        break
                    obs, _, done, _ = env.step(chunk[k].tolist())
                    if done:
                        ep_succ = True
                    t += 1
            successes.append(1.0 if ep_succ else 0.0)
        env.close()
        print(f"[FastWAM {mode}] Task {task_id}/10 done", flush=True)
    return {"success_rate": sum(successes) / len(successes), "n_episodes": len(successes)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "vtv_scheme_b"], required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)

    meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    tasks_list = list(meta.tasks.index)
    ts = benchmark.get_benchmark_dict()["libero_spatial"]()
    spatial_langs = set(ts.get_task(i).language for i in range(ts.n_tasks))
    spatial_task_ids = {i for i, t in enumerate(tasks_list) if t in spatial_langs}

    delta_timestamps = {"action": [i / meta.fps for i in range(32)]}
    dataset = LeRobotDataset("HuggingFaceVLA/libero", delta_timestamps=delta_timestamps)
    t_arr = np.asarray(dataset.hf_dataset.data.column("task_index").to_numpy())
    spatial_indices = np.where(np.isin(t_arr, list(spatial_task_ids)))[0].tolist()
    train_loader = DataLoader(Subset(dataset, spatial_indices), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2)

    policy = FastWAMPolicy.from_pretrained("lerobot/fastwam_base").to(device=device, dtype=torch.bfloat16)
    policy.model.torch_dtype = torch.bfloat16
    policy.config.num_inference_steps = 5
    policy.config.freeze_video_expert = True
    policy.config.loss["lambda_video"] = 0.0
    policy.model.loss_lambda_video = 0.0
    for p in policy.model.video_expert.parameters():
        p.requires_grad = False
    # Freeze lower 20 blocks of action_expert so AdamW states fit comfortably inside 44GB A40 VRAM
    ae = policy.model.action_expert
    if hasattr(ae, "use_gradient_checkpointing"):
        ae.use_gradient_checkpointing = True
    if hasattr(ae, "blocks") and len(ae.blocks) > 20:
        for blk in ae.blocks[:20]:
            for p in blk.parameters():
                p.requires_grad = False
    bridge = attach_vtv_to_fastwam(policy) if args.mode == "vtv_scheme_b" else None

    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=5e-4, momentum=0.0)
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
        batch = prepare_batch(raw_batch, tasks_list, meta.stats, device)
        optimizer.zero_grad()
        if args.mode == "baseline":
            loss, _ = policy.forward(batch)
        else:
            loss = vtv_fastwam_loss(policy, bridge, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        if step % 250 == 0:
            print(f"[FastWAM {args.mode}] Step {step}/{args.steps} ({time.time()-t0:.1f}s) | loss={loss.item():.4f}", flush=True)

    cl_res = eval_closed_loop_libero(policy, bridge, args.mode, meta.stats, device)
    out = {"policy": "fastwam", "mode": args.mode, "steps": args.steps, "closed_loop_libero_spatial": cl_res}
    print(f"[FastWAM {args.mode}] FINAL: {json.dumps(out)}", flush=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
