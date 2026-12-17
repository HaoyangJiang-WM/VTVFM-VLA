"""
LIBERO-Spatial Closed-Loop Benchmark (HuggingFaceVLA/libero -> libero_spatial 10 tasks x 2 trials = 20 eps):
Compares SmolVLA 1st-Order Baseline vs VTV-FM Scheme B (lam=2.0, stoch_sigma=1.0, Hybrid gripper=(6,)).
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.transform_utils import quat2axisangle

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std.clamp_min(1e-6)


def unnormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x * std + mean


def prepare_batch(raw_batch, tasks_list, tokenizer, stats, device):
    img1 = raw_batch["observation.images.image"].to(device=device, dtype=torch.float32)
    img2 = raw_batch["observation.images.image2"].to(device=device, dtype=torch.float32)
    if img1.max() > 1.5:
        img1 = img1 / 255.0
    if img2.max() > 1.5:
        img2 = img2 / 255.0
    img1 = F.interpolate(img1, size=(256, 256), mode="bilinear", align_corners=False)
    img2 = F.interpolate(img2, size=(256, 256), mode="bilinear", align_corners=False)

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    state = normalize(raw_batch["observation.state"].to(device=device, dtype=torch.float32), s_mean, s_std)
    actions = normalize(raw_batch["action"].to(device=device, dtype=torch.float32), a_mean, a_std)

    t_idx = raw_batch["task_index"].tolist()
    prompts = [tasks_list[i] for i in t_idx]
    tok = tokenizer(prompts, return_tensors="pt", padding="max_length", max_length=32, truncation=True)

    batch = {
        "observation.images.image": img1,
        "observation.images.image2": img2,
        "observation.state": state,
        "observation.language.tokens": tok["input_ids"].to(device),
        "observation.language.attention_mask": tok["attention_mask"].to(device=device, dtype=torch.bool),
        "action": actions,
    }
    if "action_is_pad" in raw_batch:
        batch["action_is_pad"] = raw_batch["action_is_pad"].to(device)
    return batch


def eval_closed_loop_libero(
    policy, tokenizer, stats, device, n_trials_per_task: int = 2, max_steps: int = 220, exec_steps: int = 8, num_steps_eval: int = 10, save_gif: str | None = None
):
    policy.eval()
    policy.config.num_steps = num_steps_eval

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    ts = benchmark.get_benchmark_dict()["libero_spatial"]()
    successes = []
    per_task = {}
    gif_frames = []

    for task_id in range(ts.n_tasks):
        task = ts.get_task(task_id)
        init_states = ts.get_task_init_states(task_id)
        env_args = {
            "bddl_file_name": os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
            "camera_heights": 256,
            "camera_widths": 256,
        }
        env = OffScreenRenderEnv(**env_args)
        tok = tokenizer([task.language], return_tensors="pt", padding="max_length", max_length=32, truncation=True)
        lang_tokens = tok["input_ids"].to(device)
        lang_mask = tok["attention_mask"].to(device=device, dtype=torch.bool)

        task_succ = []
        for trial in range(n_trials_per_task):
            env.seed(trial)
            env.reset()
            obs = env.set_init_state(init_states[trial % len(init_states)])
            # Let physics settle
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            t = 0
            ep_succ = False
            while t < max_steps and not ep_succ:
                img1_np = obs["agentview_image"][::-1, ::-1].copy()
                img2_np = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
                if save_gif and task_id == 0 and trial == 0 and (t % 3 == 0):
                    gif_frames.append(img1_np.copy())

                img1 = torch.from_numpy(img1_np).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
                img2 = torch.from_numpy(img2_np).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
                state_np = np.concatenate([
                    obs["robot0_eef_pos"],
                    quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ]).astype(np.float32)
                state = normalize(torch.from_numpy(state_np).unsqueeze(0).to(device=device), s_mean, s_std)

                batch = {
                    "observation.images.image": img1,
                    "observation.images.image2": img2,
                    "observation.state": state,
                    "observation.language.tokens": lang_tokens,
                    "observation.language.attention_mask": lang_mask,
                }
                with torch.no_grad():
                    chunk_norm = policy.predict_action_chunk(batch)  # (1, H, 7)
                    chunk = unnormalize(chunk_norm, a_mean, a_std)[0].cpu().numpy()

                for k in range(exec_steps):
                    if t >= max_steps or ep_succ:
                        break
                    if save_gif and task_id == 0 and trial == 0 and k > 0 and (t % 3 == 0):
                        gif_frames.append(obs["agentview_image"][::-1, ::-1].copy())
                    obs, reward, done, info = env.step(chunk[k].tolist())
                    if done:
                        ep_succ = True
                    t += 1
            task_succ.append(1.0 if ep_succ else 0.0)
            successes.append(1.0 if ep_succ else 0.0)
        env.close()
        per_task[task.name] = sum(task_succ) / len(task_succ)
        print(f"[LIBERO-Spatial] Task {task_id}/10 ({task.name[:35]}): {per_task[task.name]:.2f}", flush=True)

    if save_gif and len(gif_frames) > 0:
        from PIL import Image
        imgs = [Image.fromarray(f).resize((256, 256)) for f in gif_frames]
        imgs[0].save(save_gif, save_all=True, append_images=imgs[1:], duration=80, loop=0)
        print(f"Saved rollout GIF to {save_gif} ({len(imgs)} frames)", flush=True)

    policy.train()
    return {
        "success_rate": sum(successes) / len(successes),
        "n_episodes": len(successes),
        "per_task": per_task,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "scheme_a", "scheme_b"], required=True)
    parser.add_argument("--lam", type=float, default=2.0)
    parser.add_argument("--stoch_sigma", type=float, default=0.35)
    parser.add_argument("--sigma_v", type=float, default=0.25)
    parser.add_argument("--gp_lengthscale", type=float, default=2.0)
    parser.add_argument("--num_steps_eval", type=int, default=10)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--save_gif", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)

    chunk_size = 16
    meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    tasks_list = list(meta.tasks.index)
    ts = benchmark.get_benchmark_dict()["libero_spatial"]()
    spatial_langs = set(ts.get_task(i).language for i in range(ts.n_tasks))
    spatial_task_ids = {i for i, t in enumerate(tasks_list) if t in spatial_langs}

    delta_timestamps = {"action": [i / meta.fps for i in range(chunk_size)]}
    dataset = LeRobotDataset("HuggingFaceVLA/libero", delta_timestamps=delta_timestamps)
    t_col = dataset.hf_dataset["task_index"]
    spatial_indices = [idx for idx, tid in enumerate(t_col) if int(tid) in spatial_task_ids]
    print(f"Filtered libero_spatial frames: {len(spatial_indices)} / {len(dataset)}", flush=True)
    from torch.utils.data import Subset
    train_loader = DataLoader(
        Subset(dataset, spatial_indices),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
    )

    if args.mode == "baseline":
        cfg_kwargs = dict(use_vtv_fm=False)
    elif args.mode == "scheme_a":
        cfg_kwargs = dict(
            use_vtv_fm=True,
            vtv_sigma_v=0.5,
            vtv_gp_lengthscale=args.gp_lengthscale,
            vtv_first_order_dims=(6,),
            vtv_v_dropout=0.0,
            vtv_pred_type="x1",
            vtv_bridge_mode="hermite_gp",
        )
    else:
        cfg_kwargs = dict(
            use_vtv_fm=True,
            vtv_sigma_v=args.sigma_v,
            vtv_lambda=args.lam,
            vtv_gp_lengthscale=args.gp_lengthscale,
            vtv_first_order_dims=(6,),
            vtv_v_dropout=0.0,
            vtv_pred_type="x1",
            vtv_bridge_mode="vtv_stochastic",
            vtv_stoch_sigma=args.stoch_sigma,
        )

    cfg = SmolVLAConfig(
        load_vlm_weights=True,
        train_expert_only=True,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        max_action_dim=8,
        max_state_dim=8,
        num_steps=10,
        device="cuda",
        input_features={
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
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
        batch = prepare_batch(raw_batch, tasks_list, tokenizer, meta.stats, device)
        optimizer.zero_grad()
        loss, _ = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0:
            print(f"[LIBERO-CL {args.mode}] Step {step}/{args.steps} ({time.time()-t0:.1f}s) | loss={loss.item():.4f}", flush=True)

    cl_res = eval_closed_loop_libero(
        policy, tokenizer, meta.stats, device, n_trials_per_task=2, num_steps_eval=args.num_steps_eval, save_gif=args.save_gif
    )
    out = {"mode": args.mode, "lam": args.lam, "steps": args.steps, "closed_loop_libero_spatial": cl_res}
    print(f"[LIBERO-CL {args.mode}] FINAL: {json.dumps(out)}", flush=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
