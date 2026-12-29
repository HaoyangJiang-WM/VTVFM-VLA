"""
Universal evaluation script for both:
  1. Direction 1 (ChunkGuide): Zero-intrusion inference-time proximal continuity & smoothness
     guidance on top of standard 1st-order Flow Matching VLAs.
  2. Direction 2 (Shortcut-FM): Universal N=1, 2 few-step Flow Matching acceleration with
     zero-initialized step-size conditioning + 2-step self-consistency.

Supports both ALOHA Sim (14-DoF absolute joints) and LIBERO suites (7-DoF delta-EEF).
"""
import argparse
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import transformers
if hasattr(transformers, "PreTrainedModel") and hasattr(transformers.PreTrainedModel, "set_use_kernels"):
    transformers.PreTrainedModel.set_use_kernels = lambda *args, **kwargs: None

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from chunk_guide import ChunkProximalGuide, sample_actions_with_guide
from shortcut_fm import attach_shortcut_to_smolvla, sample_actions_shortcut, shortcut_smolvla_loss
from taylor2_fm import attach_taylor2_to_smolvla, sample_actions_taylor2, taylor2_smolvla_loss
from bolza_sobolev_fm import bolza_sobolev_smolvla_loss, sample_actions_bolza_rk2
from eb2_fm import attach_eb2_to_smolvla, eb2_smolvla_loss, sample_actions_eb2


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std.clamp_min(1e-6)


def unnormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x * std + mean


def prepare_aloha_batch(raw_batch, tokenizer, stats, device, prompt_text: str = "Transfer the red cube from the right arm to the left arm."):
    img = raw_batch["observation.images.top"].to(device=device, dtype=torch.float32)
    if img.max() > 1.5:
        img = img / 255.0
    img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    state = normalize(raw_batch["observation.state"].to(device=device, dtype=torch.float32), s_mean, s_std)
    actions = normalize(raw_batch["action"].to(device=device, dtype=torch.float32), a_mean, a_std)

    B = img.shape[0]
    prompts = [prompt_text] * B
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


def prepare_libero_batch(raw_batch, tasks_list, tokenizer, stats, device):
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


@torch.no_grad()
def predict_chunk(policy, batch, method: str, num_steps: int, guide: ChunkProximalGuide | None, prev_tail: torch.Tensor | None):
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch["observation.language.tokens"]
    lang_masks = batch["observation.language.attention_mask"]

    policy.model.config.num_steps = num_steps
    if method == "shortcut":
        return sample_actions_shortcut(
            policy.model, images, img_masks, lang_tokens, lang_masks, state, num_steps=num_steps
        )
    elif method == "shortcut_guide":
        return sample_actions_shortcut(
            policy.model, images, img_masks, lang_tokens, lang_masks, state, num_steps=num_steps, guide=guide, prev_tail=prev_tail
        )
    elif method == "taylor2":
        return sample_actions_taylor2(
            policy.model, images, img_masks, lang_tokens, lang_masks, state, num_steps=num_steps
        )
    elif method == "taylor2_guide":
        return sample_actions_taylor2(
            policy.model, images, img_masks, lang_tokens, lang_masks, state, num_steps=num_steps, guide=guide, prev_tail=prev_tail
        )
    elif method in ("bolza_sobolev", "rk2_bolza"):
        return sample_actions_bolza_rk2(
            policy.model, images, img_masks, lang_tokens, lang_masks, state, num_steps=num_steps, guide=guide, prev_tail=prev_tail
        )
    elif method == "eb2":
        return sample_actions_eb2(
            policy.model, images, img_masks, lang_tokens, lang_masks, state, num_steps=num_steps, guide=guide, prev_tail=prev_tail
        )
    elif method == "chunk_guide":
        return sample_actions_with_guide(
            policy.model, images, img_masks, lang_tokens, lang_masks, state, guide=guide, prev_tail=prev_tail
        )
    else:
        return policy.model.sample_actions(images, img_masks, lang_tokens, lang_masks, state)


def compute_traj_metrics(exec_chunks: list[np.ndarray], arm_dims: list[int]):
    if not exec_chunks:
        return 0.0, 0.0
    traj = np.concatenate(exec_chunks, axis=0)[:, arm_dims]
    d2 = float(np.mean(np.diff(traj, n=2, axis=0) ** 2)) if len(traj) >= 4 else 0.0
    b_jumps = []
    idx = 0
    for c in exec_chunks[:-1]:
        idx += len(c)
        if idx >= 2 and idx + 1 < len(traj):
            b_jumps.append(float(np.mean((traj[idx] - 2.0 * traj[idx - 1] + traj[idx - 2]) ** 2)))
    bd2 = float(np.mean(b_jumps)) if b_jumps else 0.0
    return d2, bd2


def eval_aloha(
    policy,
    tokenizer,
    stats,
    device,
    method: str,
    num_steps: int,
    guide: ChunkProximalGuide | None,
    n_episodes: int = 15,
    env_id: str = "gym_aloha/AlohaTransferCube-v0",
    prompt_text: str = "Transfer the red cube from the right arm to the left arm.",
):
    import gymnasium as gym
    import gym_aloha  # noqa: F401

    policy.eval()
    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    tok = tokenizer([prompt_text], return_tensors="pt", padding="max_length", max_length=24, truncation=True)
    lang_tokens = tok["input_ids"].to(device)
    lang_mask = tok["attention_mask"].to(device=device, dtype=torch.bool)

    env = gym.make(env_id, obs_type="pixels_agent_pos")
    arm_dims = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    exec_steps = 25
    max_steps = 400
    successes, max_rewards, all_d2, all_bd2, latencies = [], [], [], [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=2000 + ep)
        ep_max_r = 0.0
        t = 0
        done = False
        prev_tail = None
        exec_chunks = []

        while t < max_steps and not done:
            img = torch.from_numpy(obs["pixels"]["top"].copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
            img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)
            state = normalize(torch.from_numpy(obs["agent_pos"].copy()).unsqueeze(0).to(device=device, dtype=torch.float32), s_mean, s_std)
            batch = {
                "observation.images.top": img,
                "observation.state": state,
                "observation.language.tokens": lang_tokens,
                "observation.language.attention_mask": lang_mask,
            }
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            chunk_norm = predict_chunk(policy, batch, method, num_steps, guide, prev_tail)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

            if chunk_norm.shape[1] > exec_steps:
                # Pad tail to horizon for anchor alignment
                rem = chunk_norm[:, exec_steps:, :]
                pad_len = chunk_norm.shape[1] - rem.shape[1]
                prev_tail = torch.cat([rem, rem[:, -1:, :].expand(-1, pad_len, -1)], dim=1)
            chunk = unnormalize(chunk_norm, a_mean, a_std)[0].cpu().numpy()

            step_exec = []
            for k in range(exec_steps):
                if t >= max_steps or done:
                    break
                act = chunk[k]
                step_exec.append(act)
                obs, reward, terminated, truncated, _ = env.step(act)
                ep_max_r = max(ep_max_r, float(reward))
                done = bool(terminated or truncated)
                t += 1
            if step_exec:
                exec_chunks.append(np.asarray(step_exec))

        d2, bd2 = compute_traj_metrics(exec_chunks, arm_dims)
        all_d2.append(d2)
        all_bd2.append(bd2)
        max_rewards.append(ep_max_r)
        successes.append(1.0 if ep_max_r >= 4.0 else 0.0)
        print(f"  [aloha {method} N={num_steps}] ep={ep+1}/{n_episodes} max_r={ep_max_r:.1f}", flush=True)

    env.close()
    return {
        "N": num_steps,
        "success_rate": float(np.mean(successes)),
        "successes": int(sum(successes)),
        "episodes": n_episodes,
        "mean_max_reward": float(np.mean(max_rewards)),
        "arm_d2": float(np.mean(all_d2)),
        "boundary_d2": float(np.mean(all_bd2)),
        "latency_ms": float(np.mean(latencies)),
    }


def eval_libero(policy, suite_name: str, tokenizer, stats, device, method: str, num_steps: int, guide: ChunkProximalGuide | None, n_trials_per_task: int = 2):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    policy.eval()
    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    ts = benchmark.get_benchmark_dict()[suite_name]()
    arm_dims = [0, 1, 2, 3, 4, 5]
    exec_steps = 8
    max_steps = 220
    successes, all_d2, all_bd2, latencies = [], [], [], []
    per_task = {}

    for task_id in range(ts.n_tasks):
        task = ts.get_task(task_id)
        init_states = ts.get_task_init_states(task_id)
        env = OffScreenRenderEnv(
            bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
            camera_heights=256,
            camera_widths=256,
        )
        tok = tokenizer([task.language], return_tensors="pt", padding="max_length", max_length=32, truncation=True)
        lang_tokens = tok["input_ids"].to(device)
        lang_mask = tok["attention_mask"].to(device=device, dtype=torch.bool)

        task_succ = []
        for trial in range(n_trials_per_task):
            env.seed(trial)
            env.reset()
            obs = env.set_init_state(init_states[trial % len(init_states)])
            for _ in range(10):
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

            t = 0
            ep_succ = False
            prev_tail = None
            exec_chunks = []
            while t < max_steps and not ep_succ:
                img1 = torch.from_numpy(obs["agentview_image"][::-1, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
                img2 = torch.from_numpy(obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
                state_np = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
                state = normalize(torch.from_numpy(state_np).unsqueeze(0).to(device=device), s_mean, s_std)
                batch = {
                    "observation.images.image": img1,
                    "observation.images.image2": img2,
                    "observation.state": state,
                    "observation.language.tokens": lang_tokens,
                    "observation.language.attention_mask": lang_mask,
                }
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                chunk_norm = predict_chunk(policy, batch, method, num_steps, guide, prev_tail)
                torch.cuda.synchronize()
                latencies.append((time.perf_counter() - t0) * 1000.0)

                if chunk_norm.shape[1] > exec_steps:
                    rem = chunk_norm[:, exec_steps:, :]
                    pad_len = chunk_norm.shape[1] - rem.shape[1]
                    prev_tail = torch.cat([rem, rem[:, -1:, :].expand(-1, pad_len, -1)], dim=1)
                chunk = unnormalize(chunk_norm, a_mean, a_std)[0].cpu().numpy()

                step_exec = []
                for k in range(exec_steps):
                    if t >= max_steps or ep_succ:
                        break
                    act = chunk[k]
                    step_exec.append(act)
                    obs, _, done, _ = env.step(act.tolist())
                    if done:
                        ep_succ = True
                    t += 1
                if step_exec:
                    exec_chunks.append(np.asarray(step_exec))

            d2, bd2 = compute_traj_metrics(exec_chunks, arm_dims)
            all_d2.append(d2)
            all_bd2.append(bd2)
            task_succ.append(1.0 if ep_succ else 0.0)
            successes.append(1.0 if ep_succ else 0.0)
        env.close()
        per_task[task.name] = float(np.mean(task_succ))
        print(f"  [{suite_name} {method} N={num_steps}] task={task_id}/{ts.n_tasks} sr={per_task[task.name]:.2f}", flush=True)

    return {
        "N": num_steps,
        "success_rate": float(np.mean(successes)),
        "successes": int(sum(successes)),
        "episodes": len(successes),
        "arm_d2": float(np.mean(all_d2)),
        "boundary_d2": float(np.mean(all_bd2)),
        "latency_ms": float(np.mean(latencies)),
        "per_task": per_task,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["aloha", "aloha_insertion", "libero_goal", "libero_object", "libero_spatial"], required=True)
    parser.add_argument("--method", choices=["baseline", "chunk_guide", "shortcut", "shortcut_guide", "taylor2", "taylor2_guide", "bolza_sobolev", "rk2_bolza", "eb2"], required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--sc_weight", type=float, default=0.5)
    parser.add_argument("--eval_n", type=str, default="1,2,10")
    parser.add_argument("--n_episodes", type=int, default=15)
    parser.add_argument("--n_trials", type=int, default=2)
    parser.add_argument("--smooth_alpha", type=float, default=0.5)
    parser.add_argument("--anchor_beta", type=float, default=2.0)
    parser.add_argument("--guide_blend", type=float, default=0.5)
    parser.add_argument("--save_ckpt", type=str, default="")
    parser.add_argument("--load_ckpt", type=str, default="")
    parser.add_argument("--init_ckpt", type=str, default="")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    is_aloha = args.suite in ("aloha", "aloha_insertion")
    aloha_prompt = (
        "Insert the peg into the socket."
        if args.suite == "aloha_insertion"
        else "Transfer the red cube from the right arm to the left arm."
    )
    aloha_env_id = "gym_aloha/AlohaInsertion-v0" if args.suite == "aloha_insertion" else "gym_aloha/AlohaTransferCube-v0"

    if is_aloha:
        chunk_size = 50
        ds_id = "lerobot/aloha_sim_insertion_human" if args.suite == "aloha_insertion" else "lerobot/aloha_sim_transfer_cube_human"
        meta = LeRobotDatasetMetadata(ds_id)
        dataset = LeRobotDataset(ds_id, delta_timestamps={"action": [i / meta.fps for i in range(chunk_size)]})
        n_train = int(len(dataset) * 0.85)
        train_loader = DataLoader(Subset(dataset, list(range(0, n_train))), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
        in_feats = {
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(14,)),
        }
        out_feats = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(14,))}
        first_order_dims = (6, 13)
        tasks_list = None
    else:
        chunk_size = 16
        from libero.libero import benchmark
        meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
        tasks_list = list(meta.tasks.index)
        ts = benchmark.get_benchmark_dict()[args.suite]()
        langs = set(ts.get_task(i).language for i in range(ts.n_tasks))
        task_ids = {i for i, t in enumerate(tasks_list) if t in langs}
        if args.load_ckpt and os.path.exists(args.load_ckpt):
            train_loader = None
            print(f"[{args.suite}] Loaded metadata stats only (skipping 20GB dataset download for pure evaluation).", flush=True)
        else:
            dataset = LeRobotDataset("HuggingFaceVLA/libero", delta_timestamps={"action": [i / meta.fps for i in range(chunk_size)]})
            ep_ranges = [
                range(int(df), int(dt))
                for df, dt, tlist in zip(
                    meta.episodes["dataset_from_index"],
                    meta.episodes["dataset_to_index"],
                    meta.episodes["tasks"],
                )
                if any(t in langs for t in tlist)
            ]
            indices = [idx for r in ep_ranges for idx in r]
            print(f"[{args.suite}] Filtered {len(indices)} frames across {len(ep_ranges)} episodes in O(1) via episode metadata.", flush=True)
            train_loader = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
        in_feats = {
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        }
        out_feats = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
        first_order_dims = (6,)

    cfg = SmolVLAConfig(
        load_vlm_weights=True,
        train_expert_only=True,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        max_state_dim=14 if is_aloha else 8,
        max_action_dim=14 if is_aloha else 7,
        use_vtv_fm=False,
        input_features=in_feats,
        output_features=out_feats,
    )
    policy = SmolVLAPolicy(cfg).to(device)
    if args.method in ("shortcut", "shortcut_guide"):
        attach_shortcut_to_smolvla(policy.model)
    elif args.method in ("taylor2", "taylor2_guide"):
        attach_taylor2_to_smolvla(policy.model)
    elif args.method == "eb2":
        attach_eb2_to_smolvla(policy.model)

    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    losses = []

    if args.load_ckpt and os.path.exists(args.load_ckpt):
        ckpt = torch.load(args.load_ckpt, map_location=device, weights_only=True)
        policy.load_state_dict(ckpt, strict=False)
        print(f"Loaded checkpoint from {args.load_ckpt}", flush=True)
    else:
        if args.init_ckpt and os.path.exists(args.init_ckpt):
            ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=True)
            policy.load_state_dict(ckpt, strict=False)
            print(f"Initialized weights from {args.init_ckpt} for fine-tuning/distillation", flush=True)
        teacher_model = None
        if args.method in ("shortcut", "shortcut_guide", "taylor2", "taylor2_guide") and args.init_ckpt and os.path.exists(args.init_ckpt):
            import copy
            teacher_policy = SmolVLAPolicy(cfg).to(device)
            teacher_policy.load_state_dict(torch.load(args.init_ckpt, map_location=device, weights_only=True), strict=False)
            teacher_policy.eval()
            for p in teacher_policy.parameters():
                p.requires_grad_(False)
            teacher_model = teacher_policy.model
            print("Created frozen 1st-order teacher model for anchored Shortcut distillation.", flush=True)
        if args.init_ckpt and os.path.exists(args.init_ckpt) and args.method == "eb2":
            # Freeze the converged 1st-order backbone u_theta so 1st-order performance is 100% preserved,
            # and train ONLY the lightweight zero-init 2nd-order Eulerian acceleration head eb2_accel_head!
            for p in policy.parameters():
                p.requires_grad_(False)
            for p in policy.model.eb2_accel_head.parameters():
                p.requires_grad_(True)
            print("Froze converged 1st-order backbone; training ONLY zero-init eb2_accel_head (guaranteed zero backbone drift!).", flush=True)
        trainable = [p for p in policy.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
        data_iter = iter(train_loader)
        policy.train()
        t0 = time.time()
        print(f"Training {args.suite} | method={args.method} | steps={args.steps}", flush=True)
        for step in range(1, args.steps + 1):
            try:
                raw = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                raw = next(data_iter)

            b = prepare_aloha_batch(raw, tokenizer, meta.stats, device, prompt_text=aloha_prompt) if is_aloha else prepare_libero_batch(raw, tasks_list, tokenizer, meta.stats, device)
            opt.zero_grad(set_to_none=True)
            if args.method in ("shortcut", "shortcut_guide"):
                images, img_masks = policy.prepare_images(b)
                state = policy.prepare_state(b)
                loss, info = shortcut_smolvla_loss(
                    policy.model,
                    images,
                    img_masks,
                    b["observation.language.tokens"],
                    b["observation.language.attention_mask"],
                    state,
                    b["action"],
                    action_is_pad=b.get("action_is_pad"),
                    sc_weight=args.sc_weight,
                    teacher_model=teacher_model,
                )
            elif args.method in ("taylor2", "taylor2_guide"):
                images, img_masks = policy.prepare_images(b)
                state = policy.prepare_state(b)
                loss, info = taylor2_smolvla_loss(
                    policy.model,
                    images,
                    img_masks,
                    b["observation.language.tokens"],
                    b["observation.language.attention_mask"],
                    state,
                    b["action"],
                    action_is_pad=b.get("action_is_pad"),
                    teacher_model=teacher_model,
                )
            elif args.method == "bolza_sobolev":
                images, img_masks = policy.prepare_images(b)
                state = policy.prepare_state(b)
                loss, info = bolza_sobolev_smolvla_loss(
                    policy.model,
                    images,
                    img_masks,
                    b["observation.language.tokens"],
                    b["observation.language.attention_mask"],
                    state,
                    b["action"],
                    action_is_pad=b.get("action_is_pad"),
                    first_order_dims=first_order_dims,
                    alpha_d2=0.5,
                    gamma_d1=0.2,
                )
            elif args.method == "eb2":
                images, img_masks = policy.prepare_images(b)
                state = policy.prepare_state(b)
                has_warm_init = bool(args.init_ckpt and os.path.exists(args.init_ckpt))
                enable_curv = has_warm_init or (step > int(0.75 * args.steps))
                loss, info = eb2_smolvla_loss(
                    policy.model,
                    images,
                    img_masks,
                    b["observation.language.tokens"],
                    b["observation.language.attention_mask"],
                    state,
                    b["action"],
                    action_is_pad=b.get("action_is_pad"),
                    first_order_dims=first_order_dims,
                    enable_curvature=enable_curv,
                )
            else:
                loss, _ = policy.forward(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
            if step % 500 == 0 or step == 1:
                print(f"[{args.suite} {args.method}] Step {step}/{args.steps} ({time.time()-t0:.1f}s) | loss={np.mean(losses[-50:]):.4f}", flush=True)

        if args.save_ckpt:
            os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
            torch.save(policy.state_dict(), args.save_ckpt)
            print(f"Saved checkpoint to {args.save_ckpt}", flush=True)

    guide = None
    if args.method in ("chunk_guide", "shortcut_guide", "taylor2_guide", "bolza_sobolev", "rk2_bolza", "eb2"):
        guide = ChunkProximalGuide(
            horizon=chunk_size,
            smooth_alpha=args.smooth_alpha,
            anchor_beta=args.anchor_beta,
            anchor_len=4,
            first_order_dims=first_order_dims,
            blend=args.guide_blend,
        )

    results = {
        "suite": args.suite,
        "method": args.method,
        "steps": args.steps,
        "final_loss": float(np.mean(losses[-50:])) if losses else 0.0,
        "evals": [],
    }
    for n_steps in [int(x) for x in args.eval_n.split(",")]:
        if is_aloha:
            res = eval_aloha(policy, tokenizer, meta.stats, device, args.method, n_steps, guide, n_episodes=args.n_episodes, env_id=aloha_env_id, prompt_text=aloha_prompt)
        else:
            res = eval_libero(policy, args.suite, tokenizer, meta.stats, device, args.method, n_steps, guide, n_trials_per_task=args.n_trials)
        results["evals"].append(res)
        print(f"=== SUMMARY {args.suite} {args.method} N={n_steps}: SR={res['success_rate']*100:.1f}% ({res['successes']}/{res['episodes']}), arm_d2={res['arm_d2']:.6f}, bd2={res['boundary_d2']:.6f}, lat={res['latency_ms']:.1f}ms ===", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
