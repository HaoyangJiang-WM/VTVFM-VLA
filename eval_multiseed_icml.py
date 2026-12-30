#!/usr/bin/env python3
"""
ICML 3-Seed Multi-Scenario Statistical Significance Evaluator (Mean +/- Std):
Evaluates saved 1st-Order FM (`baseline`), Sequence-Guided 1st-Order (`chunk_guide`),
and Teacher-Free Coupled 2nd-Order FM (`eb2`) checkpoints across 3 independent random
seed cohorts (different environment initial states + flow noise draws):
  - ALOHA TransferCube (N=2, 10; 3 seeds x 10 eps = 30 rollouts/method)
  - ALOHA Insertion (N=1, 2; 3 seeds x 10 eps = 30 rollouts/method)
  - LIBERO-Spatial (N=1, 2; 3 seeds x 10 tasks = 30 rollouts/method)
  - LIBERO-Goal (N=1, 2; 3 seeds x 10 tasks = 30 rollouts/method)
  - LIBERO-Object (N=1, 2; 3 seeds x 10 tasks = 30 rollouts/method)
Saves complete mean +/- std and per-seed tables to `results/multiseed_icml_stats.json`.
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from chunk_guide import ChunkProximalGuide
from eb2_fm import attach_eb2_to_smolvla
from eval_universal_vla import compute_traj_metrics, normalize, predict_chunk, unnormalize


def build_policy(is_aloha: bool, method: str, ckpt_path: str, device: torch.device):
    if is_aloha:
        chunk_size = 50
        in_feats = {
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(14,)),
        }
        out_feats = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(14,))}
    else:
        chunk_size = 16
        in_feats = {
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        }
        out_feats = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}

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
    if method == "eb2":
        attach_eb2_to_smolvla(policy.model)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    policy.load_state_dict(sd, strict=False)
    policy.eval()
    return policy


def eval_aloha_seeded(policy, stats, device, method: str, num_steps: int, guide, env_id: str, prompt_text: str, seed_idx: int, n_eps: int = 10):
    import gymnasium as gym
    import gym_aloha  # noqa: F401

    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)
    tok = tokenizer([prompt_text], return_tensors="pt", padding="max_length", max_length=24, truncation=True)
    lang_tokens = tok["input_ids"].to(device)
    lang_mask = tok["attention_mask"].to(device=device, dtype=torch.bool)

    env = gym.make(env_id, obs_type="pixels_agent_pos", max_episode_steps=400)
    arm_dims = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    exec_steps = 25
    succs, rews, d2s, bd2s = [], [], [], []
    torch.manual_seed(1000 * seed_idx + 42)

    for ep in range(n_eps):
        obs, _ = env.reset(seed=3000 + seed_idx * 100 + ep)
        ep_max_r = 0.0
        t = 0
        done = False
        prev_tail = None
        exec_chunks = []
        while t < 400 and not done:
            img = torch.from_numpy(obs["pixels"]["top"].copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
            img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)
            state = normalize(torch.from_numpy(obs["agent_pos"].copy()).unsqueeze(0).to(device=device, dtype=torch.float32), s_mean, s_std)
            batch = {
                "observation.images.top": img,
                "observation.state": state,
                "observation.language.tokens": lang_tokens,
                "observation.language.attention_mask": lang_mask,
            }
            chunk_norm = predict_chunk(policy, batch, method, num_steps, guide, prev_tail)
            if chunk_norm.shape[1] > exec_steps:
                rem = chunk_norm[:, exec_steps:, :]
                pad_len = chunk_norm.shape[1] - rem.shape[1]
                prev_tail = torch.cat([rem, rem[:, -1:, :].expand(-1, pad_len, -1)], dim=1)
            chunk = unnormalize(chunk_norm, a_mean, a_std)[0].cpu().numpy()
            step_exec = []
            for k in range(exec_steps):
                if t >= 400 or done:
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
        d2s.append(d2)
        bd2s.append(bd2)
        rews.append(ep_max_r)
        succs.append(1.0 if ep_max_r >= 4.0 else 0.0)
    env.close()
    return {
        "sr": float(np.mean(succs)),
        "reward": float(np.mean(rews)),
        "arm_d2": float(np.mean(d2s)),
        "bd2": float(np.mean(bd2s)),
    }


def eval_libero_seeded(policy, suite_name: str, stats, device, method: str, num_steps: int, guide, seed_idx: int):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    ts = benchmark.get_benchmark_dict()[suite_name]()
    arm_dims = [0, 1, 2, 3, 4, 5]
    exec_steps = 8
    max_steps = 220
    succs, d2s, bd2s = [], [], []
    torch.manual_seed(2000 * seed_idx + 7)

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

        trial_idx = (seed_idx * 3 + task_id) % len(init_states)
        env.seed(100 * seed_idx + task_id)
        env.reset()
        obs = env.set_init_state(init_states[trial_idx])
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
            chunk_norm = predict_chunk(policy, batch, method, num_steps, guide, prev_tail)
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
        d2s.append(d2)
        bd2s.append(bd2)
        succs.append(1.0 if ep_succ else 0.0)
        env.close()
    return {
        "sr": float(np.mean(succs)),
        "arm_d2": float(np.mean(d2s)),
        "bd2": float(np.mean(bd2s)),
    }


def summarize_seeds(seed_rows: list[dict]) -> dict:
    out = {"per_seed": seed_rows}
    for k in seed_rows[0].keys():
        vals = [r[k] for r in seed_rows]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    return out


def main():
    device = torch.device("cuda")
    out_all = {"seeds": [0, 1, 2], "suites": {}}

    # 1. ALOHA TransferCube & Insertion
    aloha_configs = [
        (
            "aloha_transfer_cube",
            "lerobot/aloha_sim_transfer_cube_human",
            "gym_aloha/AlohaTransferCube-v0",
            "Transfer the red cube from the right arm to the left arm.",
            "checkpoints/smol_aloha_base.pt",
            "checkpoints/smol_aloha_eb2.pt",
            [2, 10],
        ),
        (
            "aloha_insertion",
            "lerobot/aloha_sim_insertion_human",
            "gym_aloha/AlohaInsertion-v0",
            "Insert the peg into the socket.",
            "checkpoints/smol_insertion_base.pt",
            "checkpoints/smol_insertion_eb2.pt",
            [1, 2],
        ),
    ]
    guide_aloha = ChunkProximalGuide(horizon=50, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6, 13), blend=0.5)

    for name, ds_id, env_id, prompt, base_ckpt, eb2_ckpt, step_list in aloha_configs:
        meta = LeRobotDatasetMetadata(ds_id)
        p_base = build_policy(True, "baseline", base_ckpt, device)
        p_eb2 = build_policy(True, "eb2", eb2_ckpt, device)
        out_all["suites"][name] = {}
        for n_s in step_list:
            out_all["suites"][name][f"N={n_s}"] = {}
            for m_label, pol, m_arg, g_arg in [
                ("baseline", p_base, "baseline", None),
                ("chunk_guide", p_base, "chunk_guide", guide_aloha),
                ("eb2", p_eb2, "eb2", guide_aloha),
            ]:
                rows = [eval_aloha_seeded(pol, meta.stats, device, m_arg, n_s, g_arg, env_id, prompt, s, n_eps=10) for s in [0, 1, 2]]
                summ = summarize_seeds(rows)
                out_all["suites"][name][f"N={n_s}"][m_label] = summ
                print(
                    f"[{name} N={n_s} {m_label}] SR={summ['sr_mean']*100:.1f}+/-{summ['sr_std']*100:.1f}% | "
                    f"Reward={summ['reward_mean']:.2f}+/-{summ['reward_std']:.2f} | d2={summ['arm_d2_mean']:.6f}",
                    flush=True,
                )
        del p_base, p_eb2
        torch.cuda.empty_cache()

    # 2. LIBERO Spatial, Goal, Object (N=1 few-step primary regime)
    lib_meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    guide_lib = ChunkProximalGuide(horizon=16, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=0.5)
    lib_configs = [
        ("libero_spatial", "checkpoints/smol_spatial_base.pt", "checkpoints/smol_spatial_eb2.pt", [1]),
        ("libero_goal", "checkpoints/smol_goal_base.pt", "checkpoints/smol_goal_eb2.pt", [1]),
        ("libero_object", "checkpoints/smol_obj_base.pt", "checkpoints/smol_obj_eb2.pt", [1, 2]),
    ]
    for suite, base_ckpt, eb2_ckpt, step_list in lib_configs:
        p_base = build_policy(False, "baseline", base_ckpt, device)
        p_eb2 = build_policy(False, "eb2", eb2_ckpt, device)
        out_all["suites"][suite] = {}
        for n_s in step_list:
            out_all["suites"][suite][f"N={n_s}"] = {}
            for m_label, pol, m_arg, g_arg in [
                ("baseline", p_base, "baseline", None),
                ("chunk_guide", p_base, "chunk_guide", guide_lib),
                ("eb2", p_eb2, "eb2", guide_lib),
            ]:
                rows = [eval_libero_seeded(pol, suite, lib_meta.stats, device, m_arg, n_s, g_arg, s) for s in [0, 1, 2]]
                summ = summarize_seeds(rows)
                out_all["suites"][suite][f"N={n_s}"][m_label] = summ
                print(
                    f"[{suite} N={n_s} {m_label}] SR={summ['sr_mean']*100:.1f}+/-{summ['sr_std']*100:.1f}% | "
                    f"d2={summ['arm_d2_mean']:.6f}",
                    flush=True,
                )
        del p_base, p_eb2
        torch.cuda.empty_cache()

        os.makedirs("results", exist_ok=True)
        with open("results/multiseed_icml_stats.json", "w") as f:
            json.dump(out_all, f, indent=2)

    print("Saved 3-seed statistical table to results/multiseed_icml_stats.json", flush=True)


if __name__ == "__main__":
    main()
