import json
import os
import torch
import numpy as np
from huggingface_hub import hf_hub_download
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.transform_utils import quat2axisangle

os.environ.setdefault("MUJOCO_GL", "egl")

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.fastwam.configuration_fastwam import FastWAMConfig
from lerobot.policies.fastwam.modeling_fastwam import FastWAMPolicy

device = torch.device("cuda")
ckpt_path = hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224.pt")
stats_path = hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224_dataset_stats.json")
stats = json.load(open(stats_path))
print("Loaded stats:", {k: stats[k].keys() if isinstance(stats[k], dict) else stats[k] for k in stats})

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print("Top-level ckpt keys:", list(ckpt.keys()))

cfg = FastWAMConfig(
    action_horizon=32,
    n_action_steps=32,
    num_inference_steps=5,
    sigma_shift=1.0,
    freeze_video_expert=True,
    base_model_id=None,
    dtype=torch.bfloat16,
    input_features={
        "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    },
    output_features={
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
    },
    device="cuda",
)
policy = FastWAMPolicy(cfg).to(device=device, dtype=torch.bfloat16)
policy.model.torch_dtype = torch.bfloat16

m_mot, u_mot = policy.model.mot.load_state_dict(ckpt["mot"], strict=False)
m_prp, u_prp = policy.model.proprio_encoder.load_state_dict(ckpt["proprio_encoder"], strict=False)
print(f"Loaded mot (missing={len(m_mot)}, unexp={len(u_mot)}) & proprio (missing={len(m_prp)}, unexp={len(u_prp)})", flush=True)

policy.eval()
s_q01 = torch.tensor(stats["state"]["default"]["global_q01"], device=device, dtype=torch.float32)
s_q99 = torch.tensor(stats["state"]["default"]["global_q99"], device=device, dtype=torch.float32)
a_q01 = torch.tensor(stats["action"]["default"]["stepwise_q01"], device=device, dtype=torch.float32)  # (32, 7)
a_q99 = torch.tensor(stats["action"]["default"]["stepwise_q99"], device=device, dtype=torch.float32)

ts = benchmark.get_benchmark_dict()["libero_spatial"]()
successes = []
for task_id in range(5):
    task = ts.get_task(task_id)
    init_states = ts.get_task_init_states(task_id)
    env = OffScreenRenderEnv(
        bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
        camera_heights=224,
        camera_widths=224,
    )
    for trial in range(2):
        env.seed(trial)
        env.reset()
        obs = env.set_init_state(init_states[trial % len(init_states)])
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        t, ep_succ = 0, False
        while t < 220 and not ep_succ:
            img1 = torch.from_numpy(obs["agentview_image"][::-1, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
            img2 = torch.from_numpy(obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0
            state_np = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
            state_t = torch.from_numpy(state_np).unsqueeze(0).to(device=device)
            state = 2.0 * (state_t - s_q01) / (s_q99 - s_q01).clamp_min(1e-6) - 1.0
            batch = {"observation.images.image": img1, "observation.images.image2": img2, "observation.state": state, "task": [task.language]}
            with torch.no_grad():
                chunk_norm = policy.predict_action_chunk(batch)  # (1, 32, 7)
                chunk_t = 0.5 * (chunk_norm[0] + 1.0) * (a_q99 - a_q01) + a_q01
                chunk = chunk_t.cpu().numpy()
                chunk[:, 6] = np.where(chunk[:, 6] > 0.5, 1.0, -1.0)
            for k in range(16):
                if t >= 220 or ep_succ:
                    break
                obs, _, done, _ = env.step(chunk[k].tolist())
                if done:
                    ep_succ = True
                t += 1
        successes.append(1.0 if ep_succ else 0.0)
    env.close()
    print(f"Task {task_id}/5 running succ: {sum(successes)/len(successes):.2f}", flush=True)
print("OFFICIAL FASTWAM ZERO-SHOT SUCC:", sum(successes) / len(successes))
