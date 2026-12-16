import os
os.environ.setdefault("MUJOCO_GL", "egl")
import gymnasium as gym
import gym_aloha
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

m = LeRobotDatasetMetadata("lerobot/aloha_sim_transfer_cube_human")
print("ALOHA episodes:", m.total_episodes, "frames:", m.total_frames, "fps:", m.fps)
for k, v in m.features.items():
    print(" ", k, v.get("shape"), v.get("names"))

env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
obs, _ = env.reset(seed=0)
print("ALOHA env obs keys:", obs.keys(), "pixels:", {k: v.shape for k, v in obs["pixels"].items()})
env.close()

from libero.libero import benchmark
b = benchmark.get_benchmark_dict()["libero_spatial"]()
print("LIBERO spatial tasks:", b.n_tasks, "task0:", b.get_task(0).language)
