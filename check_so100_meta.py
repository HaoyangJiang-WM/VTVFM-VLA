from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
m = LeRobotDatasetMetadata("lerobot/svla_so100_pickplace")
print("episodes:", m.total_episodes, "frames:", m.total_frames, "fps:", m.fps)
for k, v in m.features.items():
    print(" ", k, v)
