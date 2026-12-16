from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
m = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
print("LIBERO episodes:", m.total_episodes, "frames:", m.total_frames, "fps:", m.fps)
for k, v in m.features.items():
    print(" ", k, v.get("shape"))
