import time, torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.fastwam.configuration_fastwam import FastWAMConfig
from lerobot.policies.fastwam.modeling_fastwam import FastWAMPolicy

t0 = time.time()
cfg = FastWAMConfig(
    action_horizon=16,
    n_action_steps=16,
    freeze_video_expert=True,
    base_model_id=None,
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
cfg.loss["lambda_video"] = 0.0
policy = FastWAMPolicy(cfg).to("cuda")
print(f"Loaded FastWAM in {time.time()-t0:.1f}s, alloc={torch.cuda.max_memory_allocated()/1e9:.2f} GB")
