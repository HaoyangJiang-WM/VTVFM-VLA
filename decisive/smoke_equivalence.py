"""GPU check: the shared sampler reproduces the original Euler and SeqGuide samplers, and zero heads change nothing."""
import torch

from decisive import run as R
from chunk_guide import ChunkProximalGuide, sample_actions_with_guide

dev = torch.device("cuda")
policy, _ = R.load_base("libero_spatial", dev)
R.attach_eb2_to_smolvla(policy.model)
torch.manual_seed(0)
batch = {"observation.images.image": torch.rand(1, 3, 256, 256, device=dev),
         "observation.images.image2": torch.rand(1, 3, 256, 256, device=dev),
         "observation.state": torch.randn(1, 8, device=dev),
         "observation.language.tokens": torch.randint(5, 1000, (1, 32), device=dev),
         "observation.language.attention_mask": torch.ones(1, 32, dtype=torch.bool, device=dev)}
noise, tail = torch.randn(1, 16, 7, device=dev), torch.randn(1, 16, 7, device=dev)
guide = ChunkProximalGuide(**R.P["guide"])
zero = {k: {n: torch.zeros_like(v) for n, v in policy.model.eb2_accel_head.state_dict().items()} for k in ("eb2", "readout")}
out = {a: R.act(policy, batch, a, zero, guide, tail, noise) for a in R.P["arms"]}
im, mk = policy.prepare_images(batch)
args = (im, mk, batch["observation.language.tokens"], batch["observation.language.attention_mask"], policy.prepare_state(batch))
policy.model.config.num_steps = 1
with torch.no_grad():
    old_euler = policy.model.sample_actions(*args, noise=noise)
    old_guide = sample_actions_with_guide(policy.model, *args, guide=guide, prev_tail=tail, noise=noise)
gaps = {"euler": (out["euler"] - old_euler).abs().max(), "seqguide": (out["seqguide"] - old_guide).abs().max(),
        "zero_eb2": (out["eb2"] - out["euler"]).abs().max(), "zero_readout_guide": (out["readout_guide"] - out["seqguide"]).abs().max(),
        "guide_effect": (out["seqguide"] - out["euler"]).abs().max()}
gaps = {k: float(v) for k, v in gaps.items()}
print(gaps)
assert all(v < 1e-3 for k, v in gaps.items() if k != "guide_effect") and gaps["guide_effect"] > 1e-2
print("PASS")
