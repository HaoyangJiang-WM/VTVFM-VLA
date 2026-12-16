"""
Verify VTV-FM integration in HuggingFace LeRobot's SmolVLA on RTX 4090.
Tests both training (forward_loss) and inference (sample_actions) with use_vtv_fm=True.
"""
import time
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def make_dummy_batch(batch_size: int, chunk_size: int, action_dim: int, state_dim: int, device: torch.device):
    # Fixed multimodal observation + structured action chunk target
    img = torch.randn(batch_size, 3, 256, 256, device=device)
    state = torch.randn(batch_size, state_dim, device=device)
    lang_tokens = torch.ones(batch_size, 16, dtype=torch.long, device=device)
    lang_masks = torch.ones(batch_size, 16, dtype=torch.bool, device=device)

    # Smooth sinusoidal target action chunk conditioned on state
    t_grid = torch.linspace(0, 1, chunk_size, device=device)[None, :, None]
    actions = torch.sin(2.0 * torch.pi * t_grid + state[:, None, :action_dim]) * 0.5

    return {
        "observation.images.top": img,
        "observation.state": state,
        "observation.language.tokens": lang_tokens,
        "observation.language.attention_mask": lang_masks,
        "action": actions,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    action_dim = 6
    state_dim = 6
    chunk_size = 16

    cfg = SmolVLAConfig(
        use_vtv_fm=True,
        vtv_sigma_v=1.0,
        load_vlm_weights=False,
        train_expert_only=True,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        max_action_dim=8,
        max_state_dim=8,
        num_steps=10,
        device=str(device),
        input_features={
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
        },
    )

    policy = SmolVLAPolicy(cfg).to(device)
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in policy.parameters())
    num_trainable = sum(p.numel() for p in trainable_params)
    print(f"SmolVLA (VTV-FM) initialized: total={total_params/1e6:.2f}M, trainable={num_trainable/1e6:.2f}M")

    optimizer = torch.optim.AdamW(trainable_params, lr=3e-4)
    batch = make_dummy_batch(batch_size=4, chunk_size=chunk_size, action_dim=action_dim, state_dim=state_dim, device=device)

    policy.train()
    losses = []
    t0 = time.time()
    for step in range(1, 21):
        optimizer.zero_grad()
        loss, loss_dict = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        losses.append(loss.item())
        if step in (1, 5, 10, 15, 20):
            print(f"Step {step:2d} | VTV-FM loss = {loss.item():.5f}")

    elapsed = time.time() - t0
    print(f"20 training steps finished in {elapsed:.2f}s (loss {losses[0]:.5f} -> {losses[-1]:.5f})")

    policy.eval()
    with torch.no_grad():
        pred_chunk = policy.predict_action_chunk(batch)
    print(f"Sampled action chunk shape: {tuple(pred_chunk.shape)}, finite={torch.isfinite(pred_chunk).all().item()}")
    assert pred_chunk.shape == (4, chunk_size, action_dim), f"Unexpected shape: {pred_chunk.shape}"
    assert torch.isfinite(pred_chunk).all(), "NaN or Inf detected in sampled actions!"
    print("SUCCESS: SmolVLA + VTV-FM training and Symplectic Euler sampling verified!")


if __name__ == "__main__":
    main()
