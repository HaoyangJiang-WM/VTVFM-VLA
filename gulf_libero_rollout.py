"""
LIBERO 7-DOF + Gripper Dual-Camera Benchmark (HuggingFaceVLA/libero):
Compares:
- Baseline FM (1st-order)
- Scheme A: Hermite GP (v0, v1 ~ GP, x1-pred, Hybrid gripper=(6,))
- Scheme B: VTV Stochastic (VTV variational drift + interior Brownian bridge, x1-pred, Hybrid gripper=(6,))
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std.clamp_min(1e-6)


def prepare_batch(raw_batch, tokenizer, stats, device):
    img1 = raw_batch["observation.images.image"].to(device=device, dtype=torch.float32)
    img2 = raw_batch["observation.images.image2"].to(device=device, dtype=torch.float32)
    if img1.max() > 1.5:
        img1 = img1 / 255.0
    if img2.max() > 1.5:
        img2 = img2 / 255.0

    state_raw = raw_batch["observation.state"].to(device=device, dtype=torch.float32)
    act_raw = raw_batch["action"].to(device=device, dtype=torch.float32)

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    state = normalize(state_raw, s_mean, s_std)
    actions = normalize(act_raw, a_mean, a_std)

    B = img1.shape[0]
    prompts = ["Pick up the target object and place it at the goal location."] * B
    tok = tokenizer(prompts, return_tensors="pt", padding="max_length", max_length=24, truncation=True)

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


def eval_static_and_best8(policy, val_loader, tokenizer, stats, device, k_samples: int = 8):
    policy.eval()
    res = {}
    for n_steps in (2, 5, 10):
        policy.config.num_steps = n_steps
        arm_mses, arm_best8, grip_mses, d2_list = [], [], [], []
        with torch.no_grad():
            for raw_batch in val_loader:
                batch = prepare_batch(raw_batch, tokenizer, stats, device)
                gt = batch["action"]
                preds = [policy.predict_action_chunk(batch) for _ in range(k_samples)]
                preds_t = torch.stack(preds, dim=0)  # (K, B, H, 7)

                arm_err = (preds_t[:, :, :, :6] - gt[:, :, :6].unsqueeze(0)).pow(2).mean(dim=(2, 3))  # (K, B)
                arm_mses.append(arm_err.mean().item())
                arm_best8.append(arm_err.min(dim=0).values.mean().item())

                grip_err = (preds_t[0, :, :, 6:] - gt[:, :, 6:]).pow(2).mean().item()
                grip_mses.append(grip_err)

                accel = preds_t[0, :, 2:, :6] - 2.0 * preds_t[0, :, 1:-1, :6] + preds_t[0, :, :-2, :6]
                d2_list.append(accel.pow(2).mean().item())
        res[str(n_steps)] = {
            "arm_mse": sum(arm_mses) / len(arm_mses),
            "arm_best8": sum(arm_best8) / len(arm_best8),
            "grip_mse": sum(grip_mses) / len(grip_mses),
            "arm_d2": sum(d2_list) / len(d2_list),
        }
    policy.train()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "scheme_a", "scheme_b"], required=True)
    parser.add_argument("--lam", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)

    chunk_size = 16
    meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    delta_timestamps = {"action": [i / meta.fps for i in range(chunk_size)]}
    # Use first 120 episodes (~19k frames) for fast download and balanced training/val split
    dataset = LeRobotDataset("HuggingFaceVLA/libero", episodes=list(range(120)), delta_timestamps=delta_timestamps)
    n_total = len(dataset)
    n_train = int(n_total * 0.85)

    train_loader = DataLoader(
        Subset(dataset, list(range(0, n_train))),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(dataset, list(range(n_train, min(n_total, n_train + 256)))),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=2,
    )

    if args.mode == "baseline":
        cfg_kwargs = dict(use_vtv_fm=False)
    elif args.mode == "scheme_a":
        cfg_kwargs = dict(
            use_vtv_fm=True,
            vtv_sigma_v=1.0,
            vtv_gp_lengthscale=3.0,
            vtv_first_order_dims=(6,),
            vtv_v_dropout=0.0,
            vtv_pred_type="x1",
            vtv_bridge_mode="hermite_gp",
        )
    else:
        cfg_kwargs = dict(
            use_vtv_fm=True,
            vtv_sigma_v=0.5,
            vtv_lambda=args.lam,
            vtv_gp_lengthscale=3.0,
            vtv_first_order_dims=(6,),
            vtv_v_dropout=0.0,
            vtv_pred_type="x1",
            vtv_bridge_mode="vtv_stochastic",
            vtv_stoch_sigma=1.0,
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
        batch = prepare_batch(raw_batch, tokenizer, meta.stats, device)
        optimizer.zero_grad()
        loss, _ = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        if step % 1000 == 0:
            print(f"[LIBERO {args.mode}] Step {step}/{args.steps} ({time.time()-t0:.1f}s) | loss={loss.item():.4f}", flush=True)

    res = eval_static_and_best8(policy, val_loader, tokenizer, meta.stats, device, k_samples=8)
    out = {"mode": args.mode, "steps": args.steps, "results": res}
    print(f"[LIBERO {args.mode}] FINAL: {json.dumps(out)}", flush=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
