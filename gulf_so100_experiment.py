"""
Real 6-DOF + Gripper Dual-Camera Robot Dataset Experiment (lerobot/svla_so100_pickplace):
Tests:
- #2 Hybrid Manifold Decoupling: Arm joints (0..4) 2nd-order VTV-FM + GP v0, Gripper (5) 1st-order FM
- #5 Receding-Horizon Warm-Start: Cross-chunk continuity jump with vs without prev_chunk_left_over v0 warm-start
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
    top = raw_batch["observation.images.top"].to(device=device, dtype=torch.float32)
    wrist = raw_batch["observation.images.wrist"].to(device=device, dtype=torch.float32)
    if top.max() > 1.5:
        top = top / 255.0
    if wrist.max() > 1.5:
        wrist = wrist / 255.0

    # Resize to 256x256 for fast A40 throughput while preserving dual-view features
    top = F.interpolate(top, size=(256, 256), mode="bilinear", align_corners=False)
    wrist = F.interpolate(wrist, size=(256, 256), mode="bilinear", align_corners=False)

    state_raw = raw_batch["observation.state"].to(device=device, dtype=torch.float32)
    act_raw = raw_batch["action"].to(device=device, dtype=torch.float32)

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    state = normalize(state_raw, s_mean, s_std)
    actions = normalize(act_raw, a_mean, a_std)

    B = top.shape[0]
    prompts = ["Pick up the object and place it into the target box."] * B
    tok = tokenizer(prompts, return_tensors="pt", padding="max_length", max_length=24, truncation=True)

    batch = {
        "observation.images.top": top,
        "observation.images.wrist": wrist,
        "observation.state": state,
        "observation.language.tokens": tok["input_ids"].to(device),
        "observation.language.attention_mask": tok["attention_mask"].to(device=device, dtype=torch.bool),
        "action": actions,
    }
    if "action_is_pad" in raw_batch:
        batch["action_is_pad"] = raw_batch["action_is_pad"].to(device)
    return batch


def evaluate(policy, val_loader, tokenizer, stats, device, steps_list=(2, 5, 10)):
    policy.eval()
    res = {}
    for n_steps in steps_list:
        policy.config.num_steps = n_steps
        arm_mse_list, grip_mse_list, arm_d2_list = [], [], []
        with torch.no_grad():
            for raw_batch in val_loader:
                batch = prepare_batch(raw_batch, tokenizer, stats, device)
                pred = policy.predict_action_chunk(batch)  # (B, H, 6)
                gt = batch["action"]
                arm_mse_list.append(F.mse_loss(pred[:, :, :5], gt[:, :, :5]).item())
                grip_mse_list.append(F.mse_loss(pred[:, :, 5:], gt[:, :, 5:]).item())
                accel = pred[:, 2:, :5] - 2.0 * pred[:, 1:-1, :5] + pred[:, :-2, :5]
                arm_d2_list.append(accel.pow(2).mean().item())
        res[str(n_steps)] = {
            "arm_mse": sum(arm_mse_list) / len(arm_mse_list),
            "grip_mse": sum(grip_mse_list) / len(grip_mse_list),
            "arm_d2": sum(arm_d2_list) / len(arm_d2_list),
        }
    policy.train()
    return res


def evaluate_warmstart(policy, val_dataset, tokenizer, stats, device, stride: int = 10, n_pairs: int = 20):
    """Test #5: Receding-horizon cross-chunk continuity jump with vs without v0 warm-start."""
    if not policy.config.use_vtv_fm:
        return {}
    policy.eval()
    policy.config.num_steps = 5
    orig_gain = policy.config.vtv_warm_start_gain

    def run_pass(gain: float):
        policy.config.vtv_warm_start_gain = gain
        jumps = []
        mses = []
        with torch.no_grad():
            for i in range(0, min(len(val_dataset) - stride, n_pairs * stride), stride):
                b1 = prepare_batch({k: v.unsqueeze(0) if torch.is_tensor(v) else [v] for k, v in val_dataset[i].items()}, tokenizer, stats, device)
                b2 = prepare_batch({k: v.unsqueeze(0) if torch.is_tensor(v) else [v] for k, v in val_dataset[i + stride].items()}, tokenizer, stats, device)
                c1 = policy.predict_action_chunk(b1)  # (1, H, 6)
                leftover = c1[:, stride:, :]  # (1, H-stride, 6)
                # Pad to max_action_dim for sample_actions
                pad_left = torch.zeros(1, leftover.shape[1], policy.config.max_action_dim, device=device, dtype=leftover.dtype)
                pad_left[:, :, :6] = leftover
                c2 = policy.predict_action_chunk(b2, prev_chunk_left_over=pad_left)
                jump = (c2[:, 0, :5] - c1[:, stride, :5]).pow(2).mean().item()
                jumps.append(jump)
                mses.append(F.mse_loss(c2[:, :, :5], b2["action"][:, :, :5]).item())
        return {"cross_chunk_jump": sum(jumps) / len(jumps), "arm_mse": sum(mses) / len(mses)}

    no_ws = run_pass(0.0)
    with_ws = run_pass(0.4)
    policy.config.vtv_warm_start_gain = orig_gain
    policy.train()
    return {"no_warmstart": no_ws, "with_warmstart_0.4": with_ws}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "vtv_full2", "vtv_hybrid"], required=True)
    parser.add_argument("--sigma_v", type=float, default=0.25)
    parser.add_argument("--v_dropout", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)

    chunk_size = 30  # 1.0s at 30Hz
    meta = LeRobotDatasetMetadata("lerobot/svla_so100_pickplace")
    delta_timestamps = {"action": [i / meta.fps for i in range(chunk_size)]}
    dataset = LeRobotDataset("lerobot/svla_so100_pickplace", delta_timestamps=delta_timestamps)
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
    val_subset = Subset(dataset, list(range(n_train, min(n_total, n_train + 256))))
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=2)

    use_vtv = args.mode in ("vtv_full2", "vtv_hybrid")
    fo_dims = (5,) if args.mode == "vtv_hybrid" else ()

    cfg = SmolVLAConfig(
        use_vtv_fm=use_vtv,
        vtv_sigma_v=args.sigma_v,
        vtv_lambda=0.0,
        vtv_gp_lengthscale=4.0 if (use_vtv and args.sigma_v > 0.0) else 0.0,
        vtv_first_order_dims=fo_dims,
        vtv_warm_start_gain=0.4,
        vtv_v_dropout=args.v_dropout,
        load_vlm_weights=True,
        train_expert_only=True,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        max_action_dim=8,
        max_state_dim=8,
        num_steps=10,
        device="cuda",
        input_features={
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(6,)),
        },
    )

    policy = SmolVLAPolicy(cfg).to(device)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    train_iter = iter(train_loader)
    t0 = time.time()
    log = {"mode": args.mode, "steps": args.steps, "evals": {}}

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

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(policy, val_loader, tokenizer, meta.stats, device)
            log["evals"][str(step)] = ev
            elapsed = time.time() - t0
            print(
                f"[{args.mode}] Step {step:4d} ({elapsed:6.1f}s) | loss={loss.item():.4f} | "
                f"N=5 arm:{ev['5']['arm_mse']:.4f}/grip:{ev['5']['grip_mse']:.4f}/d2:{ev['5']['arm_d2']:.4f} | "
                f"N=10 arm:{ev['10']['arm_mse']:.4f}/grip:{ev['10']['grip_mse']:.4f}/d2:{ev['10']['arm_d2']:.4f}",
                flush=True,
            )
            if step == args.steps and use_vtv:
                ws = evaluate_warmstart(policy, val_subset, tokenizer, meta.stats, device)
                log["warmstart"] = ws
                print(f"[{args.mode}] Warm-Start (#5): {ws}", flush=True)
            Path(args.out_json).write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
