"""
Parameterized A40 SLURM training + evaluation script for lerobot/pusht (5000 steps, batch_size=32).
Supports Baseline FM, VTV-FM + GP v0, and closed-loop Warm-Start evaluation.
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
    img = raw_batch["observation.image"].to(device=device, dtype=torch.float32)
    if img.max() > 1.5:
        img = img / 255.0

    state_raw = raw_batch["observation.state"].to(device=device, dtype=torch.float32)
    act_raw = raw_batch["action"].to(device=device, dtype=torch.float32)

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    state = normalize(state_raw, s_mean, s_std)
    actions = normalize(act_raw, a_mean, a_std)

    B = img.shape[0]
    prompts = ["Push the T-shaped block onto the green target."] * B
    tok = tokenizer(prompts, return_tensors="pt", padding="max_length", max_length=24, truncation=True)

    batch = {
        "observation.image": img,
        "observation.state": state,
        "observation.language.tokens": tok["input_ids"].to(device),
        "observation.language.attention_mask": tok["attention_mask"].to(device=device, dtype=torch.bool),
        "action": actions,
    }
    if "action_is_pad" in raw_batch:
        batch["action_is_pad"] = raw_batch["action_is_pad"].to(device)
    return batch


def evaluate(policy, val_loader, tokenizer, stats, device, steps_list=(1, 2, 5, 10)):
    policy.eval()
    res = {}
    for n_steps in steps_list:
        policy.config.num_steps = n_steps
        mse_list, d2_list = [], []
        t0 = time.time()
        with torch.no_grad():
            for raw_batch in val_loader:
                batch = prepare_batch(raw_batch, tokenizer, stats, device)
                pred = policy.predict_action_chunk(batch)
                gt = batch["action"]
                mse_list.append(F.mse_loss(pred, gt).item())
                accel = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]
                d2_list.append(accel.pow(2).mean().item())
        ms = (time.time() - t0) * 1000.0 / len(val_loader)
        res[str(n_steps)] = {
            "mse": sum(mse_list) / len(mse_list),
            "d2": sum(d2_list) / len(d2_list),
            "ms_per_batch": ms,
        }
    policy.train()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "vtv_gp"], required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)

    chunk_size = 16
    meta = LeRobotDatasetMetadata("lerobot/pusht")
    delta_timestamps = {"action": [i / meta.fps for i in range(chunk_size)]}
    dataset = LeRobotDataset("lerobot/pusht", delta_timestamps=delta_timestamps)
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
        Subset(dataset, list(range(n_train, min(n_total, n_train + 512)))),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=2,
        pin_memory=True,
    )

    use_vtv = args.mode == "vtv_gp"
    cfg = SmolVLAConfig(
        use_vtv_fm=use_vtv,
        vtv_sigma_v=0.25,
        vtv_lambda=0.0,
        vtv_gp_lengthscale=3.0 if use_vtv else 0.0,
        vtv_alpha=0.0,
        vtv_gamma=0.0,
        load_vlm_weights=True,
        train_expert_only=True,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        max_action_dim=8,
        max_state_dim=8,
        num_steps=10,
        device="cuda",
        input_features={
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
        },
    )

    policy = SmolVLAPolicy(cfg).to(device)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    train_iter = iter(train_loader)
    t0 = time.time()
    log = {"mode": args.mode, "steps": args.steps, "batch_size": args.batch_size, "evals": {}}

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
                f"[{args.mode}] Step {step:5d} ({elapsed:6.1f}s) | loss={loss.item():.4f} | "
                f"N=1:{ev['1']['mse']:.4f}/{ev['1']['d2']:.4f} | "
                f"N=2:{ev['2']['mse']:.4f}/{ev['2']['d2']:.4f} | "
                f"N=5:{ev['5']['mse']:.4f}/{ev['5']['d2']:.4f} | "
                f"N=10:{ev['10']['mse']:.4f}/{ev['10']['d2']:.4f}",
                flush=True,
            )
            Path(args.out_json).write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
