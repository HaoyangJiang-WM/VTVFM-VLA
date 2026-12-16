"""
Longer training comparison (1200 steps with eval checkpoints at 300, 600, 900, 1200)
on lerobot/pusht (RTX 4090):
- Baseline FM (1st-order)
- VTV-FM + GP v0 (L=3.0, sigma_v=0.25)
"""
import time
import torch
import torch.nn.functional as F

from benchmark_pusht_vtvfm import build_dataloader, prepare_batch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def eval_policy(policy, val_loader, tokenizer, stats, device, steps_list=(1, 2, 5, 10)):
    policy.eval()
    res = {}
    for n_steps in steps_list:
        policy.config.num_steps = n_steps
        mse_list, d2_list = [], []
        with torch.no_grad():
            for raw_batch in val_loader:
                batch = prepare_batch(raw_batch, tokenizer, stats, device)
                pred = policy.predict_action_chunk(batch)
                gt = batch["action"]
                mse_list.append(F.mse_loss(pred, gt).item())
                accel = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]
                d2_list.append(accel.pow(2).mean().item())
        res[n_steps] = (sum(mse_list) / len(mse_list), sum(d2_list) / len(d2_list))
    policy.train()
    return res


def train_and_track(use_vtv_fm: bool, meta, train_loader, val_loader, device, total_steps: int = 1200):
    name = "VTV-FM + GP v0 (L=3.0, sv=0.25)" if use_vtv_fm else "Baseline FM (1st-order)"
    print(f"\n{'='*68}\nTraining {name} for {total_steps} steps\n{'='*68}", flush=True)
    torch.manual_seed(42)

    chunk_size = 16
    cfg = SmolVLAConfig(
        use_vtv_fm=use_vtv_fm,
        vtv_sigma_v=0.25,
        vtv_lambda=0.0,
        vtv_gp_lengthscale=3.0 if use_vtv_fm else 0.0,
        vtv_alpha=0.0,
        vtv_gamma=0.0,
        load_vlm_weights=True,
        train_expert_only=True,
        chunk_size=chunk_size,
        n_action_steps=chunk_size,
        max_action_dim=8,
        max_state_dim=8,
        num_steps=10,
        device=str(device),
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=3e-5)

    policy.train()
    train_iter = iter(train_loader)
    t0 = time.time()
    history = {}

    for step in range(1, total_steps + 1):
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

        if step % 300 == 0:
            ev = eval_policy(policy, val_loader, tokenizer, meta.stats, device, steps_list=(2, 5, 10))
            history[step] = ev
            elapsed = time.time() - t0
            print(
                f"[{name}] Step {step:4d} ({elapsed:5.1f}s) | train_loss={loss.item():.4f} | "
                f"N=2: {ev[2][0]:.4f}/{ev[2][1]:.4f} | "
                f"N=5: {ev[5][0]:.4f}/{ev[5][1]:.4f} | "
                f"N=10: {ev[10][0]:.4f}/{ev[10][1]:.4f}",
                flush=True,
            )

    return history


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, train_loader, val_loader = build_dataloader("lerobot/pusht", chunk_size=16, batch_size=16)

    base_hist = train_and_track(False, meta, train_loader, val_loader, device, total_steps=1200)
    vtv_hist = train_and_track(True, meta, train_loader, val_loader, device, total_steps=1200)

    print("\n" + "=" * 78)
    print("1200-STEP LEARNING CURVE SUMMARY (Val MSE / Smoothness d2 at N=5, N=10)")
    print("=" * 78)
    for step in (300, 600, 900, 1200):
        b5, b10 = base_hist[step][5], base_hist[step][10]
        v5, v10 = vtv_hist[step][5], vtv_hist[step][10]
        print(
            f"Step {step:4d} | Base N=5: {b5[0]:.4f}/{b5[1]:.4f} | VTV N=5: {v5[0]:.4f}/{v5[1]:.4f} | "
            f"Base N=10: {b10[0]:.4f}/{b10[1]:.4f} | VTV N=10: {v10[0]:.4f}/{v10[1]:.4f}"
        )


if __name__ == "__main__":
    main()
