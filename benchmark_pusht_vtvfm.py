"""
Real-dataset benchmark on lerobot/pusht (RTX 4090):
Compares Baseline 1st-order Flow Matching (use_vtv_fm=False)
vs. VTV-FM (use_vtv_fm=True) in SmolVLA.
"""
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def build_dataloader(dataset_id: str = "lerobot/pusht", chunk_size: int = 16, batch_size: int = 16):
    meta = LeRobotDatasetMetadata(dataset_id)
    fps = meta.fps
    delta_timestamps = {
        "action": [i / fps for i in range(chunk_size)],
    }
    dataset = LeRobotDataset(dataset_id, delta_timestamps=delta_timestamps)
    n_total = len(dataset)
    n_train = int(n_total * 0.8)

    train_ds = Subset(dataset, list(range(0, n_train)))
    val_ds = Subset(dataset, list(range(n_train, min(n_total, n_train + 256))))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    return meta, train_loader, val_loader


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


def run_experiment(
    use_vtv_fm: bool,
    meta,
    train_loader,
    val_loader,
    device,
    train_steps: int = 200,
    vtv_sigma_v: float = 0.5,
    vtv_lambda: float = 0.0,
    vtv_gp_lengthscale: float = 0.0,
    vtv_alpha: float = 0.0,
    vtv_gamma: float = 0.0,
):
    if not use_vtv_fm:
        name = "Baseline FM (1st-order)"
    elif vtv_gp_lengthscale > 0.0 or vtv_alpha > 0.0 or vtv_gamma > 0.0:
        name = f"VTV-4in1 (GP={vtv_gp_lengthscale}, a={vtv_alpha}, g={vtv_gamma}, lam={vtv_lambda})"
    elif vtv_lambda > 0.0:
        name = f"VTV-FM (lam={vtv_lambda}, a(1)!=0)"
    else:
        name = "VTV-FM (lam=0, a(1)=0)"
    print(f"\n{'='*60}\nRunning: {name}\n{'='*60}")
    torch.manual_seed(42)

    chunk_size = 16
    cfg = SmolVLAConfig(
        use_vtv_fm=use_vtv_fm,
        vtv_sigma_v=vtv_sigma_v,
        vtv_lambda=vtv_lambda,
        vtv_gp_lengthscale=vtv_gp_lengthscale,
        vtv_alpha=vtv_alpha,
        vtv_gamma=vtv_gamma,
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

    policy.train()
    train_iter = iter(train_loader)
    t0 = time.time()
    loss_hist = []
    for step in range(1, train_steps + 1):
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
        loss_hist.append(loss.item())
        if step in (1, 50, 100, 150, 200):
            avg_recent = sum(loss_hist[-10:]) / len(loss_hist[-10:])
            print(f"[{name}] Step {step:3d}/{train_steps} | loss={loss.item():.4f} (avg10={avg_recent:.4f})")

    train_time = time.time() - t0
    print(f"[{name}] Training done in {train_time:.1f}s")

    # Evaluate across ODE steps N = 1, 2, 5, 10
    policy.eval()
    results = {}
    for n_steps in (1, 2, 5, 10):
        policy.config.num_steps = n_steps
        mse_list = []
        jerk_list = []
        t_eval0 = time.time()
        with torch.no_grad():
            for raw_batch in val_loader:
                batch = prepare_batch(raw_batch, tokenizer, meta.stats, device)
                pred = policy.predict_action_chunk(batch)  # (B, H, 2)
                gt = batch["action"]
                mse = F.mse_loss(pred, gt).item()
                # Smoothness: 2nd-order finite difference along horizon
                accel = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]
                jerk = accel.pow(2).mean().item()
                mse_list.append(mse)
                jerk_list.append(jerk)
        eval_ms = (time.time() - t_eval0) * 1000.0 / len(val_loader)
        results[n_steps] = (
            sum(mse_list) / len(mse_list),
            sum(jerk_list) / len(jerk_list),
            eval_ms,
        )
        print(f"[{name}] Eval N={n_steps:2d} | Val MSE={results[n_steps][0]:.4f} | Smoothness(d2)={results[n_steps][1]:.5f} | {eval_ms:.1f} ms/batch")

    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading lerobot/pusht dataset...")
    meta, train_loader, val_loader = build_dataloader("lerobot/pusht", chunk_size=16, batch_size=16)
    print(f"Dataset loaded: train_batches={len(train_loader)}, val_batches={len(val_loader)}")

    base_res = run_experiment(False, meta, train_loader, val_loader, device, train_steps=200)
    vtv4_res = run_experiment(
        True,
        meta,
        train_loader,
        val_loader,
        device,
        train_steps=200,
        vtv_sigma_v=0.25,
        vtv_lambda=2.0,
        vtv_gp_lengthscale=3.0,
        vtv_alpha=0.5,
        vtv_gamma=0.5,
    )

    print("\n" + "=" * 72)
    print("SUMMARY: lerobot/pusht (200 steps, Baseline FM vs 4-in-1 VTV-FM)")
    print("=" * 72)
    print(f"{'Steps N':<8} | {'Base MSE':<10} | {'VTV-4in1 MSE':<12} | {'Base d2':<9} | {'VTV-4in1 d2':<11}")
    print("-" * 72)
    for n in (1, 2, 5, 10):
        bm, bj, _ = base_res[n]
        vm, vj, _ = vtv4_res[n]
        print(f"{n:<8} | {bm:<10.4f} | {vm:<12.4f} | {bj:<9.5f} | {vj:<11.5f}")


if __name__ == "__main__":
    main()
