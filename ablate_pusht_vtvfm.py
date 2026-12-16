"""
Controlled single-component ablation of VTV-FM mechanisms on lerobot/pusht (RTX 4090):
1. VTV-Vanilla (sigma_v=0.25, exact step integrator)
2. + GP Smooth v0 only (gp_lengthscale=3.0)
3. + Bolza Damping & Terminal Reg only (alpha=0.5, lam=2.0)
4. + Spatio-Temporal Modal Coupling only (gamma=0.5)
"""
import torch
from benchmark_pusht_vtvfm import build_dataloader, run_experiment


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, train_loader, val_loader = build_dataloader("lerobot/pusht", chunk_size=16, batch_size=16)

    configs = [
        ("1. VTV-Vanilla (sigma_v=0.25)", dict(vtv_sigma_v=0.25, vtv_lambda=0.0, vtv_gp_lengthscale=0.0, vtv_alpha=0.0, vtv_gamma=0.0)),
        ("2. + GP v0 only (L=3.0)",       dict(vtv_sigma_v=0.25, vtv_lambda=0.0, vtv_gp_lengthscale=3.0, vtv_alpha=0.0, vtv_gamma=0.0)),
        ("3. + Bolza only (a=0.5,l=2)",   dict(vtv_sigma_v=0.25, vtv_lambda=2.0, vtv_gp_lengthscale=0.0, vtv_alpha=0.5, vtv_gamma=0.0)),
        ("4. + Modal only (gamma=0.5)",   dict(vtv_sigma_v=0.25, vtv_lambda=0.0, vtv_gp_lengthscale=0.0, vtv_alpha=0.0, vtv_gamma=0.5)),
    ]

    all_res = {}
    for label, kwargs in configs:
        all_res[label] = run_experiment(True, meta, train_loader, val_loader, device, train_steps=200, **kwargs)

    print("\n" + "=" * 78)
    print("SINGLE-COMPONENT ABLATION SUMMARY (lerobot/pusht, 200 steps, sigma_v=0.25)")
    print("=" * 78)
    for n in (1, 2, 5, 10):
        print(f"\n--- Sampling Steps N = {n} ---")
        print(f"{'Variant':<32} | {'Val MSE':<10} | {'Smoothness(d2)':<14} | {'ms/batch':<10}")
        print("-" * 74)
        for label, _ in configs:
            mse, d2, ms = all_res[label][n]
            print(f"{label:<32} | {mse:<10.4f} | {d2:<14.5f} | {ms:<10.1f}")


if __name__ == "__main__":
    main()
