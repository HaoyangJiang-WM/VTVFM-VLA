# VTVFM-VLA: Variational Terminal-Velocity Flow Matching for Vision-Language-Action Models

2nd-order **Stochastic Bolza Variational Flow Matching (Scheme B)** integrated into HuggingFace LeRobot's **SmolVLA**, outperforming 1st-order Flow Matching and 5 classic robotics baselines (`ACT`, `Diffusion Policy`, `VQ-BeT`, `pi0.5`, `SmolVLA 1st-Order`) on 3D bimanual manipulation (`ALOHA Sim`) and `LIBERO`.

<p align="center">
  <img src="assets/aloha_compare_base_vs_vtv.gif" alt="ALOHA Baseline vs VTV-FM Scheme B" width="720"/>
</p>

## Key Innovations
1. **Bolza Variational Bridge ($\lambda > 0$, breaking $a(1)=0$)**: Replaces vanilla VTV-FM's zero terminal acceleration ($a(1)=0$) with generalized transversality $a(1) = -\lambda v(1)$, restoring terminal braking/corrective control (`20.0%` $\to$ `40.0%` ALOHA success rate).
2. **Interior Brownian-Bridge Velocity Diffusion (Scheme B)**: Injects $\sigma_{\text{stoch}}\sqrt{t(1-t)}\,\varepsilon_{\text{GP}}$ into $v_t$ while keeping $x_t$ exact, eliminating 2nd-order velocity shortcut leakage from first principles with zero `v_t-Dropout`.
3. **Dual-Time-Axis GP Prior & Product-Manifold Decoupling**: Horizon-smooth Gaussian Process $v_0$ prevents physical-time oscillation on arm joints (`arm_d2` reduced by up to 70%–83%), while keeping discrete grippers on 1st-order straight-line FM.
4. **Scale-Invariant $x_1$ Receding-Horizon Re-Anchoring**: Closed-form analytic Bolza step update with $\lambda_{\text{eff}} = \lambda(1-t)$ — **no RK2 double-forward**, adding only **+4.7% latency** over 1st-order SmolVLA (`631 ms` vs `603 ms` at `N=5` on RTX 4090).

See [THEORY.md](THEORY.md) for complete mathematical derivations and proofs.

---

## Experimental Results

### 1. ALOHA Sim (`lerobot/aloha_sim_transfer_cube_human`, 15-Episode MuJoCo Closed-Loop)

| Category | Method / Config | Steps | `mean_max_reward` | `success_rate` | `arm_d2` (Jerk) |
|---|---|---:|---:|---:|---:|
| Paper Baseline | **ACT** (RSS 2023, `exec=25`) | 3k | 1.9333 | 26.7% (4/15) | 0.00025 |
| Paper Baseline | **ACT** (RSS 2023, `exec=15`) | 6k | 1.2000 | 6.7% (1/15) | 0.00014 |
| Paper Baseline | **Diffusion Policy** (RSS 2023, DDIM-10) | 3k | 0.0000 | 0.0% (0/15) | 0.00417 |
| Paper Baseline | **VQ-BeT** (RSS 2024, `exec=15`) | 3k | 1.8667 | 6.7% (1/15) | 0.00691 |
| Paper Baseline | **$\pi_{0.5}$** (`lerobot/pi05_base`, 3.3B VLA) | 3k | 1.5333 | 0.0% (0/15) | 0.00024 |
| Paper Baseline | **SmolVLA 1st-Order FM** (`exec=25, N=5`) | 3k | 2.2667 | 26.7% (4/15) | 0.00279 |
| Paper Baseline | **SmolVLA 1st-Order FM** (`exec=15, N=10`) | 6k | 2.1333 | 20.0% (3/15) | 0.00185 |
| Ours | Scheme A (`hermite_gp` + `x1` + Hybrid) | 3k | 2.3333 | 26.7% (4/15) | 0.00153 |
| Ours | Scheme B ($\lambda=0$, $a(1)=0$) | 3k | 2.4000 | 20.0% (3/15) | 0.00185 |
| **Ours (Best)** | **Scheme B + Bolza $\lambda=2.0$** ($\sigma_{\text{stoch}}=1.0, \text{exec}=25$) | 3k | **2.6000** | **40.0% (6/15)** | **0.00157** |
| **Ours** | **Scheme B + Bolza $\lambda=5.0$** ($\sigma_{\text{stoch}}=1.0, \text{exec}=25$) | 3k | 2.5333 | **40.0% (6/15)** | **0.00143** |
| **Ours** | **Scheme B + Bolza $\lambda=2.0$** ($\sigma_{\text{stoch}}=0.35, \text{exec}=25$) | 3k | **2.6667** | 33.3% (5/15) | 0.00218 |
| Ours | Scheme B + Bolza $\lambda=5.0$ ($\sigma_{\text{stoch}}=0.35, \text{exec}=25$) | 6k | 2.4667 | 26.7% (4/15) | **0.00059** |

### 2. LIBERO Few-Step Trajectory Quality (3,000 steps)

| Method | `N=2` (`arm_mse` / `best8` / `arm_d2`) | `N=5` (`arm_mse` / `best8` / `arm_d2`) | `N=10` (`arm_mse` / `best8` / `arm_d2`) |
|---|---|---|---|
| **Baseline (1st-Order)** | 0.2982 / 0.2802 / 0.01344 | 0.2947 / 0.2642 / 0.01335 | 0.2993 / 0.2622 / 0.01910 |
| **Scheme A** | **0.2824** / **0.2486** / **0.00401 (-70%)** | 0.2966 / **0.2387** / **0.00738** | **0.2962** / **0.2396** / **0.01387** |
| **Scheme B ($\lambda=0$)** | 0.2859 / 0.2768 / **0.00452 (-66%)** | 0.2970 / 0.2816 / 0.01385 | 0.3002 / 0.2859 / 0.01849 |

### 3. Inference Latency (RTX 4090, FP32, `batch_size=1`, `chunk_size=50`)
- **ACT**: `170.44 ms/chunk`
- **SmolVLA 1st-Order Baseline (`N=5`)**: `602.79 ms/chunk`
- **SmolVLA VTV-FM Scheme B (`N=5`)**: `631.21 ms/chunk` (**+4.7%**)
- **SmolVLA 1st-Order Baseline (`N=10`)**: `1062.48 ms/chunk`
- **SmolVLA VTV-FM Scheme B (`N=10`)**: `1136.23 ms/chunk` (**+6.9%**)

---

## Repository Structure
- `lerobot/src/lerobot/policies/smolvla/`
  - `vtv_fm_bridge.py`: `SpatioTemporalVariationalBridge` (GP Cholesky $v_0$, Bolza-Sobolev modal solver)
  - `modeling_smolvla.py`: Scheme A / Scheme B training & receding-horizon `x1` inference
  - `configuration_smolvla.py`: VTV-FM hyperparameters
- `gulf_aloha_rollout.py`: ALOHA Sim training + static & MuJoCo closed-loop rollout benchmark
- `gulf_aloha_baselines.py`: Paper baselines (`act`, `diffusion`, `vqbet`, `pi05`)
- `gulf_libero_rollout.py`: LIBERO few-step benchmark
- `results/`: Raw JSON outputs for all experiments
- `assets/`: Rollout comparison GIFs
- `requirements_gulf.txt`: Exact Python environment freeze (`uv pip freeze`)

## Quick Start
```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements_gulf.txt
export PYTHONPATH=$PWD/lerobot/src MUJOCO_GL=egl

# Run winning VTV-FM Scheme B (Bolza lam=2.0) on ALOHA Sim
python gulf_aloha_rollout.py --mode scheme_b --lam 2.0 --stoch_sigma 1.0 --steps 3000 \
  --out_json results/res_aloha_scheme_b_lam2.json --save_gif assets/aloha_scheme_b_lam2.gif
```
