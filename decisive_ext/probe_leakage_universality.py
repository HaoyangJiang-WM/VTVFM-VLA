#!/usr/bin/env python3
"""
Held-Out Offline Universality, White-Noise Leakage Spectrum, Closed-Form Ridge Additivity,
Theorem 4 A-Priori SeqGuide Criterion, and LIBERO-Goal Task-0 Audit
(`decisive_ext/probe_leakage_universality.py`).

Tests the Conditional-Mean & White-Noise Leakage Framework on STRICTLY HELD-OUT observations
(0 overlap with any head-training frame) across all three model/morphology regimes:
  1. 450M SmolVLA 7-DoF LIBERO (`H = 16`, theoretical i.i.d. white-noise ratio 6*(H-2)/H = 5.250)
  2. 450M SmolVLA 14-DoF Bimanual ALOHA (`H = 50`, theoretical white-noise ratio 6*(H-2)/H = 5.760)
  3. 6B FastWAM Video WAM (`H = 32`, theoretical white-noise ratio 6*(H-2)/H = 5.625)

Never modifies `decisive/`, `results/decisive/`, `eb2_fm.py`, or `chunk_guide.py`.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "LIBERO_repo")]
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chunk_guide import ChunkProximalGuide
from decisive.protocol import PROTOCOL as P, protocol_hash, stable_seed
from decisive.run import ARM_DIMS, load_base, load_data
from eb2_fm import ZeroInitEulerianHead, _fused_eb2_pass, attach_eb2_to_smolvla
from eval_universal_vla import prepare_aloha_batch, prepare_libero_batch


class TemporalChunkHead(nn.Module):
    """Lightweight chunk-wide temporal-mixing head (~12K params) seeing the entire H-step sequence."""

    def __init__(self, hidden_size: int, action_dim: int, horizon: int = 16, bottleneck: int = 16, exempt_dims=(6,)):
        super().__init__()
        self.down = nn.Linear(hidden_size, bottleneck)
        self.norm = nn.LayerNorm(bottleneck)
        self.time_mix = nn.Linear(horizon, horizon)
        self.out = nn.Linear(bottleneck, action_dim)
        self.exempt_dims = tuple(exempt_dims)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, H, d_h) or (H, d_h)
        squeeze = False
        if h.ndim == 2:
            h = h.unsqueeze(0)
            squeeze = True
        z = F.silu(self.norm(self.down(h)))
        z_t = self.time_mix(z.transpose(1, 2)).transpose(1, 2)
        out = self.out(z + z_t)
        for d in self.exempt_dims:
            if d < out.shape[-1]:
                out = out.clone()
                out[:, :, d] = 0.0
        return out[0] if squeeze else out


def second_diff_matrix(H: int, device: torch.device) -> torch.Tensor:
    D2 = torch.zeros((H - 2, H), device=device, dtype=torch.float32)
    for i in range(H - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0
    return D2


def analyze_predictions(pred_nkhd: torch.Tensor, demo_nhd: torch.Tensor, arm_dims: list[int]) -> dict:
    """
    pred_nkhd: (N_obs, K_noise, H, D)
    demo_nhd:  (N_obs, H, D)
    Computes exact Bessel-corrected variance, D2 roughness decomposition, roughness ratio, and MSE.
    """
    p = pred_nkhd[:, :, :, arm_dims].float()
    a = demo_nhd[:, :, arm_dims].float()
    N, K, H, d = p.shape
    D2 = second_diff_matrix(H, p.device)

    # Mean across K noises for each observation: (N, H, d)
    p_mean = p.mean(dim=1)
    xi = p - p_mean.unsqueeze(1)  # (N, K, H, d)

    # Apply D2 along H axis: einsum('sh,nkhd->nksd')
    d2_p = torch.einsum("sh,nkhd->nksd", D2, p)
    d2_mean = torch.einsum("sh,nhd->nsd", D2, p_mean)
    d2_xi = torch.einsum("sh,nkhd->nksd", D2, xi)

    bessel = K / float(max(1, K - 1))
    total_rough = float(d2_p.pow(2).sum(dim=(-2, -1)).mean().item())
    mean_rough = float(d2_mean.pow(2).sum(dim=(-2, -1)).mean().item())
    noise_rough = float((bessel * d2_xi.pow(2).sum(dim=(-2, -1)).mean(dim=1)).mean().item())
    noise_var = float((bessel * xi.pow(2).sum(dim=(-2, -1)).mean(dim=1)).mean().item())
    mse_demo = float((p - a.unsqueeze(1)).pow(2).sum(dim=(-2, -1)).mean().item())
    mse_mean_vs_demo = float((p_mean - a).pow(2).sum(dim=(-2, -1)).mean().item())

    ratio = noise_rough / max(1e-12, noise_var)
    share = noise_rough / max(1e-12, total_rough)
    wn_theory = 6.0 * (H - 2) / float(H)
    return {
        "H": H,
        "white_noise_theory_6_Hm2_over_H": round(wn_theory, 4),
        "leakage_roughness_ratio": round(ratio, 4),
        "ratio_pct_of_white_noise": round(100.0 * ratio / wn_theory, 2),
        "noise_share_of_total_roughness_pct": round(100.0 * share, 2),
        "total_roughness": round(total_rough, 5),
        "mean_roughness": round(mean_rough, 5),
        "noise_roughness": round(noise_rough, 5),
        "noise_variance": round(noise_var, 5),
        "mse_vs_demo": round(mse_demo, 5),
        "mse_kmean_vs_demo": round(mse_mean_vs_demo, 5),
    }


def compute_theorem4_criterion(euler_nkhd: torch.Tensor, sg_nkhd: torch.Tensor, demo_nhd: torch.Tensor, arm_dims: list[int]) -> dict:
    """
    Theorem 4 Criterion: C_SG = E[ <a_hat - a, D2^T D2 a_hat> ] = E[ <D2(a_hat - a), D2 a_hat> ].
    Positive C_SG <=> small intra-chunk smoothing strictly reduces MSE against ground-truth actions `a`.
    Also decomposes C_SG = E[||D2 xi||^2] + E[<a_bar - a, K2 a_bar>].
    """
    p = euler_nkhd[:, :, :, arm_dims].float()
    psg = sg_nkhd[:, :, :, arm_dims].float()
    a = demo_nhd[:, :, arm_dims].float()
    N, K, H, d = p.shape
    D2 = second_diff_matrix(H, p.device)

    d2_p = torch.einsum("sh,nkhd->nksd", D2, p)
    d2_a = torch.einsum("sh,nhd->nsd", D2, a).unsqueeze(1)
    per_obs_c = ((d2_p - d2_a) * d2_p).sum(dim=(-2, -1)).mean(dim=1)  # (N,)

    p_bar = p.mean(dim=1)
    xi = p - p_bar.unsqueeze(1)
    d2_xi = torch.einsum("sh,nkhd->nksd", D2, xi)
    d2_bar = torch.einsum("sh,nhd->nsd", D2, p_bar)
    leak_term = d2_xi.pow(2).sum(dim=(-2, -1)).mean().item()
    mean_curv_term = ((d2_bar - d2_a.squeeze(1)) * d2_bar).sum(dim=(-2, -1)).mean().item()

    mse_raw = (p - a.unsqueeze(1)).pow(2).sum(dim=(-2, -1)).mean().item()
    mse_sg = (psg - a.unsqueeze(1)).pow(2).sum(dim=(-2, -1)).mean().item()

    arr = per_obs_c.detach().cpu().numpy()
    rng = np.random.default_rng(42)
    boots = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(5000)]
    ci = np.percentile(boots, [2.5, 97.5])
    return {
        "C_SG_mean": round(float(arr.mean()), 5),
        "C_SG_ci95": [round(float(ci[0]), 5), round(float(ci[1]), 5)],
        "C_SG_positive_obs_frac_pct": round(float((arr > 0).mean() * 100.0), 2),
        "C_SG_leakage_term": round(float(leak_term), 5),
        "C_SG_mean_curvature_term": round(float(mean_curv_term), 5),
        "C_SG_over_MSE": round(float(arr.mean() / max(1e-12, mse_raw)), 4),
        "finite_alpha_MSE_raw": round(float(mse_raw), 5),
        "finite_alpha_MSE_seqguide_smooth": round(float(mse_sg), 5),
        "finite_alpha_delta_MSE": round(float(mse_raw - mse_sg), 5),
        "finite_alpha_delta_MSE_pct": round(float(100.0 * (mse_raw - mse_sg) / max(1e-12, mse_raw)), 2),
    }


def solve_ridge_closed_form(H_feat: torch.Tensor, Y_target: torch.Tensor, rel_gamma: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    """
    H_feat: (M, d_h), Y_target: (M, d_a)
    Solves min_{W, b} sum || H W^T + 1 b^T - Y ||^2 + gamma_eff * ||W||_F^2 in closed form via float64 Cholesky,
    where gamma_eff = rel_gamma * trace(H^T H) / d_h depends ONLY on H_feat (never on Y_target),
    guaranteeing scale invariance across sample sizes M and exact machine-precision linearity in Y_target.
    Returns (W: (d_a, d_h), b: (d_a,)) in float32.
    """
    M, d_h = H_feat.shape
    ones = torch.ones((M, 1), device=H_feat.device, dtype=torch.float64)
    X = torch.cat([H_feat.double(), ones], dim=1)  # (M, d_h + 1)
    Y = Y_target.double()
    XtX = X.t() @ X
    gamma_eff = rel_gamma * float(torch.trace(XtX[:-1, :-1]).item()) / float(d_h)
    reg = torch.eye(d_h + 1, device=H_feat.device, dtype=torch.float64) * max(1e-6, gamma_eff)
    reg[-1, -1] = 1e-8  # unpenalized intercept
    A = XtX + reg
    B = X.t() @ Y
    theta = torch.linalg.solve(A, B)  # (d_h + 1, d_a)
    W = theta[:-1, :].t().float().contiguous()
    b = theta[-1, :].float().contiguous()
    return W, b


@torch.no_grad()
def probe_smolvla_libero(out_dir: Path, device: torch.device, n_obs: int = 64, k_noise: int = 16) -> dict:
    return probe_smolvla_libero_suites(out_dir, device, ["libero_spatial", "libero_goal", "libero_object"], n_obs=n_obs, k_noise=k_noise)


@torch.no_grad()
def probe_smolvla_libero_suites(out_dir: Path, device: torch.device, suites_list: list[str], n_obs: int = 64, k_noise: int = 16) -> dict:
    assert protocol_hash() == "ef07d06ca09d22c0"
    results = {}
    guide_smooth = ChunkProximalGuide(horizon=16, smooth_alpha=0.5, anchor_beta=0.0, anchor_len=0, first_order_dims=(6,), blend=0.5)

    for suite in suites_list:
        t0 = time.time()
        meta, tasks, idx, data = load_data(suite)
        # Build union of ALL training frames ever used in 640-pool or 4800-stream across seeds 0,1,2
        used = set(np.random.default_rng(stable_seed("pool", suite)).choice(idx, size=min(640, len(idx)), replace=False).tolist())
        need = 300 * P["train"]["batch_size"]
        for s in P["train_seeds"]:
            used.update(np.random.default_rng(stable_seed("data", suite, s)).permutation(idx)[:need].tolist())
        heldout_candidates = [i for i in idx if i not in used]
        if len(heldout_candidates) < n_obs:
            raise RuntimeError(f"Not enough held-out frames in {suite}: {len(heldout_candidates)}")
        rng_h = np.random.default_rng(stable_seed("heldout_probe", suite))
        chosen = np.sort(rng_h.choice(heldout_candidates, size=n_obs, replace=False)).tolist()

        policy, _ = load_base(suite, device)
        m = policy.model
        tokenizer = m.vlm_with_expert.processor.tokenizer
        attach_eb2_to_smolvla(m)
        m.eb2_accel_head.proj.weight.zero_()
        m.eb2_accel_head.proj.bias.zero_()

        captured = {}
        hook = m.action_out_proj.register_forward_pre_hook(lambda _, a: captured.__setitem__("h", a[0].detach().float()))

        # Step 1: Fit Closed-Form Ridge (W_cfm, W_2step) + TemporalChunkHead on a 1,024-frame t=1 train subset (strictly inside `used`)
        train_sub_idx = np.sort(np.random.default_rng(stable_seed("ridge_fit", suite)).choice(list(used), size=1024, replace=False)).tolist()
        H_list, Y_cfm_list, Y_2step_list = [], [], []
        H_seq_list, Y_2step_seq_list = [], []
        c_clip = P["train"]["target_clip"]
        for b_start in range(0, len(train_sub_idx), 32):
            batch_items = [data[i] for i in train_sub_idx[b_start : b_start + 32]]
            from torch.utils.data._utils.collate import default_collate
            raw = default_collate(batch_items)
            b = prepare_libero_batch(raw, tasks, tokenizer, meta.stats, device)
            imgs, imasks = policy.prepare_images(b)
            pre = m.embed_prefix(imgs, imasks, b["observation.language.tokens"], b["observation.language.attention_mask"], state=policy.prepare_state(b))
            x0 = b["action"]
            bsz = x0.shape[0]
            g = torch.Generator(device=device).manual_seed(stable_seed("ridge_noise", suite, b_start))
            noise = torch.randn(x0.shape, generator=g, device=device, dtype=torch.float32)
            t1 = torch.ones(bsz, device=device)
            thalf = torch.full((bsz,), 0.5, device=device)
            u1, _ = _fused_eb2_pass(m, *pre, noise, t1)
            h1 = captured["h"].clone()  # (B, 16, 720)
            umid, _ = _fused_eb2_pass(m, *pre, noise - 0.5 * u1, thalf)
            y_cfm = (noise - x0) - u1
            y_2step = 0.5 * (umid - u1).clamp(-c_clip, c_clip)
            H_seq_list.append(h1)
            Y_2step_seq_list.append(y_2step)
            H_list.append(h1.reshape(-1, h1.shape[-1]))
            Y_cfm_list.append(y_cfm.reshape(-1, y_cfm.shape[-1]))
            Y_2step_list.append(y_2step.reshape(-1, y_2step.shape[-1]))

        H_all = torch.cat(H_list, dim=0)
        Y_cfm_all = torch.cat(Y_cfm_list, dim=0)
        Y_2step_all = torch.cat(Y_2step_list, dim=0)
        W_cfm, b_cfm = solve_ridge_closed_form(H_all, Y_cfm_all, rel_gamma=0.05)
        W_2st, b_2st = solve_ridge_closed_form(H_all, Y_2step_all, rel_gamma=0.05)
        W_hyb_direct, b_hyb_direct = solve_ridge_closed_form(H_all, 0.5 * Y_cfm_all + 0.5 * Y_2step_all, rel_gamma=0.05)
        W_cfm[6] = 0.0; b_cfm[6] = 0.0
        W_2st[6] = 0.0; b_2st[6] = 0.0
        W_hyb_direct[6] = 0.0; b_hyb_direct[6] = 0.0

        ridge_lin_err = float((W_hyb_direct - 0.5 * (W_cfm + W_2st)).norm() / W_hyb_direct.norm().clamp_min(1e-12))

        # Check SGD additivity from existing saved Clean 2x2 seed0 checkpoint
        sgd_additivity = {}
        c2x2_p = out_dir / "heads_baselines" / f"{suite}_seed0.pt"
        c2x2_sd = None
        if c2x2_p.exists():
            c2x2_sd = torch.load(c2x2_p, map_location=device, weights_only=True)["heads"]
            w1 = c2x2_sd["c2x2_t1_1st"]["proj.weight"][:6]
            wm = c2x2_sd["c2x2_t1_mid"]["proj.weight"][:6]
            wh = c2x2_sd["c2x2_t1_hyb"]["proj.weight"][:6]
            w_avg = 0.5 * (w1 + wm)
            cos_sgd = float(F.cosine_similarity(wh.flatten(), w_avg.flatten(), dim=0).item())
            rel_sgd = float((wh - w_avg).norm() / wh.norm().clamp_min(1e-12))
            sgd_additivity = {"adamw_cosine_hyb_vs_avg": round(cos_sgd, 5), "adamw_rel_err": round(rel_sgd, 5), "ridge_rel_err": ridge_lin_err}

        # Train TemporalChunkHead (300 steps on cached (H_seq, Y_2step_seq) — takes ~1.5 seconds!)
        H_seq_tr = torch.cat(H_seq_list, dim=0)
        Y_seq_tr = torch.cat(Y_2step_seq_list, dim=0)
        temp_head = TemporalChunkHead(H_seq_tr.shape[-1], Y_seq_tr.shape[-1], horizon=16, bottleneck=16, exempt_dims=(6,)).to(device)
        with torch.enable_grad():
            opt_th = torch.optim.AdamW(temp_head.parameters(), lr=2e-3, weight_decay=1e-3)
            for ep in range(300):
                idx_b = torch.randint(0, H_seq_tr.shape[0], (64,), device=device)
                pred_th = temp_head(H_seq_tr[idx_b])
                loss_th = (pred_th[:, :, :6] - Y_seq_tr[idx_b][:, :, :6]).pow(2).mean()
                opt_th.zero_grad(set_to_none=True)
                loss_th.backward()
                opt_th.step()
        temp_head.eval()

        # Step 2: Evaluate on STRICTLY HELD-OUT observations x K=16 noises
        from torch.utils.data._utils.collate import default_collate
        held_items = [data[i] for i in chosen]
        raw_h = default_collate(held_items)
        bh = prepare_libero_batch(raw_h, tasks, tokenizer, meta.stats, device)
        imgs_h, imasks_h = policy.prepare_images(bh)
        pre_h = m.embed_prefix(imgs_h, imasks_h, bh["observation.language.tokens"], bh["observation.language.attention_mask"], state=policy.prepare_state(bh))
        demo_a = bh["action"]  # (N, 16, 7)

        euler_list, sg_list, true_2st_list, true_mid_list, true_hyb_list, div_list = [], [], [], [], [], []
        ridge_preds = {lam: [] for lam in (0.0, 0.5, 1.0, 1.5, 2.0)}
        solver_ridge_preds = {lam: [] for lam in (0.0, 0.5, 1.0, 1.5, 2.0)}
        temp_mid_list, sgd_mid_list = [], []

        for k in range(k_noise):
            gk = torch.Generator(device=device).manual_seed(stable_seed("probe_k", suite, k))
            nk = torch.randn(demo_a.shape, generator=gk, device=device, dtype=torch.float32)
            u1, _ = _fused_eb2_pass(m, *pre_h, nk, torch.ones(n_obs, device=device))
            hk = captured["h"].clone()  # (N, 16, 720)
            umid, _ = _fused_eb2_pass(m, *pre_h, nk - 0.5 * u1, torch.full((n_obs,), 0.5, device=device))

            a_eul = nk - u1
            a_2st = nk - 0.5 * (u1 + umid)
            a_mid = nk - umid
            a_hyb_true = 0.5 * a_eul + 0.5 * a_2st
            a_sg = guide_smooth.guide_x1(a_eul, prev_tail=None, t_scalar=1.0)

            euler_list.append(a_eul)
            sg_list.append(a_sg)
            true_2st_list.append(a_2st)
            true_mid_list.append(a_mid)
            true_hyb_list.append(a_hyb_true)
            div_list.append(a_2st - a_eul)

            d_cfm = torch.einsum("nhf,af->nha", hk, W_cfm) + b_cfm
            d_2st = torch.einsum("nhf,af->nha", hk, W_2st) + b_2st
            for lam in (0.0, 0.5, 1.0, 1.5, 2.0):
                w_c = max(0.0, 1.0 - lam)
                delta_cal = w_c * d_cfm + lam * d_2st
                ridge_preds[lam].append(nk - (u1 + delta_cal))
                solver_ridge_preds[lam].append(nk - (u1 + lam * d_2st))

            d_temp = temp_head(hk)
            temp_mid_list.append(nk - (u1 + d_temp))

            if c2x2_sd is not None:
                wm_f = c2x2_sd["c2x2_t1_mid"]["proj.weight"].clone(); wm_f[6] = 0.0
                bm_f = c2x2_sd["c2x2_t1_mid"]["proj.bias"].clone(); bm_f[6] = 0.0
                d_sgd = torch.einsum("nhf,af->nha", hk, wm_f) + bm_f
                sgd_mid_list.append(nk - (u1 + d_sgd))

        def stk(lst):
            return torch.stack(lst, dim=1)  # (N, K, H, D)

        eul_t = stk(euler_list)
        sg_t = stk(sg_list)
        D2 = second_diff_matrix(16, device)
        d2_demo = torch.einsum("sh,nhd->nsd", D2, demo_a[:, :, ARM_DIMS])
        demo_centered = demo_a[:, :, ARM_DIMS] - demo_a[:, :, ARM_DIMS].mean(dim=0, keepdim=True)
        demo_rough_ratio = float(d2_demo.pow(2).sum() / demo_centered.pow(2).sum().clamp_min(1e-12))

        suite_res = {
            "n_heldout_obs": n_obs,
            "k_noise": k_noise,
            "demo_roughness": round(float(d2_demo.pow(2).sum(dim=(-2, -1)).mean().item()), 5),
            "demo_roughness_ratio": round(demo_rough_ratio, 4),
            "additivity_check": sgd_additivity,
            "theorem4_seqguide_criterion": compute_theorem4_criterion(eul_t, sg_t, demo_a, ARM_DIMS),
            "predictors": {
                "euler_1step": analyze_predictions(eul_t, demo_a, ARM_DIMS),
                "euler_plus_seqguide_smooth": analyze_predictions(sg_t, demo_a, ARM_DIMS),
                "true_2step_oracle_lam1": analyze_predictions(stk(true_2st_list), demo_a, ARM_DIMS),
                "true_midpoint_oracle_lam2": analyze_predictions(stk(true_mid_list), demo_a, ARM_DIMS),
                "true_hybrid_oracle_lam05": analyze_predictions(stk(true_hyb_list), demo_a, ARM_DIMS),
                "true_2nd_eval_diversity_increment": analyze_predictions(stk(div_list), torch.zeros_like(demo_a), ARM_DIMS),
                "temporal_chunk_head_mid_12K": analyze_predictions(stk(temp_mid_list), demo_a, ARM_DIMS),
            },
            "ridge_calibrated_lambda_sweep": {
                f"lam_{lam:.1f}": analyze_predictions(stk(ridge_preds[lam]), demo_a, ARM_DIMS)
                for lam in (0.0, 0.5, 1.0, 1.5, 2.0)
            },
            "ridge_pure_solver_lambda_sweep": {
                f"lam_{lam:.1f}": analyze_predictions(stk(solver_ridge_preds[lam]), demo_a, ARM_DIMS)
                for lam in (0.0, 0.5, 1.0, 1.5, 2.0)
            },
        }
        if sgd_mid_list:
            suite_res["predictors"]["sgd_linear_head_mid_5K"] = analyze_predictions(stk(sgd_mid_list), demo_a, ARM_DIMS)

        # LIBERO-Goal Per-Task Multimodality & Task-0 Bias Amplification Audit (using meta.episodes, 0 redundant video decodes!)
        if suite == "libero_goal":
            from libero.libero import benchmark
            ts_goal = benchmark.get_benchmark_dict()["libero_goal"]()
            goal_langs = [ts_goal.get_task(ti).language for ti in range(10)]
            held_set = set(heldout_candidates)
            by_task = {t_i: [] for t_i in range(10)}
            eps = meta.episodes
            for a_idx, b_idx, names in zip(eps["dataset_from_index"], eps["dataset_to_index"], eps["tasks"]):
                matched_ti = next((ti for ti, gl in enumerate(goal_langs) if any(gl == nm for nm in names)), None)
                if matched_ti is None or len(by_task[matched_ti]) >= 24:
                    continue
                # Pick evenly spaced held-out frames from this episode
                ep_held = [ii for ii in range(int(a_idx), int(b_idx), 10) if ii in held_set]
                for ii in ep_held:
                    if len(by_task[matched_ti]) < 24:
                        by_task[matched_ti].append(ii)
            goal_tasks = {}
            for ti in range(10):
                items_t = [data[idx_t] for idx_t in by_task[ti]]
                if not items_t:
                    continue
                bt = prepare_libero_batch(default_collate(items_t), tasks, tokenizer, meta.stats, device)
                im_t, imm_t = policy.prepare_images(bt)
                pr_t = m.embed_prefix(im_t, imm_t, bt["observation.language.tokens"], bt["observation.language.attention_mask"], state=policy.prepare_state(bt))
                at = bt["action"]
                nt = at.shape[0]
                e_t, m2_t, rmid_t, rhyb_t = [], [], [], []
                for kk in range(16):
                    gkk = torch.Generator(device=device).manual_seed(stable_seed("goal_task_audit", ti, kk))
                    nkk = torch.randn(at.shape, generator=gkk, device=device)
                    u1_k, _ = _fused_eb2_pass(m, *pr_t, nkk, torch.ones(nt, device=device))
                    hk_t = captured["h"].clone()
                    um_k, _ = _fused_eb2_pass(m, *pr_t, nkk - 0.5 * u1_k, torch.full((nt,), 0.5, device=device))
                    e_t.append(nkk - u1_k)
                    m2_t.append(nkk - um_k)
                    d_c = torch.einsum("nhf,af->nha", hk_t, W_cfm) + b_cfm
                    d_2 = torch.einsum("nhf,af->nha", hk_t, W_2st) + b_2st
                    rmid_t.append(nkk - (u1_k + 2.0 * d_2))
                    rhyb_t.append(nkk - (u1_k + 0.5 * d_c + 0.5 * d_2))
                e_st, m2_st, rmid_st, rhyb_st = stk(e_t), stk(m2_t), stk(rmid_t), stk(rhyb_t)
                # Measure demo action spread across frames of task ti + mean bias amplification
                a_arm = at[:, :, ARM_DIMS]
                e_mean = e_st[:, :, :, ARM_DIMS].mean(dim=1)
                m2_mean = m2_st[:, :, :, ARM_DIMS].mean(dim=1)
                rmid_mean = rmid_st[:, :, :, ARM_DIMS].mean(dim=1)
                rhyb_mean = rhyb_st[:, :, :, ARM_DIMS].mean(dim=1)
                goal_tasks[f"task_{ti}"] = {
                    "n_frames": nt,
                    "demo_inter_frame_var": round(float(a_arm.var(dim=0).sum().item()), 4),
                    "true_mid_diversity_var": round(float((m2_st[:, :, :, ARM_DIMS] - m2_mean.unsqueeze(1)).pow(2).sum(dim=(-2, -1)).mean().item()), 4),
                    "mse_mean_euler": round(float((e_mean - a_arm).pow(2).sum(dim=(-2, -1)).mean().item()), 4),
                    "mse_mean_true_mid": round(float((m2_mean - a_arm).pow(2).sum(dim=(-2, -1)).mean().item()), 4),
                    "mse_mean_linear_mid_lam2": round(float((rmid_mean - a_arm).pow(2).sum(dim=(-2, -1)).mean().item()), 4),
                    "mse_mean_linear_hyb_lam05": round(float((rhyb_mean - a_arm).pow(2).sum(dim=(-2, -1)).mean().item()), 4),
                }
            suite_res["goal_per_task_audit"] = goal_tasks

        hook.remove()
        results[suite] = suite_res
        print(f"[PROBE SmolVLA {suite}] done in {time.time()-t0:.1f}s | Euler ratio={suite_res['predictors']['euler_1step']['leakage_roughness_ratio']} (WN=5.25), TrueMid={suite_res['predictors']['true_midpoint_oracle_lam2']['leakage_roughness_ratio']}, TempHead={suite_res['predictors']['temporal_chunk_head_mid_12K']['leakage_roughness_ratio']}, C_SG={suite_res['theorem4_seqguide_criterion']['C_SG_mean']}", flush=True)
    return results


@torch.no_grad()
def probe_aloha_14dof(out_dir: Path, device: torch.device, n_obs: int = 64, k_noise: int = 16) -> dict:
    from decisive_ext.run_aloha_ext import ALOHA_SUITES, ARM_DIMS_14, CHUNK_SIZE, aloha_head_path, load_aloha_base
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from torch.utils.data._utils.collate import default_collate

    results = {}
    guide_smooth = ChunkProximalGuide(horizon=CHUNK_SIZE, smooth_alpha=0.5, anchor_beta=0.0, anchor_len=0, first_order_dims=(6, 13), blend=0.5)

    for suite, scfg in ALOHA_SUITES.items():
        t0 = time.time()
        meta = LeRobotDatasetMetadata(scfg["dataset"])
        dataset = LeRobotDataset(scfg["dataset"], delta_timestamps={"action": [i / meta.fps for i in range(CHUNK_SIZE)]})
        n_train = int(len(dataset) * 0.85)
        heldout_range = np.arange(n_train, len(dataset))
        chosen = np.sort(np.random.default_rng(stable_seed("aloha_heldout", suite)).choice(heldout_range, size=min(n_obs, len(heldout_range)), replace=False)).tolist()

        policy, _ = load_aloha_base(suite, device)
        m = policy.model
        tokenizer = m.vlm_with_expert.processor.tokenizer
        attach_eb2_to_smolvla(m)
        m.eb2_accel_head.proj.weight.zero_()
        m.eb2_accel_head.proj.bias.zero_()
        captured = {}
        hook = m.action_out_proj.register_forward_pre_hook(lambda _, a: captured.__setitem__("h", a[0].detach().float()))

        # Load trained ALOHA seed0 heads (t1_readout, t1_hybrid, eb2)
        hp = aloha_head_path(str(out_dir), suite, 0)
        al_heads = torch.load(hp, map_location=device, weights_only=True)["heads"] if hp.exists() else None

        items = [dataset[i] for i in chosen]
        raw = default_collate(items)
        bh = prepare_aloha_batch(raw, tokenizer, meta.stats, device, prompt_text=scfg["prompt"])
        imgs, imasks = policy.prepare_images(bh)
        pre = m.embed_prefix(imgs, imasks, bh["observation.language.tokens"], bh["observation.language.attention_mask"], state=policy.prepare_state(bh))
        demo_a = bh["action"][:, :, :14]  # (N, 50, 14)
        N_cur = demo_a.shape[0]
        max_dim = m.action_out_proj.out_features

        eul_l, sg_l, t2_l, tm_l, div_l, lin_mid_l, lin_hyb_l = [], [], [], [], [], [], []
        for k in range(k_noise):
            gk = torch.Generator(device=device).manual_seed(stable_seed("aloha_probe_k", suite, k))
            nk = torch.randn((N_cur, CHUNK_SIZE, max_dim), generator=gk, device=device)
            u1, _ = _fused_eb2_pass(m, *pre, nk, torch.ones(N_cur, device=device))
            hk = captured["h"].clone()
            umid, _ = _fused_eb2_pass(m, *pre, nk - 0.5 * u1, torch.full((N_cur,), 0.5, device=device))

            a_eul = (nk - u1)[:, :, :14]
            a_2st = (nk - 0.5 * (u1 + umid))[:, :, :14]
            a_mid = (nk - umid)[:, :, :14]
            a_sg = guide_smooth.guide_x1(a_eul, prev_tail=None, t_scalar=1.0)
            eul_l.append(a_eul)
            sg_l.append(a_sg)
            t2_l.append(a_2st)
            tm_l.append(a_mid)
            div_l.append(a_2st - a_eul)

            if al_heads is not None:
                # eb2 head in run_aloha_ext: u_eff = u_1 - scale * 0.5 * a_eb2
                w_eb2 = al_heads["eb2"]["proj.weight"][:14].clone(); w_eb2[[6, 13]] = 0.0
                b_eb2 = al_heads["eb2"]["proj.bias"][:14].clone(); b_eb2[[6, 13]] = 0.0
                a_eb2 = torch.einsum("nhf,af->nha", hk, w_eb2) + b_eb2
                corr = 0.5 * a_eb2
                un = u1[:, :, :14].norm(dim=(1, 2), keepdim=True).clamp_min(1e-4)
                cn = corr.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                sc = torch.clamp(0.15 * un / cn, max=1.0)
                lin_mid_l.append(nk[:, :, :14] - (u1[:, :, :14] - sc * corr))

                w_hyb = al_heads["t1_hybrid"]["proj.weight"][:14].clone(); w_hyb[[6, 13]] = 0.0
                b_hyb = al_heads["t1_hybrid"]["proj.bias"][:14].clone(); b_hyb[[6, 13]] = 0.0
                # note in run_aloha_ext t1_hybrid stored residual delta_u directly (loaded via -2*v)
                d_hyb = torch.einsum("nhf,af->nha", hk, w_hyb) + b_hyb
                lin_hyb_l.append(nk[:, :, :14] - (u1[:, :, :14] + d_hyb))

        def stk(lst):
            return torch.stack(lst, dim=1)

        eul_t, sg_t = stk(eul_l), stk(sg_l)
        preds_dict = {
            "euler_1step": analyze_predictions(eul_t, demo_a, ARM_DIMS_14),
            "euler_plus_seqguide_smooth": analyze_predictions(sg_t, demo_a, ARM_DIMS_14),
            "true_2step_oracle_lam1": analyze_predictions(stk(t2_l), demo_a, ARM_DIMS_14),
            "true_midpoint_oracle_lam2": analyze_predictions(stk(tm_l), demo_a, ARM_DIMS_14),
            "true_2nd_eval_diversity_increment": analyze_predictions(stk(div_l), torch.zeros_like(demo_a), ARM_DIMS_14),
        }
        if lin_mid_l:
            preds_dict["sgd_linear_head_mid_10K"] = analyze_predictions(stk(lin_mid_l), demo_a, ARM_DIMS_14)
            preds_dict["sgd_linear_head_hyb_10K"] = analyze_predictions(stk(lin_hyb_l), demo_a, ARM_DIMS_14)

        hook.remove()
        results[suite] = {
            "n_heldout_obs": N_cur,
            "k_noise": k_noise,
            "theorem4_seqguide_criterion": compute_theorem4_criterion(eul_t, sg_t, demo_a, ARM_DIMS_14),
            "predictors": preds_dict,
        }
        print(f"[PROBE ALOHA {suite}] done in {time.time()-t0:.1f}s | Euler ratio={preds_dict['euler_1step']['leakage_roughness_ratio']} (WN=5.76), TrueMid={preds_dict['true_midpoint_oracle_lam2']['leakage_roughness_ratio']}, C_SG={results[suite]['theorem4_seqguide_criterion']['C_SG_mean']}", flush=True)
    return results


@torch.no_grad()
def probe_fastwam_6b(out_dir: Path, n_obs_total: int = 128, k_noise: int = 16) -> dict:
    from decisive_ext.run_fastwam_ext import ARM_DIMS as WAM_ARM_DIMS, CaptureHeadWrapper, HORIZON, wam_head_path
    from fastwam_multisuite_eb2 import _wam_raw_velocity, ensure_prompt_cache_all, get_fwam_base_paths
    from fastwam_vtv_finetune_eval import LiberoFastWAMDataset, build_fastwam_model_and_processor, compute_video_cache_batch
    from torch.utils.data._utils.collate import default_collate

    t0 = time.time()
    prompt_cache = ensure_prompt_cache_all()
    default_key = next(iter(prompt_cache.keys()))
    ckpt_path, stats_path = get_fwam_base_paths()
    model, processor, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda", load_text_encoder=False)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    if not isinstance(model.action_expert.head, CaptureHeadWrapper):
        model.action_expert.head = CaptureHeadWrapper(model.action_expert.head)

    ds = LiberoFastWAMDataset(processor, action_horizon=HORIZON)
    used_pool = set(np.random.default_rng(stable_seed("wam_pool")).choice(len(ds), size=640, replace=False).tolist())
    heldout_all = [i for i in range(len(ds)) if i not in used_pool]
    chosen = np.sort(np.random.default_rng(stable_seed("wam_heldout_probe")).choice(heldout_all, size=min(n_obs_total, len(heldout_all)), replace=False)).tolist()

    wp = wam_head_path(str(out_dir), 0)
    w_heads = torch.load(wp, map_location=model.device, weights_only=True)["heads"] if wp.exists() else None
    guide_smooth = ChunkProximalGuide(horizon=HORIZON, smooth_alpha=0.5, anchor_beta=0.0, anchor_len=0, first_order_dims=(6,), blend=0.5)

    eul_all, sg_all, t2_all, tm_all, div_all, lmid_all, lhyb_all, demo_all = [], [], [], [], [], [], [], []
    for b_start in range(0, len(chosen), 8):
        batch = default_collate([ds[i] for i in chosen[b_start : b_start + 8]])
        ctxs, masks = [], []
        for p_str in batch["prompt"]:
            c, m = prompt_cache.get(p_str, prompt_cache[default_key])
            ctxs.append(c)
            masks.append(m)
        ctx_b = torch.cat(ctxs, dim=0).to(device=model.device, dtype=model.torch_dtype)
        mask_b = torch.cat(masks, dim=0).to(device=model.device)
        vk, vv, ctx_p, ctx_mask_p, action_attn_mask = compute_video_cache_batch(model, batch["image"], batch["proprio"], ctx_b, mask_b)
        x0 = batch["action"].to(device=model.device).float()  # (B, 32, 7)
        B = x0.shape[0]
        demo_all.append(x0)

        eb_k, sg_k, t2_k, tm_k, dv_k, lm_k, lh_k = [], [], [], [], [], [], []
        for k in range(k_noise):
            gk = torch.Generator(device=model.device).manual_seed(stable_seed("wam_probe_k", b_start, k))
            nk = torch.randn(x0.shape, generator=gk, device=model.device, dtype=torch.float32)
            u1 = _wam_raw_velocity(model, nk.to(dtype=model.torch_dtype), 1.0, ctx_p, ctx_mask_p, vk, vv, action_attn_mask).float()
            hk = model.action_expert.head.last_h.clone()
            x_mid = (nk - 0.5 * u1).to(dtype=model.torch_dtype)
            umid = _wam_raw_velocity(model, x_mid, 0.5, ctx_p, ctx_mask_p, vk, vv, action_attn_mask).float()

            a_eul = nk - u1
            a_2st = nk - 0.5 * (u1 + umid)
            a_mid = nk - umid
            a_sg = guide_smooth.guide_x1(a_eul, prev_tail=None, t_scalar=1.0)
            eb_k.append(a_eul)
            sg_k.append(a_sg)
            t2_k.append(a_2st)
            tm_k.append(a_mid)
            dv_k.append(a_2st - a_eul)

            if w_heads is not None:
                # eb2 head
                w_e = w_heads["eb2"]["weight"].float()
                b_e = w_heads["eb2"]["bias"].float()
                raw_e = torch.einsum("bhf,af->bha", hk, w_e) + b_e
                corr = 0.5 * raw_e
                un = u1.norm(dim=(1, 2), keepdim=True).clamp_min(1e-4)
                cn = corr.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                sc = torch.clamp(0.15 * un / cn, max=1.0)
                ueff_m = u1 - sc * corr
                ueff_m[:, :, 6] = u1[:, :, 6]
                lm_k.append(nk - ueff_m)

                w_h = w_heads["t1_hybrid"]["weight"].float()
                b_h = w_heads["t1_hybrid"]["bias"].float()
                raw_h = torch.einsum("bhf,af->bha", hk, w_h) + b_h
                ueff_h = u1.clone()
                ueff_h[:, :, :6] = u1[:, :, :6] + raw_h[:, :, :6]
                lh_k.append(nk - ueff_h)

        eul_all.append(torch.stack(eb_k, dim=1))
        sg_all.append(torch.stack(sg_k, dim=1))
        t2_all.append(torch.stack(t2_k, dim=1))
        tm_all.append(torch.stack(tm_k, dim=1))
        div_all.append(torch.stack(dv_k, dim=1))
        if lm_k:
            lmid_all.append(torch.stack(lm_k, dim=1))
            lhyb_all.append(torch.stack(lh_k, dim=1))

    demo_t = torch.cat(demo_all, dim=0)
    eul_t = torch.cat(eul_all, dim=0)
    sg_t = torch.cat(sg_all, dim=0)
    preds = {
        "euler_1step": analyze_predictions(eul_t, demo_t, WAM_ARM_DIMS),
        "euler_plus_seqguide_smooth": analyze_predictions(sg_t, demo_t, WAM_ARM_DIMS),
        "true_2step_oracle_lam1": analyze_predictions(torch.cat(t2_all, dim=0), demo_t, WAM_ARM_DIMS),
        "true_midpoint_oracle_lam2": analyze_predictions(torch.cat(tm_all, dim=0), demo_t, WAM_ARM_DIMS),
        "true_2nd_eval_diversity_increment": analyze_predictions(torch.cat(div_all, dim=0), torch.zeros_like(demo_t), WAM_ARM_DIMS),
    }
    if lmid_all:
        preds["sgd_linear_head_mid_7K"] = analyze_predictions(torch.cat(lmid_all, dim=0), demo_t, WAM_ARM_DIMS)
        preds["sgd_linear_head_hyb_7K"] = analyze_predictions(torch.cat(lhyb_all, dim=0), demo_t, WAM_ARM_DIMS)

    D2 = second_diff_matrix(HORIZON, demo_t.device)
    d2_demo = torch.einsum("sh,nhd->nsd", D2, demo_t[:, :, WAM_ARM_DIMS])
    res = {
        "n_heldout_obs": int(demo_t.shape[0]),
        "k_noise": k_noise,
        "demo_roughness": round(float(d2_demo.pow(2).sum(dim=(-2, -1)).mean().item()), 5),
        "theorem4_seqguide_criterion": compute_theorem4_criterion(eul_t, sg_t, demo_t, WAM_ARM_DIMS),
        "predictors": preds,
    }
    print(f"[PROBE FastWAM 6B] done in {time.time()-t0:.1f}s | Euler ratio={preds['euler_1step']['leakage_roughness_ratio']} (WN=5.625), TrueMid={preds['true_midpoint_oracle_lam2']['leakage_roughness_ratio']}, C_SG={res['theorem4_seqguide_criterion']['C_SG_mean']}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smolvla", "goal_only", "aloha", "fastwam", "merge"], required=True)
    ap.add_argument("--out", default=str(REPO / "results" / "decisive_ext"))
    ap.add_argument("--n-obs", type=int, default=64)
    ap.add_argument("--k-noise", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    if args.mode == "smolvla":
        target = out_dir / "probe_smolvla.json"
        if target.exists() and not args.force:
            print(f"Skip existing {target} (use --force to recompute)", flush=True)
            return
        res = probe_smolvla_libero(out_dir, device, n_obs=args.n_obs, k_noise=args.k_noise)
        target.write_text(json.dumps(res, indent=2))
    elif args.mode == "goal_only":
        res_all = json.loads((out_dir / "probe_smolvla.json").read_text()) if (out_dir / "probe_smolvla.json").exists() else {}
        res_g = probe_smolvla_libero_suites(out_dir, device, ["libero_goal"], n_obs=args.n_obs, k_noise=args.k_noise)
        res_all.update(res_g)
        (out_dir / "probe_smolvla.json").write_text(json.dumps(res_all, indent=2))
    elif args.mode == "aloha":
        target = out_dir / "probe_aloha.json"
        if target.exists() and not args.force:
            print(f"Skip existing {target} (use --force to recompute)", flush=True)
            return
        res = probe_aloha_14dof(out_dir, device, n_obs=args.n_obs, k_noise=args.k_noise)
        target.write_text(json.dumps(res, indent=2))
    elif args.mode == "fastwam":
        target = out_dir / "probe_fastwam.json"
        if target.exists() and not args.force:
            print(f"Skip existing {target} (use --force to recompute)", flush=True)
            return
        res = probe_fastwam_6b(out_dir, n_obs_total=args.n_obs * 2, k_noise=args.k_noise)
        target.write_text(json.dumps(res, indent=2))
    elif args.mode == "merge":
        merged = {}
        for k in ("smolvla", "aloha", "fastwam"):
            p = out_dir / f"probe_{k}.json"
            if p.exists():
                merged[k] = json.loads(p.read_text())
        (out_dir / "leakage_theory_probe.json").write_text(json.dumps(merged, indent=2))
        print(f"Merged -> {out_dir / 'leakage_theory_probe.json'}")


if __name__ == "__main__":
    main()
