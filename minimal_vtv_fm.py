#!/usr/bin/env python3
"""
Minimal, Model-Agnostic 2nd-Order Flow Matching Drop-In for VLA Action Chunking.
4 minimal components, 10-line closed-form cubic Bolza bridge, 2 core physical params:
- lam (terminal velocity damping, default 2.0)
- stoch_sigma (interior Brownian-bridge GP noise to prevent velocity shortcuts, default 0.7)
Plus GP initial velocity (sigma_v=0.5, gp_lengthscale=5.0) and 1st-order gripper decoupling.
"""
import torch
import torch.nn as nn


class VelocityInjectLinear(nn.Module):
    """Zero-initialized drop-in wrapper around any action_in_proj(x_t) -> base(x_t) + vel(v_t)."""

    def __init__(self, base_proj: nn.Linear, action_dim: int):
        super().__init__()
        self.base_proj = base_proj
        self.action_dim = action_dim
        self.in_features = base_proj.in_features
        self.out_features = base_proj.out_features
        self.vel_proj = nn.Linear(
            action_dim,
            base_proj.out_features,
            bias=False,
            device=base_proj.weight.device,
            dtype=base_proj.weight.dtype,
        )
        nn.init.zeros_(self.vel_proj.weight)

    def forward(self, xv: torch.Tensor) -> torch.Tensor:
        x = xv[..., : self.action_dim]
        v = xv[..., self.action_dim :]
        if v.numel() == 0:
            return self.base_proj(x)
        return self.base_proj(x) + self.vel_proj(v.to(dtype=self.vel_proj.weight.dtype))


class MinimalVTVFM:
    """
    Model-agnostic 2nd-order Flow Matching wrapper compatible with NOISE_AT_ONE convention:
    - Flow time t in [0, 1] (t=0 noise, t=1 clean action; model_time = 1 - t).
    - Network predicts u = x0 - x1, so x1_hat = x_t - (1 - t) * u_pred.
    """

    def __init__(
        self,
        horizon: int,
        first_order_dims: tuple[int, ...] = (),
        sigma_v: float = 0.5,
        lam: float = 2.0,
        stoch_sigma: float = 0.7,
        gp_lengthscale: float = 5.0,
    ):
        self.horizon = horizon
        self.first_order_dims = tuple(first_order_dims)
        self.sigma_v = sigma_v
        self.lam = lam
        self.stoch_sigma = stoch_sigma

        idx = torch.arange(horizon, dtype=torch.float32)
        if gp_lengthscale > 0.0:
            dist2 = (idx[:, None] - idx[None, :]) ** 2
            K = torch.exp(-dist2 / (2.0 * gp_lengthscale**2)) + 1e-4 * torch.eye(horizon)
            self.gp_chol = torch.linalg.cholesky(K)
        else:
            self.gp_chol = torch.eye(horizon)

    def sample_gp(self, shape, device, dtype=torch.float32) -> torch.Tensor:
        B, H, D = shape
        eps = torch.randn(B, H, D, device=device, dtype=torch.float32)
        L = self.gp_chol[:H, :H].to(device=device, dtype=torch.float32)
        return torch.einsum("ij,bjd->bid", L, eps).to(dtype=dtype)

    def sample_v0(self, shape, device, dtype=torch.float32) -> torch.Tensor:
        v0 = self.sample_gp(shape, device, dtype=dtype) * self.sigma_v
        if self.first_order_dims:
            v0[..., list(self.first_order_dims)] = 0.0
        return v0

    def _bolza_cubic(self, x0, v0, x1, s):
        """Closed-form cubic Bolza bridge on s in [0, 1] with terminal damping lam."""
        delta = x1 - x0 - v0
        lam = self.lam
        denom = 4.0 + lam
        a0 = (6.0 * (2.0 + lam) * delta + 2.0 * lam * v0) / denom
        a1 = (-6.0 * lam * delta - 4.0 * lam * v0) / denom
        x_s = x0 + v0 * s + a0 * (0.5 * s**2 - (1.0 / 6.0) * s**3) + a1 * ((1.0 / 6.0) * s**3)
        v_s = v0 + a0 * (s - 0.5 * s**2) + a1 * (0.5 * s**2)
        return x_s, v_s

    def make_train_inputs(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        """
        x0: noise [B, H, D], x1: clean actions [B, H, D], t: [B] in (0, 1) (0=noise, 1=data).
        Returns (x_t, v_t, model_time = 1 - t).
        """
        t_view = t.float().view(-1, 1, 1)
        v0 = self.sample_v0(x1.shape, x1.device, dtype=torch.float32)
        x_t, v_t = self._bolza_cubic(x0.float(), v0, x1.float(), t_view)
        eps_gp = self.sample_gp(x1.shape, x1.device, dtype=torch.float32)
        v_t = v_t + self.stoch_sigma * torch.sqrt((t_view * (1.0 - t_view)).clamp_min(0.0)) * eps_gp

        if self.first_order_dims:
            fo = list(self.first_order_dims)
            x_t[:, :, fo] = (1.0 - t_view) * x0[:, :, fo].float() + t_view * x1[:, :, fo].float()
            v_t[:, :, fo] = 0.0

        model_time = (1.0 - t).to(dtype=x1.dtype)
        return x_t.to(dtype=x1.dtype), v_t.to(dtype=x1.dtype), model_time

    def step_reanchor(self, x_cur, v_cur, pred_u, t_cur: float, dt: float, is_last: bool):
        """Advance (x_cur, v_cur) by dt using x1_hat = x_cur - tau * pred_u and Bolza re-anchoring."""
        tau = max(1e-4, 1.0 - t_cur)
        x1_hat = x_cur.float() - tau * pred_u.float()
        if is_last:
            return x1_hat.to(dtype=x_cur.dtype), torch.zeros_like(v_cur)

        s = dt / tau
        v_s = v_cur.float() * tau
        x_next, v_next_s = self._bolza_cubic(x_cur.float(), v_s, x1_hat, s)
        v_next = v_next_s / tau

        if self.first_order_dims:
            fo = list(self.first_order_dims)
            x_next[:, :, fo] = x_cur[:, :, fo].float() + dt * (-pred_u[:, :, fo].float())
            v_next[:, :, fo] = 0.0

        return x_next.to(dtype=x_cur.dtype), v_next.to(dtype=v_cur.dtype)
