"""
4-in-1 Physics-Informed Variational Bridge for VTV-FM in VLA Action Chunking:
1. GP / Sobolev smooth initial velocity v0 along action horizon
2. Bolza / LQR kinetic damping (alpha > 0) + terminal velocity regularization (lambda > 0, a(1) != 0)
3. Spatio-temporal modal coupling (gamma > 0) via 2nd-order horizon Laplacian eigenbasis
4. Symplectic / Heun 2nd-order phase-space integration
"""
import math
import torch


class SpatioTemporalVariationalBridge:
    def __init__(
        self,
        horizon: int,
        sigma_v: float = 0.25,
        gp_lengthscale: float = 3.0,
        alpha: float = 0.5,
        gamma: float = 0.5,
        lam: float = 2.0,
    ):
        self.horizon = horizon
        self.sigma_v = sigma_v
        self.gp_lengthscale = gp_lengthscale
        self.alpha = alpha
        self.gamma = gamma
        self.lam = lam

        # 1. GP Cholesky factor along horizon for smooth v0
        idx = torch.arange(horizon, dtype=torch.float32)
        if gp_lengthscale > 0.0:
            dist2 = (idx[:, None] - idx[None, :]) ** 2
            K = torch.exp(-dist2 / (2.0 * gp_lengthscale**2)) + 1e-4 * torch.eye(horizon)
            self.gp_chol = torch.linalg.cholesky(K)
        else:
            self.gp_chol = torch.eye(horizon)

        # 2. 2nd-order finite-difference smoothness operator S = D2^T D2
        if horizon >= 3 and gamma > 0.0:
            D2 = torch.zeros(horizon - 2, horizon, dtype=torch.float32)
            for i in range(horizon - 2):
                D2[i, i] = 1.0
                D2[i, i + 1] = -2.0
                D2[i, i + 2] = 1.0
            S = D2.T @ D2
            eigvals, eigvecs = torch.linalg.eigh(S)
            eigvals = eigvals.clamp_min(0.0)
        else:
            eigvals = torch.zeros(horizon, dtype=torch.float32)
            eigvecs = torch.eye(horizon, dtype=torch.float32)

        self.Q = eigvecs  # (H, H)
        self.omega = torch.sqrt((alpha + gamma * eigvals).clamp_min(0.0))  # (H,)

    def sample_gp_noise(self, shape, device, dtype=torch.float32) -> torch.Tensor:
        # shape: (B, H, D) where H <= self.horizon
        B, H, D = shape
        eps = torch.randn(B, H, D, device=device, dtype=torch.float32)
        L = self.gp_chol[:H, :H].to(device=device, dtype=torch.float32)
        return torch.einsum("ij,bjd->bid", L, eps).to(dtype=dtype)

    def sample_v0(self, shape, device, dtype=torch.float32) -> torch.Tensor:
        if self.sigma_v == 0.0:
            return torch.zeros(shape, device=device, dtype=dtype)
        return self.sample_gp_noise(shape, device, dtype=dtype) * self.sigma_v

    def interpolate(self, x0: torch.Tensor, v0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        """
        Compute exact closed-form (x_t, v_t, a_t) in the decoupled spatial eigenbasis Q.
        x0, v0, x1: (B, H, D)
        t: (B,)
        """
        B, H, D = x0.shape
        device = x0.device
        Q = self.Q[:H, :H].to(device=device, dtype=torch.float32)
        omega = self.omega[:H].to(device=device, dtype=torch.float32)  # (H,)

        # Project to eigenbasis: (B, H, D)
        x0_m = torch.einsum("hi,bhd->bid", Q, x0.float())
        v0_m = torch.einsum("hi,bhd->bid", Q, v0.float())
        x1_m = torch.einsum("hi,bhd->bid", Q, x1.float())
        delta_m = x1_m - x0_m - v0_m

        t_view = t.float().view(B, 1, 1)  # (B, 1, 1)
        w = omega.view(1, H, 1)  # (1, H, 1)
        lam = self.lam

        # Polynomial fallback mask for small omega
        poly_mask = w < 1e-2
        w_safe = torch.where(poly_mask, torch.ones_like(w), w)

        sh1 = torch.sinh(w_safe)
        ch1 = torch.cosh(w_safe)

        m11 = sh1 / w_safe - 1.0
        m12 = (ch1 - 1.0) / w_safe
        m21 = w_safe * sh1 + lam * (ch1 - 1.0)
        m22 = w_safe * ch1 + lam * sh1
        det = m11 * m22 - m12 * m21

        rhs1 = delta_m
        rhs2 = -lam * v0_m

        A = (m22 * rhs1 - m12 * rhs2) / det
        B_coef = (-m21 * rhs1 + m11 * rhs2) / det

        wt = w_safe * t_view
        sht = torch.sinh(wt)
        cht = torch.cosh(wt)

        x_hyp = x0_m + v0_m * t_view + A * (sht / w_safe - t_view) + B_coef * ((cht - 1.0) / w_safe)
        v_hyp = v0_m + A * (cht - 1.0) + B_coef * sht
        a_hyp = A * w_safe * sht + B_coef * w_safe * cht

        # Exact polynomial branch for omega == 0
        denom_p = 4.0 + lam
        a0_p = (6.0 * (2.0 + lam) * delta_m + 2.0 * lam * v0_m) / denom_p
        a1_p = (-6.0 * lam * delta_m - 4.0 * lam * v0_m) / denom_p
        x_poly = x0_m + v0_m * t_view + a0_p * (0.5 * t_view**2 - (1.0 / 6.0) * t_view**3) + a1_p * ((1.0 / 6.0) * t_view**3)
        v_poly = v0_m + a0_p * (t_view - 0.5 * t_view**2) + a1_p * (0.5 * t_view**2)
        a_poly = a0_p * (1.0 - t_view) + a1_p * t_view

        x_m = torch.where(poly_mask, x_poly, x_hyp)
        v_m = torch.where(poly_mask, v_poly, v_hyp)
        a_m = torch.where(poly_mask, a_poly, a_hyp)

        # Project back to physical action-chunk space
        x_t = torch.einsum("hi,bid->bhd", Q, x_m).to(dtype=x0.dtype)
        v_t = torch.einsum("hi,bid->bhd", Q, v_m).to(dtype=x0.dtype)
        a_t = torch.einsum("hi,bid->bhd", Q, a_m).to(dtype=x0.dtype)
        return x_t, v_t, a_t
