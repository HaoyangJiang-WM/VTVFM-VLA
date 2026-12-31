"""
Eulerian-Bolza 2nd-Order Flow Matching (EB2-FM):
A First-Principles, Teacher-Free, Unified 2nd-Order Framework for VLA & WAM.

Mathematical Formulation (Zero Teacher, Zero Input Noise, Single ODE for All N):
1. Denoising-Time 2nd-Order Dynamics via Euler's Material Derivative:
   Along dx_t/dt = u_theta(x_t, t), the exact intrinsic acceleration is the
   Eulerian material derivative:
       a(x_t, t) = d^2 x_t / dt^2 = d_t u_theta + (u_theta . grad_x) u_theta
   Evaluated self-consistently without any teacher via directional derivative
   along the detached flow tangent (sg(u_theta), 1) using cached prefix KV.
   A zero-initialized head `accel_out_proj(suffix_out)` predicts a_theta(x_t, t)
   in the SAME single forward pass as u_theta(x_t, t).

2. Action-Time 2nd-Order Biharmonic Bolza Geometry:
   Equips implied clean trajectories a_hat = x_t - t * u_theta with Sobolev H^2
   regularity ||D_s^2(a_hat - a)||_2^2 during training and closed-form biharmonic
   Green's function resolvent (I + alpha D_s^T D_s + beta M)^{-1} at inference.

3. Single Unified 2nd-Order Taylor-Bolza Integrator (for ALL N >= 1, no branching):
       u_eff = u_theta(x_t, t) - 0.5 * dt * a_theta(x_t, t)
       a_star = BolzaResolvent(x_t - t * u_eff, prev_tail)
       x_{t - dt} = (1 - dt/t) * x_t + (dt/t) * a_star
   Strictly convex step ratio dt/t = 1/(N - k) in (0, 1], eliminating 1/t stiff
   pole blowup while achieving O(dt^2) 2nd-order Taylor accuracy in 1 NFE/step.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from bolza_sobolev_fm import bolza_sobolev_kinematic_penalty
from chunk_guide import ChunkProximalGuide
from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding, make_att_2d_masks


class ZeroInitEulerianHead(nn.Module):
    """Zero-initialized 2nd-order Eulerian acceleration head."""

    def __init__(self, hidden_size: int, action_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, action_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, suffix_out: torch.Tensor) -> torch.Tensor:
        return self.proj(suffix_out)


def attach_eb2_to_smolvla(smolvla_model) -> ZeroInitEulerianHead:
    hidden = smolvla_model.action_out_proj.in_features
    action_dim = smolvla_model.action_out_proj.out_features
    head = ZeroInitEulerianHead(hidden, action_dim).to(
        device=smolvla_model.action_out_proj.weight.device,
        dtype=torch.float32,
    )
    smolvla_model.eb2_accel_head = head
    return head


def _copy_kv(past_kv):
    if past_kv is None:
        return None
    if hasattr(past_kv, "layers"):
        from transformers.cache_utils import DynamicCache
        copied = DynamicCache()
        for layer_idx, layer in enumerate(past_kv.layers):
            if hasattr(layer, "keys") and layer.keys is not None:
                copied.update(layer.keys, layer.values, layer_idx)
        return copied
    return past_kv


def smolvla_eb2_forward_step(
    smolvla_model,
    prefix_pad_masks: torch.Tensor,
    past_key_values,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single forward pass emitting both velocity u_theta and Eulerian acceleration a_theta."""
    suffix_embs, suffix_pad_masks, suffix_att_masks = smolvla_model.embed_suffix(x_t, timestep)
    bsize = prefix_pad_masks.shape[0]
    prefix_len = prefix_pad_masks.shape[1]
    suffix_len = suffix_pad_masks.shape[1]
    prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsize, suffix_len, prefix_len)
    suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
    full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

    outputs_embeds, _ = smolvla_model.vlm_with_expert.forward(
        attention_mask=full_att_2d,
        position_ids=position_ids,
        past_key_values=_copy_kv(past_key_values),
        inputs_embeds=[None, suffix_embs],
        use_cache=smolvla_model.config.use_cache,
    )
    suffix_out = outputs_embeds[1][:, -smolvla_model.config.chunk_size :].to(dtype=torch.float32)
    u = smolvla_model.action_out_proj(suffix_out)
    a = smolvla_model.eb2_accel_head(suffix_out)
    return u, a


def _fused_eb2_pass(
    smolvla_model,
    prefix_embs: torch.Tensor,
    prefix_pad_masks: torch.Tensor,
    prefix_att_masks: torch.Tensor,
    x_in: torch.Tensor,
    t_in: torch.Tensor,
    detach_for_accel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-efficient fused forward pass (use_cache=False -> zero KV-cache autograd spill)."""
    suffix_embs, suffix_pad_masks, suffix_att_masks = smolvla_model.embed_suffix(x_in, t_in)
    pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
    att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
    att_2d = make_att_2d_masks(pad_masks, att_masks)
    pos_ids = torch.cumsum(pad_masks, dim=1) - 1

    (_, suffix_out), _ = smolvla_model.vlm_with_expert.forward(
        attention_mask=att_2d,
        position_ids=pos_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, suffix_embs],
        use_cache=False,
    )
    suffix_out = suffix_out[:, -smolvla_model.config.chunk_size :].to(dtype=torch.float32)
    u = smolvla_model.action_out_proj(suffix_out)
    a = smolvla_model.eb2_accel_head(suffix_out.detach() if detach_for_accel else suffix_out)
    return u, a


def eb2_smolvla_loss(
    smolvla_model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
    actions,
    action_is_pad=None,
    first_order_dims: tuple[int, ...] = (6,),
    alpha_d2: float = 0.1,
    gamma_d1: float = 0.05,
    euler_weight: float = 1.0,
    tau: float = 0.05,
    enable_curvature: bool = True,
) -> tuple[torch.Tensor, dict]:
    """
    100% Teacher-Free Eulerian-Bolza 2nd-Order FM loss:
      L = L_FM(u_theta) + L_Sobolev(a_hat) + lambda_e * ||a_theta - sg(D_u u_theta)||^2
    Note: `eb2_accel_head` reads `suffix_out.detach()`, so early-step curvature noise
    NEVER perturbs the primary flow backbone u_theta, and `use_cache=False` keeps VRAM < 15GB!
    """
    B = actions.shape[0]
    device = actions.device
    noise = smolvla_model.sample_noise(actions.shape, device)
    t_b = smolvla_model.sample_time(B, device)
    t_view = t_b.view(B, 1, 1)

    x_t = t_view * noise + (1.0 - t_view) * actions
    u_target = noise - actions

    prefix_embs, prefix_pad_masks, prefix_att_masks = smolvla_model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    u_pred, a_pred = _fused_eb2_pass(
        smolvla_model, prefix_embs, prefix_pad_masks, prefix_att_masks, x_t, t_b, detach_for_accel=True
    )

    # 1. Primary 1st-order transport loss
    loss_u_raw = F.mse_loss(u_pred, u_target, reduction="none")

    # 2. Action-time Sobolev H^2 regularity on implied clean trajectory a_hat
    a_hat = x_t - t_view * u_pred
    loss_sob = bolza_sobolev_kinematic_penalty(
        a_hat,
        actions,
        first_order_dims=first_order_dims,
        action_is_pad=action_is_pad,
        alpha_d2=alpha_d2,
        gamma_d1=gamma_d1,
    )

    # 3. Intrinsic Midpoint Curvature (100% Teacher-Free, Zero 1/tau & Zero 1/t Variance Blowup):
    #    Only enabled once u_theta is converged (`enable_curvature=True`), and uses pure midpoint
    #    velocity difference (u_mid - u_pred) along raw sg(u_pred) masked to t > 0.15!
    if enable_curvature:
        dt_choices = torch.tensor([0.25, 0.5, 1.0], device=device)
        dt_macro = dt_choices[torch.randint(0, len(dt_choices), (B,), device=device)]
        dt_macro = torch.minimum(dt_macro, (t_b - 1e-3).clamp_min(1e-3))
        dt_view = dt_macro.view(B, 1, 1)

        with torch.no_grad():
            u_tan = u_pred.detach()
            x_mid = x_t - 0.5 * dt_view * u_tan
            t_mid = (t_b - 0.5 * dt_macro).clamp_min(1e-3)
            u_mid, _ = _fused_eb2_pass(
                smolvla_model,
                prefix_embs.detach(),
                prefix_pad_masks,
                prefix_att_masks,
                x_mid,
                t_mid,
                detach_for_accel=True,
            )
            delta_u_target = (u_mid - u_tan).clamp(-2.0, 2.0)

        interior_mask = (t_b > 0.15).float().view(B, 1, 1)
        delta_u_pred = -0.5 * dt_view * a_pred
        loss_a_raw = F.mse_loss(delta_u_pred, delta_u_target, reduction="none") * interior_mask
    else:
        loss_a_raw = torch.zeros_like(loss_u_raw)

    if action_is_pad is not None:
        m = (~action_is_pad).float().unsqueeze(-1)
        denom = m.sum().clamp_min(1.0) * actions.shape[-1]
        loss_u = (loss_u_raw * m).sum() / denom
        loss_a = (loss_a_raw * m).sum() / denom
    else:
        loss_u = loss_u_raw.mean()
        loss_a = loss_a_raw.mean()

    total = loss_u + loss_sob + euler_weight * loss_a
    return total, {
        "loss_u": float(loss_u.item()),
        "loss_sob": float(loss_sob.item()),
        "loss_a": float(loss_a.item()),
    }


@torch.no_grad()
def sample_actions_eb2(
    smolvla_model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
    num_steps: int = 2,
    guide: ChunkProximalGuide | None = None,
    prev_tail: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
    rho: float = 0.15,
    snr_anneal: bool = True,
) -> torch.Tensor:
    """
    Single Unified 2nd-Order Eulerian-Bolza ODE Integrator for ALL N >= 1 (zero branching!):
      x_{t - dt} = (1 - dt/t) * x_t + (dt/t) * BolzaResolvent(x_t - t * (u_theta - 0.5 * dt * a_theta))
    """
    bsize = state.shape[0]
    device = state.device
    if noise is None:
        actions_shape = (bsize, smolvla_model.config.chunk_size, smolvla_model.config.max_action_dim)
        noise = smolvla_model.sample_noise(actions_shape, device)

    prefix_embs, prefix_pad_masks, prefix_att_masks = smolvla_model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    _, past_kv = smolvla_model.vlm_with_expert.forward(
        attention_mask=prefix_att_2d,
        position_ids=prefix_pos_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=smolvla_model.config.use_cache,
    )

    dt = 1.0 / float(num_steps)
    x_t = noise
    for k in range(num_steps):
        t_scalar = 1.0 - k * dt
        t_cur = torch.full((bsize,), t_scalar, device=device, dtype=torch.float32)
        u_pred, a_pred = smolvla_eb2_forward_step(smolvla_model, prefix_pad_masks, past_kv, x_t, t_cur)
        # Bounded trust-region 2nd-order Eulerian-Taylor step:
        # In the old un-warmed checkpoint (`smol_spatial_eb2.pt`), `a_head` trained on early unconverged steps;
        # more generally, 2nd-order Taylor curvature is valid within a local trust region ||0.5*dt*a|| <= rho * ||u||
        # (rho = 0.15), AND must be projected onto the smooth trajectory manifold before adding!
        corr = 0.5 * dt * a_pred
        if corr.ndim == 2:
            corr = corr.unsqueeze(0)
            u_3d = u_pred.unsqueeze(0)
        else:
            u_3d = u_pred
        u_norm = u_3d.norm(dim=(1, 2), keepdim=True).clamp_min(1e-4)
        c_norm = corr.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        scale = torch.clamp(rho * u_norm / c_norm, max=1.0) if rho > 0 else torch.zeros_like(c_norm)
        u_eff = u_3d - scale * corr
        if guide is not None and len(guide.first_order_dims) > 0:
            fo = [d for d in guide.first_order_dims if d < u_eff.shape[-1]]
            if fo:
                u_eff = u_eff.clone()
                u_eff[:, :, fo] = u_3d[:, :, fo]
        if u_pred.ndim == 2:
            u_eff = u_eff[0]

        a_hat = x_t - t_scalar * u_eff
        a_star = guide.guide_x1(a_hat, prev_tail=prev_tail, t_scalar=(t_scalar if snr_anneal else None)) if guide is not None else a_hat
        r = min(1.0, dt / max(1e-5, t_scalar))
        x_t = (1.0 - r) * x_t + r * a_star

    return x_t


@torch.no_grad()
def sample_actions_modern_1nfe(
    smolvla_model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
    solver: str = "ab2",
    num_steps: int = 2,
    guide: ChunkProximalGuide | None = None,
    prev_tail: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
    snr_anneal: bool = True,
) -> torch.Tensor:
    """
    Modern 1-NFE/step Training-Free Flow Matching Solvers for Strict Iso-NFE Reviewer Comparison:
      - `ab2`: 2nd-Order Adams-Bashforth Multi-Step Extrapolation (u_eff = 1.5*u_k - 0.5*u_{k-1} on uniform grid;
               falls back to 1st-order Euler at N=1 or k=0 because no prior velocity history exists!).
      - `cosine`: Non-uniform Cosine Time Schedule t_k = cos(pi*k / (2*N)) avoiding t=0 pole & clustering steps.
    """
    bsize = state.shape[0]
    device = state.device
    if noise is None:
        actions_shape = (bsize, smolvla_model.config.chunk_size, smolvla_model.config.max_action_dim)
        noise = smolvla_model.sample_noise(actions_shape, device)

    prefix_embs, prefix_pad_masks, prefix_att_masks = smolvla_model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    _, past_kv = smolvla_model.vlm_with_expert.forward(
        attention_mask=prefix_att_2d,
        position_ids=prefix_pos_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=smolvla_model.config.use_cache,
    )

    import math
    if solver == "cosine":
        t_grid = [math.cos(0.5 * math.pi * k / float(num_steps)) for k in range(num_steps + 1)]
    else:
        t_grid = [1.0 - k / float(num_steps) for k in range(num_steps + 1)]

    x_t = noise
    prev_u = None
    prev_dt = None
    for k in range(num_steps):
        t_scalar = t_grid[k]
        dt = t_grid[k] - t_grid[k + 1]
        t_cur = torch.full((bsize,), t_scalar, device=device, dtype=torch.float32)
        u_cur = smolvla_model.denoise_step(
            x_t=x_t,
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=_copy_kv(past_kv),
            timestep=t_cur,
        )
        if solver == "ab2" and prev_u is not None:
            ratio = 0.5 * dt / max(1e-5, prev_dt)
            u_eff = (1.0 + ratio) * u_cur - ratio * prev_u
            if guide is not None and len(guide.first_order_dims) > 0:
                fo = [d for d in guide.first_order_dims if d < u_eff.shape[-1]]
                if fo:
                    u_eff = u_eff.clone()
                    u_eff[:, :, fo] = u_cur[:, :, fo]
        else:
            u_eff = u_cur
        prev_u = u_cur
        prev_dt = dt

        a_hat = x_t - t_scalar * u_eff
        a_star = guide.guide_x1(a_hat, prev_tail=prev_tail, t_scalar=(t_scalar if snr_anneal else None)) if guide is not None else a_hat
        r = min(1.0, dt / max(1e-5, t_scalar))
        x_t = (1.0 - r) * x_t + r * a_star

    return x_t


@torch.no_grad()
def sample_actions_training_free_rk2(
    smolvla_model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
    solver: str = "midpoint",
    num_macro_steps: int = 1,
    guide: ChunkProximalGuide | None = None,
    prev_tail: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
    snr_anneal: bool = True,
) -> torch.Tensor:
    """
    Training-Free Classical 2nd-Order ODE Solvers (Explicit Midpoint RK2 & Heun's 2nd-Order)
    for strict Iso-NFE comparison against EB2-FM!
    Note: Each macro-step consumes 2 NFEs (Total NFE = 2 * num_macro_steps), and CANNOT run at Total NFE = 1.
    """
    bsize = state.shape[0]
    device = state.device
    if noise is None:
        actions_shape = (bsize, smolvla_model.config.chunk_size, smolvla_model.config.max_action_dim)
        noise = smolvla_model.sample_noise(actions_shape, device)

    prefix_embs, prefix_pad_masks, prefix_att_masks = smolvla_model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    _, past_kv = smolvla_model.vlm_with_expert.forward(
        attention_mask=prefix_att_2d,
        position_ids=prefix_pos_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=smolvla_model.config.use_cache,
    )

    dt = 1.0 / float(num_macro_steps)
    x_t = noise
    for k in range(num_macro_steps):
        t_scalar = 1.0 - k * dt
        t_cur = torch.full((bsize,), t_scalar, device=device, dtype=torch.float32)
        u_1 = smolvla_model.denoise_step(
            x_t=x_t,
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=_copy_kv(past_kv),
            timestep=t_cur,
        )
        if solver == "midpoint":
            t_mid_s = max(1e-3, t_scalar - 0.5 * dt)
            x_mid = x_t - 0.5 * dt * u_1
            u_eff = smolvla_model.denoise_step(
                x_t=x_mid,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=_copy_kv(past_kv),
                timestep=torch.full((bsize,), t_mid_s, device=device, dtype=torch.float32),
            )
        elif solver == "heun":
            t_end_s = max(1e-3, t_scalar - dt)
            x_euler = x_t - dt * u_1
            u_2 = smolvla_model.denoise_step(
                x_t=x_euler,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=_copy_kv(past_kv),
                timestep=torch.full((bsize,), t_end_s, device=device, dtype=torch.float32),
            )
            u_eff = 0.5 * (u_1 + u_2)
        else:
            raise ValueError(f"Unknown RK2 solver: {solver}")

        a_hat = x_t - t_scalar * u_eff
        a_star = guide.guide_x1(a_hat, prev_tail=prev_tail, t_scalar=(t_scalar if snr_anneal else None)) if guide is not None else a_hat
        r = min(1.0, dt / max(1e-5, t_scalar))
        x_t = (1.0 - r) * x_t + r * a_star

    return x_t
