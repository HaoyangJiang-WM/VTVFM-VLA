"""
Teacher-Free Unified 2nd-Order Bolza-Sobolev Flow Matching (BS-FM) for VLA & WAM.

Unifies training and inference under a single 2nd-order variational principle
with ZERO teacher distillation and ZERO input-space noise injection:

1. Training (Sobolev H^2 Variational Flow Matching):
   Keeps standard marginal path x_t = t * eps + (1 - t) * a (preserving 100% of
   pretrained VLM / Video-World-Model feature alignment), while equipping the
   implied trajectory space a_hat(x_t, t) = x_t - t * u_theta(x_t, t) with the
   2nd-order Sobolev inner product:
       L_BS = ||u_theta - (eps - a)||_2^2
            + alpha_train * ||D_s^2 (a_hat - a)||_2^2
            + gamma_train * ||D_s^1 (a_hat - a)||_2^2
   (applied only on continuous arm dimensions; discrete gripper stays pure L2).

2. Action-Time Natural Gradient / Bolza Resolvent:
   Minimizes J_Bolza(a) = 1/2 ||a - a_hat||^2 + alpha/2 ||D_s^2 a||^2 + beta/2 ||M^{1/2}(a - a_prev)||^2
   in closed form: a* = (I + alpha D_2^T D_2 + beta M)^{-1} (a_hat + beta M a_prev),
   producing the Bolza-projected velocity u_tilde(x_t, t) = (x_t - a*) / t.

3. Denoising-Time 2nd-Order Ralston RK2 Integration (Exact Same NFE, Zero Teacher):
   For even NFE budget N (e.g. N=2 -> 1 stage, N=10 -> 5 stages), integrates from
   t=1 -> 0 with optimal 2nd-order Ralston RK2 (evaluating at t and t - 2/3 h,
   never dividing by zero at t=0, eliminating O(h^2) 1st-order Euler error).
"""
import torch
import torch.nn.functional as F

from chunk_guide import ChunkProximalGuide
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks


def bolza_sobolev_kinematic_penalty(
    a_hat: torch.Tensor,
    a_true: torch.Tensor,
    first_order_dims: tuple[int, ...] = (6,),
    action_is_pad: torch.Tensor | None = None,
    alpha_d2: float = 0.5,
    gamma_d1: float = 0.2,
) -> torch.Tensor:
    """
    2nd-order Sobolev H^2 kinematic discrepancy ||D^1(a_hat - a)||^2 + ||D^2(a_hat - a)||^2
    on continuous action dimensions. 100% teacher-free, purely data-driven.
    """
    B, H, D = a_true.shape
    arm_dims = [d for d in range(D) if d not in first_order_dims]
    if not arm_dims or H < 3:
        return torch.zeros((), device=a_true.device, dtype=torch.float32)

    err = (a_hat[:, :, arm_dims].float() - a_true[:, :, arm_dims].float())
    d1 = err[:, 1:, :] - err[:, :-1, :]
    d2 = err[:, 2:, :] - 2.0 * err[:, 1:-1, :] + err[:, :-2, :]

    if action_is_pad is not None:
        valid = (~action_is_pad).float()
        v1 = (valid[:, 1:] * valid[:, :-1]).unsqueeze(-1)
        v2 = (valid[:, 2:] * valid[:, 1:-1] * valid[:, :-2]).unsqueeze(-1)
        loss_d1 = (d1.pow(2) * v1).sum() / (v1.sum().clamp_min(1.0) * len(arm_dims))
        loss_d2 = (d2.pow(2) * v2).sum() / (v2.sum().clamp_min(1.0) * len(arm_dims))
    else:
        loss_d1 = d1.pow(2).mean()
        loss_d2 = d2.pow(2).mean()

    return gamma_d1 * loss_d1 + alpha_d2 * loss_d2


def bolza_sobolev_smolvla_loss(
    smolvla_model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
    actions,
    action_is_pad=None,
    first_order_dims: tuple[int, ...] = (6,),
    alpha_d2: float = 0.5,
    gamma_d1: float = 0.2,
) -> tuple[torch.Tensor, dict]:
    """Teacher-free Bolza-Sobolev 2nd-Order FM training loss for SmolVLA."""
    B = actions.shape[0]
    device = actions.device
    noise = smolvla_model.sample_noise(actions.shape, device)
    t_b = smolvla_model.sample_time(B, device)
    t_view = t_b.view(B, 1, 1)

    # Standard marginal path (zero input distribution shift!)
    x_t = t_view * noise + (1.0 - t_view) * actions
    u_target = noise - actions

    prefix_embs, prefix_pad_masks, prefix_att_masks = smolvla_model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    suffix_embs, suffix_pad_masks, suffix_att_masks = smolvla_model.embed_suffix(x_t, t_b)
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
    u_pred = smolvla_model.action_out_proj(suffix_out)

    loss_l2_raw = F.mse_loss(u_pred, u_target, reduction="none")
    if action_is_pad is not None:
        m = (~action_is_pad).float().unsqueeze(-1)
        loss_l2 = (loss_l2_raw * m).sum() / (m.sum().clamp_min(1.0) * actions.shape[-1])
    else:
        loss_l2 = loss_l2_raw.mean()

    # Implied clean trajectory a_hat = x_t - t * u_pred
    a_hat = x_t - t_view * u_pred
    loss_sob = bolza_sobolev_kinematic_penalty(
        a_hat,
        actions,
        first_order_dims=first_order_dims,
        action_is_pad=action_is_pad,
        alpha_d2=alpha_d2,
        gamma_d1=gamma_d1,
    )
    total = loss_l2 + loss_sob
    return total, {"loss_l2": float(loss_l2.item()), "loss_sob": float(loss_sob.item())}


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


def _raw_velocity(smolvla_model, prefix_pad_masks, past_kv, x_t, t_scalar: float) -> torch.Tensor:
    bsize = x_t.shape[0]
    t_tensor = torch.full((bsize,), t_scalar, device=x_t.device, dtype=torch.float32)
    return smolvla_model.denoise_step(
        x_t=x_t,
        prefix_pad_masks=prefix_pad_masks,
        past_key_values=_copy_kv(past_kv),
        timestep=t_tensor,
    )


@torch.no_grad()
def sample_actions_bolza_rk2(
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
) -> torch.Tensor:
    """
    Unified 2nd-Order Interior Ralston-RK2 + Terminal Exponential Bolza Bridge (exact NFE = num_steps):
      1. Interior stages [1.0 -> t_last] (non-stiff, away from t=0 1/t pole):
         Pure 2nd-order Ralston RK2 on raw velocity u_theta (global O(h^2) accuracy,
         zero substage guide corruption, zero N*alpha -> inf over-damping).
      2. Terminal boundary stage [t_last -> 0] (stiff 1/t boundary layer):
         2-pass Exponential Midpoint Bolza Bridge (t_last -> 0.5*t_last -> 0),
         applying EXACTLY O(1) Bolza projections independent of N while eliminating
         1/t extrapolation blowup and anchoring chunk-boundary continuity.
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

    x_t = noise
    if num_steps == 1:
        u1 = _raw_velocity(smolvla_model, prefix_pad_masks, past_kv, x_t, 1.0)
        a1 = x_t - u1
        return guide.guide_x1(a1, prev_tail=prev_tail) if guide is not None else a1

    t_start = 1.0
    rem_steps = num_steps
    if rem_steps % 2 == 1:
        h0 = 1.0 / num_steps
        u0 = _raw_velocity(smolvla_model, prefix_pad_masks, past_kv, x_t, 1.0)
        x_t = x_t - h0 * u0
        t_start = 1.0 - h0
        rem_steps -= 1

    n_stages = rem_steps // 2
    h = t_start / n_stages

    # 1. Single-stage N=2 (t_last == 1.0, SNR == 0): 2-pass Exponential Midpoint Bolza Bridge
    #    steers pure noise x_1 into `prev_tail`'s mode at t=1.0 before the t=0.5 refinement.
    if n_stages == 1 and rem_steps == num_steps:
        u_a = _raw_velocity(smolvla_model, prefix_pad_masks, past_kv, x_t, 1.0)
        a_1 = x_t - 1.0 * u_a
        if guide is not None:
            a_1 = guide.guide_x1(a_1, prev_tail=prev_tail)
        x_half = 0.5 * x_t + 0.5 * a_1
        u_b = _raw_velocity(smolvla_model, prefix_pad_masks, past_kv, x_half, 0.5)
        a_2 = x_half - 0.5 * u_b
        return guide.guide_x1(a_2, prev_tail=prev_tail) if guide is not None else a_2

    # 2. Multi-stage N >= 4 (t_last < 1.0, mode-locked by interior 2nd-order Ralston RK2):
    #    Interior stages run pure 2nd-order Ralston RK2; terminal stage runs Ralston-node ETD2
    #    (eliminating the 1/t stiff pole) followed by a SINGLE biharmonic Bolza resolvent (zero N-overdamping).
    for s in range(n_stages):
        t_k = t_start - s * h
        t_next = max(0.0, t_k - h)
        is_terminal = (s == n_stages - 1) or (t_next <= 1e-5)

        u1 = _raw_velocity(smolvla_model, prefix_pad_masks, past_kv, x_t, t_k)
        t_mid = max(1e-3, t_k - (2.0 / 3.0) * h)
        x_mid = x_t - (2.0 / 3.0) * h * u1
        u2 = _raw_velocity(smolvla_model, prefix_pad_masks, past_kv, x_mid, t_mid)

        if not is_terminal:
            x_t = x_t - h * (0.25 * u1 + 0.75 * u2)
        else:
            a1 = x_t - t_k * u1
            a2 = x_mid - t_mid * u2
            denom = max(1e-6, t_k * t_k - t_mid * t_mid)
            a0 = a2 + (t_mid * t_mid / denom) * (a2 - a1)
            if guide is not None and len(guide.first_order_dims) > 0:
                fo = [d for d in guide.first_order_dims if d < a0.shape[-1]]
                if fo:
                    a0 = a0.clone()
                    a0[:, :, fo] = a2[:, :, fo]
            x_t = a0

    return guide.guide_x1(x_t, prev_tail=prev_tail) if guide is not None else x_t
