"""
Zero-Intrusion 2nd-Order Taylor Flow Matching (Taylor2-FM) for VLAs.

Preserves the 1st-order input space (no noisy v_t concatenation) and pretrained
backbone features identically at initialization, while adding a zero-initialized
2nd-order acceleration head `accel_out_proj(suffix_out)` on the same forward pass.

ODE update in NOISE_AT_ONE (t=1 noise -> t=0 clean action):
    x_{t - dt} = x_t - dt * u_theta(x_t, t) + 0.5 * dt^2 * a_theta(x_t, t)

At inference, both u_theta and a_theta are produced in a SINGLE forward pass
(zero extra transformer compute), eliminating O(dt^2) Euler truncation error at N=1, 2.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks


class ZeroInitAccelHead(nn.Module):
    """Zero-initialized 2nd-order acceleration head on action-expert hidden states."""

    def __init__(self, hidden_size: int, action_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, action_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, suffix_out: torch.Tensor) -> torch.Tensor:
        return self.proj(suffix_out)


def attach_taylor2_to_smolvla(smolvla_model) -> ZeroInitAccelHead:
    hidden = smolvla_model.action_out_proj.in_features
    action_dim = smolvla_model.action_out_proj.out_features
    head = ZeroInitAccelHead(hidden, action_dim).to(
        device=smolvla_model.action_out_proj.weight.device,
        dtype=torch.float32,
    )
    smolvla_model.accel_out_proj = head
    return head


def _copy_past_kv(past_kv):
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


def smolvla_denoise_2nd_order(
    smolvla_model,
    prefix_pad_masks: torch.Tensor,
    past_key_values,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single forward pass returning both 1st-order velocity u and 2nd-order acceleration a."""
    action_emb = smolvla_model.action_in_proj(x_t)
    device = x_t.device
    bsize = x_t.shape[0]
    dtype = action_emb.dtype

    from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding

    time_emb = create_sinusoidal_pos_embedding(
        timestep, smolvla_model.vlm_with_expert.expert_hidden_size, min_period=4e-3, max_period=4.0, device=device
    ).to(dtype=dtype)
    time_emb = time_emb[:, None, :].expand_as(action_emb)
    action_time_emb = torch.cat([action_emb, time_emb], dim=2)
    action_time_emb = smolvla_model.action_time_mlp_out(F.silu(smolvla_model.action_time_mlp_in(action_time_emb)))

    suffix_pad_masks = torch.ones(bsize, action_time_emb.shape[1], dtype=torch.bool, device=device)
    prefix_len = prefix_pad_masks.shape[1]
    suffix_len = suffix_pad_masks.shape[1]
    prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsize, suffix_len, prefix_len)
    att_masks = torch.tensor([1] * suffix_len, dtype=action_time_emb.dtype, device=device)[None, :].expand(bsize, suffix_len)
    suffix_att_2d = make_att_2d_masks(suffix_pad_masks, att_masks)
    full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

    outputs_embeds, _ = smolvla_model.vlm_with_expert.forward(
        attention_mask=full_att_2d,
        position_ids=position_ids,
        past_key_values=_copy_past_kv(past_key_values),
        inputs_embeds=[None, action_time_emb],
        use_cache=smolvla_model.config.use_cache,
    )
    suffix_out = outputs_embeds[1][:, -smolvla_model.config.chunk_size :].to(dtype=torch.float32)
    u = smolvla_model.action_out_proj(suffix_out)
    a = smolvla_model.accel_out_proj(suffix_out)
    return u, a


def taylor2_smolvla_loss(
    smolvla_model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
    actions,
    action_is_pad=None,
    teacher_model=None,
    a_weight: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """
    Train 1st-order velocity u_theta + 2nd-order acceleration a_theta:
      1. L_u: standard 1st-order FM loss on full batch (never weakens 1st-order!).
      2. L_a: 2nd-order Taylor step matching 4-step teacher ODE rollout on [t, t-dt]:
              u_eff = u_theta - 0.5 * dt * a_theta  matches  (x_t - x_{t-dt}^teacher) / dt.
    """
    B = actions.shape[0]
    device = actions.device
    noise = smolvla_model.sample_noise(actions.shape, device)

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
        use_cache=True,
    )

    # 1. Full-batch 1st-order FM loss on u_theta (anchored to actions)
    t_b = smolvla_model.sample_time(B, device)
    t_view = t_b.view(B, 1, 1)
    x_t = t_view * noise + (1.0 - t_view) * actions
    u_target = noise - actions

    u_pred, a_pred = smolvla_denoise_2nd_order(smolvla_model, prefix_pad_masks, past_kv, x_t, t_b)
    loss_u = F.mse_loss(u_pred, u_target, reduction="none")

    # 2. 2nd-order Taylor curvature loss on macro-steps dt in {0.25, 0.5, 1.0}
    dt_choices = torch.tensor([0.25, 0.5, 1.0], device=device)
    dt_macro = dt_choices[torch.randint(0, len(dt_choices), (B,), device=device)]
    dt_macro = torch.minimum(dt_macro, t_b)  # ensure t - dt_macro >= 0
    dt_view = dt_macro.view(B, 1, 1).clamp_min(1e-3)

    t_model = teacher_model if teacher_model is not None else smolvla_model
    with torch.no_grad():
        if teacher_model is not None:
            t_embs, t_pad, t_att = teacher_model.embed_prefix(
                images, img_masks, lang_tokens, lang_masks, state=state
            )
            _, kv_t = teacher_model.vlm_with_expert.forward(
                attention_mask=make_att_2d_masks(t_pad, t_att),
                position_ids=torch.cumsum(t_pad, dim=1) - 1,
                past_key_values=None,
                inputs_embeds=[t_embs, None],
                use_cache=True,
            )
        else:
            t_pad, kv_t = prefix_pad_masks, past_kv

        # 4-substep teacher ODE rollout from t_b to t_b - dt_macro
        n_sub = 4
        sub_dt = dt_view / n_sub
        x_roll = x_t.clone()
        for s in range(n_sub):
            t_sub = t_b - s * (dt_macro / n_sub)
            u_sub = t_model.denoise_step(
                x_t=x_roll,
                prefix_pad_masks=t_pad,
                past_key_values=_copy_past_kv(kv_t),
                timestep=t_sub,
            )
            x_roll = x_roll - sub_dt * u_sub
        u_eff_target = (x_t - x_roll) / dt_view

    # Taylor 2nd-order effective velocity: u_eff = u_pred - 0.5 * dt * a_pred
    # Detach u_pred in L_a so L_a cleanly trains the 2nd-order curvature a_pred without distorting u_pred!
    u_eff_pred = u_pred.detach() - 0.5 * dt_view * a_pred
    loss_a = F.mse_loss(u_eff_pred, u_eff_target, reduction="none")

    if action_is_pad is not None:
        m = (~action_is_pad).float().unsqueeze(-1)
        denom = m.sum().clamp_min(1.0) * actions.shape[-1]
        loss_u = (loss_u * m).sum() / denom
        loss_a = (loss_a * m).sum() / denom
    else:
        loss_u = loss_u.mean()
        loss_a = loss_a.mean()

    total = loss_u + a_weight * loss_a
    return total, {"loss_u": float(loss_u.item()), "loss_a": float(loss_a.item())}


@torch.no_grad()
def sample_actions_taylor2(
    smolvla_model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
    num_steps: int = 2,
    noise: torch.Tensor | None = None,
    guide=None,
    prev_tail: torch.Tensor | None = None,
) -> torch.Tensor:
    """2nd-order Taylor Flow Matching ODE integration."""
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
        use_cache=True,
    )

    dt = 1.0 / num_steps
    x_t = noise
    for k in range(num_steps):
        t_scalar = 1.0 - k * dt
        t_cur = torch.full((bsize,), t_scalar, device=device, dtype=torch.float32)
        u_pred, a_pred = smolvla_denoise_2nd_order(smolvla_model, prefix_pad_masks, past_kv, x_t, t_cur)
        u_eff = u_pred - 0.5 * dt * a_pred
        if guide is not None and t_scalar > 1e-4:
            x1_hat = x_t - t_scalar * u_eff
            x1_guided = guide.guide_x1(x1_hat, prev_tail=prev_tail)
            u_eff = (x_t - x1_guided) / t_scalar
        x_t = x_t - dt * u_eff
    return x_t
