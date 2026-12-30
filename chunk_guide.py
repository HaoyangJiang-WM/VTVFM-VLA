"""
Zero-intrusion inference-time chunk continuity & smoothness guidance (ChunkGuide)
for any 1st-order Flow Matching VLA (SmolVLA, PI05, FastWAM).

Works with ZERO retraining and ZERO flow-field modification:
At each ODE step, projects the implied clean chunk x1_hat onto a smooth,
boundary-consistent manifold via a closed-form (H x H) proximal solve on
continuous action dimensions, leaving discrete gripper dimensions untouched.
"""
import torch


class ChunkProximalGuide:
    """Closed-form proximal operator for temporal smoothness and chunk-boundary continuity."""

    def __init__(
        self,
        horizon: int = 50,
        smooth_alpha: float = 0.5,
        anchor_beta: float = 2.0,
        anchor_len: int = 4,
        first_order_dims: tuple[int, ...] = (6,),
        blend: float = 0.5,
    ):
        self.horizon = horizon
        self.smooth_alpha = smooth_alpha
        self.anchor_beta = anchor_beta
        self.anchor_len = anchor_len
        self.first_order_dims = tuple(first_order_dims)
        self.blend = blend
        self._cached_mats: dict[tuple[str, torch.dtype, int, float], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_solve_matrix(self, device: torch.device, dtype: torch.dtype, has_anchor: bool, noise_scale: float = 1.0) -> torch.Tensor:
        s_key = round(float(noise_scale), 4)
        key = (str(device), dtype, 1 if has_anchor else 0, s_key)
        if key in self._cached_mats:
            return self._cached_mats[key][0]

        H = self.horizon
        eye = torch.eye(H, device=device, dtype=torch.float32)
        D2 = torch.zeros((max(H - 2, 0), H), device=device, dtype=torch.float32)
        for i in range(H - 2):
            D2[i, i] = 1.0
            D2[i, i + 1] = -2.0
            D2[i, i + 2] = 1.0
        A = eye + (self.smooth_alpha * s_key) * (D2.T @ D2)

        if has_anchor and self.anchor_beta > 0.0 and self.anchor_len > 0:
            k = min(self.anchor_len, H)
            w = torch.linspace(1.0, 0.25, k, device=device, dtype=torch.float32)
            for i in range(k):
                A[i, i] += (self.anchor_beta * s_key) * w[i]

        A_inv = torch.linalg.inv(A).to(dtype=dtype)
        self._cached_mats[key] = (A_inv, A)
        return A_inv

    @torch.no_grad()
    def guide_x1(
        self,
        x1_hat: torch.Tensor,
        prev_tail: torch.Tensor | None = None,
        t_scalar: float | None = None,
    ) -> torch.Tensor:
        """
        Apply Bayesian SNR-matched proximal smoothness + boundary continuity to implied clean chunk x1_hat.
        When t_scalar in (0, 1] is provided, scales regularization by t^2 (the exact prior white-noise
        variance along x_t = t * x_1 + (1 - t) * a), leaving N=1 (t=1) unchanged while preventing
        multi-step (R_alpha)^N over-smoothing compounding as t -> 0!
        """
        x_orig = x1_hat
        if x_orig.ndim == 2:
            x1_hat = x_orig.unsqueeze(0)
            if prev_tail is not None and prev_tail.ndim == 2:
                prev_tail = prev_tail.unsqueeze(0)
        B, H, D = x1_hat.shape
        arm_dims = [d for d in range(D) if d not in self.first_order_dims]
        noise_scale = float(t_scalar) ** 2 if t_scalar is not None else 1.0
        if not arm_dims or noise_scale <= 1e-6 or (self.smooth_alpha <= 0.0 and (prev_tail is None or self.anchor_beta <= 0.0)):
            return x_orig

        has_anchor = prev_tail is not None and self.anchor_beta > 0.0 and self.anchor_len > 0
        A_inv = self._get_solve_matrix(x1_hat.device, torch.float32, has_anchor, noise_scale=noise_scale)

        x_arm = x1_hat[:, :, arm_dims].float()
        rhs = x_arm.clone()
        if has_anchor:
            k = min(self.anchor_len, H, prev_tail.shape[1])
            w = torch.linspace(1.0, 0.25, k, device=x1_hat.device, dtype=torch.float32).view(1, k, 1)
            rhs[:, :k, :] += (self.anchor_beta * round(noise_scale, 4)) * w * prev_tail[:, :k, arm_dims].float()

        # Solve A @ x_proj = rhs along horizon dim
        x_proj = torch.einsum("ij,bjd->bid", A_inv, rhs)
        out = x1_hat.clone()
        eff_blend = self.blend * (float(t_scalar) if t_scalar is not None else 1.0)
        out[:, :, arm_dims] = ((1.0 - eff_blend) * x_arm + eff_blend * x_proj).to(dtype=x1_hat.dtype)
        return out[0] if x_orig.ndim == 2 else out


def sample_actions_with_guide(
    smolvla_model,
    images,
    img_masks,
    lang_tokens,
    lang_masks,
    state,
    guide: ChunkProximalGuide | None = None,
    prev_tail: torch.Tensor | None = None,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in replacement for SmolVLA VLAFlowMatching.sample_actions with optional ChunkProximalGuide."""
    bsize = state.shape[0]
    device = state.device
    if noise is None:
        actions_shape = (bsize, smolvla_model.config.chunk_size, smolvla_model.config.max_action_dim)
        noise = smolvla_model.sample_noise(actions_shape, device)

    prefix_embs, prefix_pad_masks, prefix_att_masks = smolvla_model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks, state=state
    )
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    _, past_key_values = smolvla_model.vlm_with_expert.forward(
        attention_mask=prefix_att_2d_masks,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=smolvla_model.config.use_cache,
    )

    num_steps = smolvla_model.config.num_steps
    dt = -1.0 / num_steps
    x_t = noise
    time = torch.tensor(1.0, dtype=torch.float32, device=device)

    for _ in range(num_steps):
        expanded_time = time.expand(bsize)
        kv_step = past_key_values
        if hasattr(past_key_values, "layers"):
            from transformers.cache_utils import DynamicCache
            kv_step = DynamicCache()
            for layer_idx, layer in enumerate(past_key_values.layers):
                if hasattr(layer, "keys") and layer.keys is not None:
                    kv_step.update(layer.keys, layer.values, layer_idx)
        v_t = smolvla_model.denoise_step(
            x_t=x_t,
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=kv_step,
            timestep=expanded_time,
        )
        if guide is not None:
            # NOISE_AT_ONE: x_t = t * noise + (1 - t) * x1, v_t = noise - x1 => x1_hat = x_t - t * v_t
            t_scalar = float(time.item())
            x1_hat = x_t - t_scalar * v_t
            x1_guided = guide.guide_x1(x1_hat, prev_tail=prev_tail, t_scalar=t_scalar)
            if t_scalar > 1e-4:
                v_t = (x_t - x1_guided) / t_scalar
        x_t = x_t + dt * v_t
        time = time + dt

    return x_t
