#!/usr/bin/env python3
"""
Parameter-Efficient Adaptation & One-Step Distillation Baselines on Identical 640-Frame Pools
and Identical 1,500 Official LIBERO Initial States (`decisive_ext/run_baselines_lora_ofp.py`).

Directly addresses external review requests:
  1. Conventional LoRA Fine-Tuning (`lora_cfm`, `lora_cfm_guide`):
     Rank-8 LoRA (`B @ A`, zero-init `B`, Kaiming-init `A`, `alpha = 16`) on `q_proj, v_proj, o_proj`
     across all 16 Action-Expert transformer layers + `action_out_proj` (`342,407` trainable params,
     `0.076%` of 450M SmolVLA; VLM 100% frozen & verified `torch.equal` 0 drift!), trained on the
     EXACT same 640-frame pool & 300-step minibatches (`stable_seed("data", suite, seed)`) with
     standard first-order CFM (`t=1`-focused 50% `t=1` + 50% `U[0.2, 1.0]`).
  2. One-Step Shortcut / OFP Self-Distillation (`ofp_lora`, `ofp_lora_guide`):
     Same Rank-8 Action-Expert LoRA (`342,407` trainable params) trained on the EXACT same 640-frame
     pool & 300-step minibatches using the Shortcut / One-Step Flow Policy (Frans et al., ICLR 2025;
     Li et al., 2026) self-distillation objective:
         L_OFP = L_CFM(u_theta(x_t, t), x_1 - a)
               + || u_theta(x_1, 1) - 0.5 * (sg(u_1) + sg(u_half)) ||_2^2
     where `u_1 = u_base(x_1, 1)` and `u_half = u_base(x_1 - 0.5 * u_1, 0.5)` is the two-step Euler
     self-distillation teacher target from `t=1 -> 0.5 -> 0`.
  3. Clean Full-Frame `2 x 2` Control (`clean2x2_*`):
     Eliminates EVERY secondary confound between `global-t` and `t=1-focused` linear heads by holding
     100% identical:
       - Full dataset permutation (`stable_seed("data", suite, seed)`, 4,800 unique frames, NO 640-pool!)
       - Optimizer & `weight_decay = 1e-4` (`PROTOCOL["train"]`)
       - Unclipped linear readout (`rho = 1e6`) & gripper dim 6 exemption
     Varying ONLY two orthogonal binary factors:
       Factor A (Time distribution): `Global Beta(1.5, 1)` vs. `50% t=1 + 50% U[0.2, 1.0]`
       Factor B (Target): `Pure 1st-Order CFM (noise - x0) - u` vs. `Pure 2-Step Midpoint 0.5*(u_mid - u)`

Evaluates on the exact same 1,500 official LIBERO initial states and deterministic SHA256 noise seeds
(`stable_seed("noise", suite, task, init, plan)`) on the homogeneous `gulf` A40 cluster (`MUJOCO_GL=egl`),
storing episodes in `results/decisive_ext/episodes_baselines/` (never touching `decisive/`!).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "LIBERO_repo")]
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("MUJOCO_GL", "wgl" if sys.platform == "win32" else "egl")

import numpy as np
import torch
import torch.nn as nn

from chunk_guide import ChunkProximalGuide
from decisive.protocol import PROTOCOL as P, head_seed_for, protocol_hash, stable_seed
from decisive.run import ARM_DIMS, DATASET, load_base, load_data
from eb2_fm import ZeroInitEulerianHead, _copy_kv, _fused_eb2_pass, attach_eb2_to_smolvla, sample_actions_eb2
from eval_universal_vla import compute_traj_metrics, normalize, prepare_libero_batch, unnormalize
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks


class LoRALinear(nn.Module):
    """Zero-drift LoRA wrapper around a frozen nn.Linear layer (Hu et al., ICLR 2022)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        xf = x.to(dtype=torch.float32)
        delta = (xf @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + (self.scale * delta).to(dtype=base_out.dtype)


def inject_expert_lora(smolvla_model, rank: int = 8, alpha: float = 16.0) -> dict[str, nn.Parameter]:
    """Attaches rank-8 LoRA adapters to q_proj, v_proj, o_proj in all 16 Action-Expert layers + action_out_proj."""
    lora_params: dict[str, nn.Parameter] = {}
    for layer_idx, layer in enumerate(smolvla_model.vlm_with_expert.lm_expert.layers):
        attn = layer.self_attn
        for proj_name in ("q_proj", "v_proj", "o_proj"):
            orig = getattr(attn, proj_name)
            if isinstance(orig, LoRALinear):
                orig = orig.base
            wrapped = LoRALinear(orig, rank=rank, alpha=alpha)
            setattr(attn, proj_name, wrapped)
            lora_params[f"layer{layer_idx}.{proj_name}.lora_A"] = wrapped.lora_A
            lora_params[f"layer{layer_idx}.{proj_name}.lora_B"] = wrapped.lora_B

    orig_out = smolvla_model.action_out_proj
    if isinstance(orig_out, LoRALinear):
        orig_out = orig_out.base
    wrapped_out = LoRALinear(orig_out, rank=rank, alpha=alpha)
    smolvla_model.action_out_proj = wrapped_out
    lora_params["action_out_proj.lora_A"] = wrapped_out.lora_A
    lora_params["action_out_proj.lora_B"] = wrapped_out.lora_B
    return lora_params


def set_lora_state(lora_params: dict[str, nn.Parameter], state_dict: dict[str, torch.Tensor] | None):
    with torch.no_grad():
        if state_dict is None:
            for k, p in lora_params.items():
                if k.endswith("lora_B"):
                    p.zero_()
        else:
            for k, p in lora_params.items():
                p.copy_(state_dict[k].to(device=p.device, dtype=p.dtype))


def forward_velocity_with_prefix(smolvla_model, prefix_embs, prefix_pad_masks, prefix_att_masks, x_in, t_in):
    """Differentiable forward pass through the Action Expert (with LoRA active) given detached VLM prefix."""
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
    return smolvla_model.action_out_proj(suffix_out)


BASELINE_ARMS = {
    # 1. Conventional Action-Expert LoRA (342K params) on 640-frame pool
    "lora_cfm_guide": {"kind": "lora", "key": "lora_cfm", "guide": True},
    # 2. One-Step Flow Policy / Shortcut Self-Distillation LoRA (342K params) on 640-frame pool
    "ofp_lora": {"kind": "lora", "key": "ofp_lora", "guide": False},
    "ofp_lora_guide": {"kind": "lora", "key": "ofp_lora", "guide": True},
    # 3. Clean 2x2 Linear Output-Head Factorial (4,800 full frames, identical WD=1e-4, unclipped, gripper exempted)
    "c2x2_glb_1st_guide": {"kind": "head", "key": "c2x2_glb_1st", "guide": True},
    "c2x2_glb_mid_guide": {"kind": "head", "key": "c2x2_glb_mid", "guide": True},
    "c2x2_t1_1st_guide": {"kind": "head", "key": "c2x2_t1_1st", "guide": True},
    "c2x2_t1_mid_guide": {"kind": "head", "key": "c2x2_t1_mid", "guide": True},
    "c2x2_t1_hyb_guide": {"kind": "head", "key": "c2x2_t1_hyb", "guide": True},
}


def baseline_ckpt_path(out, suite, seed):
    return Path(out) / "heads_baselines" / f"{suite}_seed{seed}.pt"


def train_baselines(suite, seed, out, device, steps=300):
    from torch.utils.data import DataLoader, Subset

    assert protocol_hash() == "ef07d06ca09d22c0"
    path = baseline_ckpt_path(out, suite, seed)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("steps") == steps and "ofp_lora" in saved.get("lora", {}) and "c2x2_t1_hyb" in saved.get("heads", {}):
            print(f"skip existing {path}", flush=True)
            return

    cfg = P["train"]
    meta, tasks, idx, data = load_data(suite)

    # A. 640-frame pool (identical to `decisive_ext/run_libero_ext.py` for fair 1-to-1 comparison with t1-Hybrid!)
    if not hasattr(train_baselines, "_pool_cache") or train_baselines._pool_cache[0] != suite:
        t_c0 = time.time()
        pool_idx = np.sort(
            np.random.default_rng(stable_seed("pool", suite)).choice(idx, size=min(640, len(idx)), replace=False)
        ).tolist()
        pool = [data[i] for i in pool_idx]
        train_baselines._pool_cache = (suite, pool)
        print(f"[BASELINES {suite}] Cached 640 pool frames in {time.time() - t_c0:.1f}s", flush=True)
    _, pool = train_baselines._pool_cache
    need = steps * cfg["batch_size"]
    pool_order = np.random.default_rng(stable_seed("data", suite, seed)).choice(len(pool), size=need, replace=True).tolist()
    pool_loader = DataLoader(Subset(pool, pool_order), batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    # B. Full 4,800-frame permutation (identical to `decisive/run.py` for confounder-free Clean 2x2!)
    full_order = np.random.default_rng(stable_seed("data", suite, seed)).permutation(idx)[:need].tolist()
    full_loader = DataLoader(Subset(data, full_order), batch_size=cfg["batch_size"], shuffle=False, num_workers=0, pin_memory=True)

    # 1. Train Clean 2x2 Linear Heads on Full 4,800-Frame Stream (100% frozen base policy)
    policy, sha = load_base(suite, device)
    base_snap = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    m = policy.model
    tokenizer = m.vlm_with_expert.processor.tokenizer
    attach_eb2_to_smolvla(m)
    m.eb2_accel_head.requires_grad_(False)

    torch.manual_seed(stable_seed("clean2x2", suite, seed))
    head_names = ("c2x2_glb_1st", "c2x2_glb_mid", "c2x2_t1_1st", "c2x2_t1_mid", "c2x2_t1_hyb")
    c_heads = {
        k: ZeroInitEulerianHead(m.action_out_proj.in_features, m.action_out_proj.out_features).to(device)
        for k in head_names
    }
    c_opts = {k: torch.optim.AdamW(h.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]) for k, h in c_heads.items()}
    c_scheds = {k: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=steps, eta_min=cfg["lr_min"]) for k, o in c_opts.items()}

    captured = {}
    hook = m.action_out_proj.register_forward_pre_hook(lambda _, a: captured.__setitem__("h", a[0].detach()))
    choices = torch.tensor(cfg["dt_choices"], device=device)
    t0 = time.time()

    for step, raw in enumerate(full_loader, 1):
        b = prepare_libero_batch(raw, tasks, tokenizer, meta.stats, device)
        with torch.no_grad():
            images, img_masks = policy.prepare_images(b)
            pre = m.embed_prefix(
                images,
                img_masks,
                b["observation.language.tokens"],
                b["observation.language.attention_mask"],
                state=policy.prepare_state(b),
            )
            x0, n = b["action"], b["action"].shape[0]
            noise = m.sample_noise(x0.shape, device)

            # Global Beta(1.5, 1) branch
            t_glb = m.sample_time(n, device)
            tv_glb = t_glb.view(n, 1, 1)
            xt_glb = tv_glb * noise + (1.0 - tv_glb) * x0
            u_glb, _ = _fused_eb2_pass(m, *pre, xt_glb, t_glb)
            h_glb = captured["h"]
            dt_glb = torch.minimum(choices[torch.randint(len(choices), (n,), device=device)], (t_glb - 1e-3).clamp_min(1e-3))
            dv_glb = dt_glb.view(n, 1, 1)
            umid_glb, _ = _fused_eb2_pass(m, *pre, xt_glb - 0.5 * dv_glb * u_glb, (t_glb - 0.5 * dt_glb).clamp_min(1e-3))

            # t=1 focused branch (50% at t=1, dt=1; 50% U[0.2, 1.0])
            t_t1 = torch.empty(n, device=device).uniform_(0.2, 1.0)
            half = n // 2
            t_t1[:half] = 1.0
            tv_t1 = t_t1.view(n, 1, 1)
            xt_t1 = tv_t1 * noise + (1.0 - tv_t1) * x0
            u_t1, _ = _fused_eb2_pass(m, *pre, xt_t1, t_t1)
            h_t1 = captured["h"]
            dt_t1 = choices[torch.randint(len(choices), (n,), device=device)]
            dt_t1[:half] = 1.0
            dt_t1 = torch.minimum(dt_t1, (t_t1 - 1e-3).clamp_min(1e-3))
            dv_t1 = dt_t1.view(n, 1, 1)
            umid_t1, _ = _fused_eb2_pass(m, *pre, xt_t1 - 0.5 * dv_t1 * u_t1, (t_t1 - 0.5 * dt_t1).clamp_min(1e-3))

            c = cfg["target_clip"]
            pad = b.get("action_is_pad")
            valid = torch.ones(x0.shape[:2], device=device) if pad is None else (~pad).float()
            dim_mask = torch.ones((1, 1, x0.shape[-1]), device=device)
            dim_mask[:, :, 6] = 0.0
            w_glb = valid.unsqueeze(-1) * dim_mask * (tv_glb > cfg["t_min"]).float()
            w_t1 = valid.unsqueeze(-1) * dim_mask
            denom = valid.sum().clamp_min(1.0) * (x0.shape[-1] - 1)

            cfm_glb = (noise - x0) - u_glb
            mid_glb = 0.5 * (umid_glb - u_glb).clamp(-c, c)
            cfm_t1 = (noise - x0) - u_t1
            mid_t1 = 0.5 * (umid_t1 - u_t1).clamp(-c, c)

        specs = {
            "c2x2_glb_1st": (h_glb, cfm_glb, w_glb),
            "c2x2_glb_mid": (h_glb, mid_glb, w_glb),
            "c2x2_t1_1st": (h_t1, cfm_t1, w_t1),
            "c2x2_t1_mid": (h_t1, mid_t1, w_t1),
            "c2x2_t1_hyb": (h_t1, 0.5 * cfm_t1 + 0.5 * mid_t1, w_t1),
        }
        for k, (hk, tk, wk) in specs.items():
            loss = (((c_heads[k](hk) - tk) ** 2) * wk).sum() / denom
            c_opts[k].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(c_heads[k].parameters(), cfg["grad_clip"])
            c_opts[k].step()
            c_scheds[k].step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"[CLEAN2x2 {suite} seed{seed}] {step}/{steps} ({time.time() - t0:.0f}s)", flush=True)

    hook.remove()
    drifted = [k for k in base_snap if not torch.equal(policy.state_dict()[k].detach().cpu(), base_snap[k])]
    if drifted:
        raise RuntimeError(f"Drift after clean2x2: {drifted[:3]}")

    # 2. Train Rank-8 Action-Expert LoRA (`lora_cfm` & `ofp_lora`) on Exact 640-Frame Pool
    lora_results = {}
    n_lora_params = 0
    for lora_mode in ("lora_cfm", "ofp_lora"):
        pol_l, _ = load_base(suite, device)
        vlm_snap = {
            k: v.detach().cpu().clone()
            for k, v in pol_l.state_dict().items()
            if "lm_expert" not in k and "action_out_proj" not in k
        }
        ml = pol_l.model
        torch.manual_seed(stable_seed(lora_mode, suite, seed))
        l_params = inject_expert_lora(ml, rank=8, alpha=16.0)
        n_lora_params = sum(p.numel() for p in l_params.values())
        opt = torch.optim.AdamW(list(l_params.values()), lr=1e-4, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
        t_l0 = time.time()

        for step, raw in enumerate(pool_loader, 1):
            b = prepare_libero_batch(raw, tasks, tokenizer, meta.stats, device)
            with torch.no_grad():
                images, img_masks = pol_l.prepare_images(b)
                pre = ml.embed_prefix(
                    images,
                    img_masks,
                    b["observation.language.tokens"],
                    b["observation.language.attention_mask"],
                    state=pol_l.prepare_state(b),
                )
                x0, n = b["action"], b["action"].shape[0]
                noise = ml.sample_noise(x0.shape, device)
                t_b = torch.empty(n, device=device).uniform_(0.2, 1.0)
                half = n // 2
                t_b[:half] = 1.0
                tv = t_b.view(n, 1, 1)
                x_t = tv * noise + (1.0 - tv) * x0
                pad = b.get("action_is_pad")
                valid = torch.ones(x0.shape[:2], device=device) if pad is None else (~pad).float()
                w_all = valid.unsqueeze(-1)
                denom_all = valid.sum().clamp_min(1.0) * x0.shape[-1]

                if lora_mode == "ofp_lora":
                    # Frozen base teacher 2-step Euler shortcut target from t=1 -> 0.5 -> 0
                    # Use `m` (the untouched frozen base model from step 1, with eb2_accel_head zeroed)
                    t_ones = torch.ones(n, device=device)
                    t_halves = torch.full((n,), 0.5, device=device)
                    m.eb2_accel_head.weight.zero_()
                    m.eb2_accel_head.bias.zero_()
                    u1_t, _ = _fused_eb2_pass(m, *pre, noise, t_ones)
                    x_half = noise - 0.5 * u1_t
                    uhalf_t, _ = _fused_eb2_pass(m, *pre, x_half, t_halves)
                    u_ofp_target = 0.5 * (u1_t + uhalf_t)

            u_pred = forward_velocity_with_prefix(ml, *pre, x_t, t_b)
            loss_cfm = (((u_pred - (noise - x0)) ** 2) * w_all).sum() / denom_all
            if lora_mode == "ofp_lora":
                u_1step = forward_velocity_with_prefix(ml, *pre, noise, torch.ones(n, device=device))
                loss_sc = (((u_1step - u_ofp_target) ** 2) * w_all).sum() / denom_all
                loss = 0.5 * loss_cfm + 0.5 * loss_sc
            else:
                loss = loss_cfm

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(l_params.values()), 1.0)
            opt.step()
            sched.step()
            if step == 1 or step % 100 == 0 or step == steps:
                print(f"[{lora_mode} {suite} seed{seed}] {step}/{steps} loss={loss.item():.4f} ({time.time()-t_l0:.0f}s)", flush=True)

        # Verify 0 drift on all non-LoRA base tensors (including VLM vision & language backbone)
        cur_sd = pol_l.state_dict()
        vlm_drift = [k for k, v in vlm_snap.items() if not torch.equal(cur_sd[k].detach().cpu(), v)]
        if vlm_drift:
            raise RuntimeError(f"VLM drift in {lora_mode}: {vlm_drift[:3]}")
        lora_results[lora_mode] = {k: p.detach().cpu().clone() for k, p in l_params.items()}
        del pol_l
        torch.cuda.empty_cache()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "heads": {k: h.state_dict() for k, h in c_heads.items()},
            "lora": lora_results,
            "lora_trainable_params": n_lora_params,
            "base_sha": sha,
            "base_protocol": protocol_hash(),
            "suite": suite,
            "seed": seed,
            "steps": steps,
        },
        tmp,
    )
    os.replace(tmp, path)
    print(f"Saved {path} (lora_params={n_lora_params})", flush=True)


@torch.no_grad()
def evaluate_baselines(suite, out, device, shard, n_shards, arms_filter=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    assert protocol_hash() == "ef07d06ca09d22c0"
    # Policy 1: Clean 100% frozen policy for linear heads
    policy_head, sha = load_base(suite, device)
    attach_eb2_to_smolvla(policy_head.model)

    # Policy 2: Frozen base policy with switchable Rank-8 LoRA adapters
    policy_lora, _ = load_base(suite, device)
    attach_eb2_to_smolvla(policy_lora.model)
    lora_params = inject_expert_lora(policy_lora.model, rank=8, alpha=16.0)

    ckpts = {}
    for s in P["train_seeds"]:
        saved = torch.load(baseline_ckpt_path(out, suite, s), map_location=device, weights_only=True)
        if saved["base_sha"] != sha:
            raise RuntimeError(f"SHA mismatch for {suite} seed{s}")
        ckpts[s] = saved

    raw = LeRobotDatasetMetadata(DATASET).stats
    stats = {
        n: torch.as_tensor(raw[k][v], device=device, dtype=torch.float32)
        for n, k, v in [("sm", "observation.state", "mean"), ("ss", "observation.state", "std"),
                        ("am", "action", "mean"), ("as", "action", "std")]
    }
    guide = ChunkProximalGuide(**P["guide"])
    tokenizer = policy_head.model.vlm_with_expert.processor.tokenizer
    ts, max_steps = benchmark.get_benchmark_dict()[suite](), P["suites"][suite]["max_steps"]

    active_arms = [a for a in BASELINE_ARMS if (not arms_filter or a in arms_filter)]
    res = Path(out) / "episodes_baselines" / f"{suite}_{shard}of{n_shards}.jsonl"
    res.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in res.parent.glob(f"{suite}_*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["task"], r["init"]))

    with open(res, "a") as f:
        for task_id in range(P["n_tasks"]):
            todo = [
                (i, a)
                for i in range(P["n_init"])
                if (task_id * P["n_init"] + i) % n_shards == shard
                for a in active_arms
                if (a, task_id, i) not in done
            ]
            if not todo:
                continue
            task, inits = ts.get_task(task_id), ts.get_task_init_states(task_id)
            env = OffScreenRenderEnv(
                bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                camera_heights=256,
                camera_widths=256,
            )
            cams = [v for k, v in env.env._observables.items() if "image" in k]
            tok = tokenizer([task.language], return_tensors="pt", padding="max_length", max_length=32, truncation=True)
            lang = (tok["input_ids"].to(device), tok["attention_mask"].to(device, torch.bool))

            for init, arm in todo:
                spec = BASELINE_ARMS[arm]
                seed, t0 = head_seed_for(task_id, init), time.time()
                key = (suite, task_id, init)

                if spec["kind"] == "head":
                    pol = policy_head
                    sd = ckpts[seed]["heads"][spec["key"]]
                    scaled = {k: (-2.0 * v.clone()) for k, v in sd.items()}
                    for v in scaled.values():
                        v[6] = 0.0
                    pol.model.eb2_accel_head.load_state_dict(scaled)
                    rho_val = 1e6
                else:
                    pol = policy_lora
                    set_lora_state(lora_params, ckpts[seed]["lora"][spec["key"]])
                    rho_val = 0.0

                for c in cams:
                    c.set_enabled(False)
                env.seed(stable_seed("env", *key) % 2**31)
                env.reset()
                obs = env.set_init_state(inits[init])
                for _ in range(P["settle_steps"]):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

                t, success, tail, chunks, plan = 0, False, None, [], 0
                while t < max_steps and not success:
                    for c in cams:
                        c.set_enabled(True)
                    obs = env.env._get_observations(force_update=True)
                    for c in cams:
                        c.set_enabled(False)

                    def image(name):
                        x = torch.from_numpy(obs[name][::-1, ::-1].copy()).permute(2, 0, 1)[None]
                        return x.to(device, torch.float32) / 255.0

                    st = np.concatenate(
                        [obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
                    ).astype(np.float32)
                    batch = {
                        "observation.images.image": image("agentview_image"),
                        "observation.images.image2": image("robot0_eye_in_hand_image"),
                        "observation.state": normalize(torch.from_numpy(st)[None].to(device), stats["sm"], stats["ss"]),
                        "observation.language.tokens": lang[0],
                        "observation.language.attention_mask": lang[1],
                    }
                    g = torch.Generator().manual_seed(stable_seed("noise", *key, plan))
                    noise = torch.randn((1, 16, pol.model.config.max_action_dim), generator=g).to(device)
                    imgs, imasks = pol.prepare_images(batch)
                    out_act = sample_actions_eb2(
                        pol.model,
                        imgs,
                        imasks,
                        batch["observation.language.tokens"],
                        batch["observation.language.attention_mask"],
                        pol.prepare_state(batch),
                        num_steps=1,
                        guide=guide if spec["guide"] else None,
                        prev_tail=tail if spec["guide"] else None,
                        noise=noise,
                        rho=rho_val,
                    )
                    norm = out_act.unsqueeze(0) if out_act.ndim == 2 else out_act
                    k_exec = P["exec_steps"]
                    tail = torch.cat([norm[:, k_exec:], norm[:, -1:].expand(-1, k_exec, -1)], dim=1)
                    chunk = unnormalize(norm, stats["am"], stats["as"])[0].cpu().numpy()
                    done_actions = []
                    for a_step in chunk[:k_exec]:
                        if t >= max_steps or success:
                            break
                        obs, _, done_flag, _ = env.step(a_step.tolist())
                        done_actions.append(a_step)
                        success, t = bool(done_flag), t + 1
                    chunks.append(np.asarray(done_actions))
                    plan += 1

                d2, bd2 = compute_traj_metrics(chunks, ARM_DIMS)
                rec = {
                    "suite": suite,
                    "task": int(task_id),
                    "init": int(init),
                    "arm": arm,
                    "head_seed": int(seed),
                    "success": int(success),
                    "steps": int(t),
                    "d2": float(d2),
                    "bd2": float(bd2),
                    "base_sha": sha[:16],
                    "sec": round(time.time() - t0, 2),
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[BASE {suite} t{task_id} i{init}] {arm:20s} succ={rec['success']} {rec['sec']}s", flush=True)
            env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--suite", choices=list(P["suites"]), action="append")
    ap.add_argument("--arm", choices=list(BASELINE_ARMS), action="append")
    ap.add_argument("--out", default=str(REPO / "results" / "decisive_ext"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()
    device = torch.device("cuda")
    for suite in a.suite or list(P["suites"]):
        if a.cmd == "train":
            for s in P["train_seeds"]:
                train_baselines(suite, s, a.out, device, steps=a.steps)
        else:
            evaluate_baselines(suite, a.out, device, a.shard, a.n_shards, arms_filter=set(a.arm) if a.arm else None)


if __name__ == "__main__":
    main()
