#!/usr/bin/env python3
"""
Cross-Backbone 6B Video World-Action Model (`FastWAM`: Wan2.2-TI2V-5B + 1B ActionDiT)
400-Unique-Episode Frozen-Backbone Orthogonal Evaluation (`4 LIBERO suites x 10 tasks x 10 official init states`).

Guarantees 100% Zero Backbone Drift on the 6B WAM:
  - Freezes 100% of `Wan2.2-TI2V-5B` + `1B ActionDiT` (`assert 0` drifted backbone tensors!)
  - Trains 3 independent seeds `{0, 1, 2}` of lightweight linear heads on `action_expert.head`
    (`7,175` params/head = `0.00012%` of 6B parameters, discrete gripper dim 6 exempted):
      * `t1_readout`: Pure 1st-order CFM residual `(noise - x0) - u` focused 50% at `t = 1.0` (unclipped)
      * `t1_hybrid`: 50% 1st-order CFM residual + 50% two-step midpoint `0.5 * (u_mid - u)` focused 50% at `t = 1.0` (unclipped)
      * `eb2`: Pure midpoint curvature `(u_mid - u)` (`rho = 0.15` trust-region)
  - Evaluates `10` tasks x `10` official initial states = `100` unique paired episodes per suite across
    4 suites (`libero_spatial`, `libero_goal`, `libero_object`, `libero_10` -> `400` unique episodes per arm = `2,800` episodes total!),
    rotating head training seed `(task + init) % 3` and pairing exact `(suite, task, init, plan)` Gaussian noise draws across 7 arms:
      1. `euler` (`NFE = 1`)
      2. `act_ema` (`NFE = 1`, Zhao et al. RSS 2023 overlapping chunk EMA `exp(-0.01 * age)`, gripper dim 6 exempted)
      3. `seqguide` (`NFE = 1`, zero-training boundary-anchored Cholesky smoother, gripper dim 6 exempted)
      4. `t1_readout_guide` (`NFE = 1`, 1st-order `t=1` linear calibration + `SeqGuide`)
      5. `t1_hybrid_guide` (`NFE = 1`, hybrid `t=1` linear calibration + `SeqGuide`)
      6. `eb2_guide` (`NFE = 1`, midpoint curvature head + `SeqGuide`)
      7. `euler_nfe2` (`NFE = 2` Euler)
"""
import argparse
import collections
import json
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from chunk_guide import ChunkProximalGuide
from decisive.protocol import head_seed_for, stable_seed
from eval_universal_vla import compute_traj_metrics
from fastwam_multisuite_eb2 import (
    FASTWAM_ROOT,
    _wam_raw_velocity,
    ensure_prompt_cache_all,
    get_fwam_base_paths,
)
from fastwam_vtv_finetune_eval import (
    LiberoFastWAMDataset,
    build_fastwam_model_and_processor,
    center_crop_resize_np,
    compute_video_cache_batch,
)

WAM_SUITES = ["libero_spatial", "libero_goal", "libero_object", "libero_10"]
TRAIN_SEEDS = [0, 1, 2]
HORIZON = 32
REPLAN_STEPS = 10
ARM_DIMS = [0, 1, 2, 3, 4, 5]

WAM_ARMS = {
    "euler": {"nfe": 1, "head": None, "guide": False, "act_ema": False, "rho": 0.0},
    "act_ema": {"nfe": 1, "head": None, "guide": False, "act_ema": True, "rho": 0.0},
    "seqguide": {"nfe": 1, "head": None, "guide": True, "act_ema": False, "rho": 0.0},
    "t1_readout_guide": {"nfe": 1, "head": "t1_readout", "guide": True, "act_ema": False, "rho": 1e6},
    "t1_hybrid_guide": {"nfe": 1, "head": "t1_hybrid", "guide": True, "act_ema": False, "rho": 1e6},
    "eb2_guide": {"nfe": 1, "head": "eb2", "guide": True, "act_ema": False, "rho": 0.15},
    "euler_nfe2": {"nfe": 2, "head": None, "guide": False, "act_ema": False, "rho": 0.0},
}


class CaptureHeadWrapper(nn.Module):
    """Preserves exact base_head output while capturing detached pre-head hidden features `h`."""

    def __init__(self, base_head: nn.Linear):
        super().__init__()
        self.base_head = base_head
        self.last_h: torch.Tensor | None = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        self.last_h = h.detach().float()
        return self.base_head(h)


def wam_head_path(out, seed: int) -> Path:
    return Path(out) / "heads_fastwam" / f"libero_wam_seed{seed}.pt"


def make_zero_linear(in_dim: int, out_dim: int, device) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim, device=device, dtype=torch.float32)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def train_wam_heads(out: str, steps: int = 300, batch_size: int = 4, grad_accum: int = 2):
    needed = [s for s in TRAIN_SEEDS if not wam_head_path(out, s).exists()]
    if not needed:
        print("All 3 FastWAM frozen-backbone head seeds already trained; skipping!", flush=True)
        return

    prompt_cache = ensure_prompt_cache_all()
    ckpt_path, stats_path = get_fwam_base_paths()
    model, processor, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda", load_text_encoder=False)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    if not isinstance(model.action_expert.head, CaptureHeadWrapper):
        model.action_expert.head = CaptureHeadWrapper(model.action_expert.head)
    in_dim = model.action_expert.head.base_head.in_features
    out_dim = model.action_expert.head.base_head.out_features

    # Snapshot ALL 100% of 6B FastWAM parameters (Wan2.2-TI2V-5B video DiT + 1B ActionDiT + proprio_encoder) to assert 0 backbone drift!
    snap_full = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if not k.startswith("action_expert.head.")
    }
    snap_base_head = {k: v.detach().cpu().clone() for k, v in model.action_expert.head.base_head.state_dict().items()}

    ds = LiberoFastWAMDataset(processor, action_horizon=HORIZON)
    t_c0 = time.time()
    pool_idx = np.sort(np.random.default_rng(stable_seed("wam_pool")).choice(len(ds), size=640, replace=False)).tolist()
    wam_pool = [ds[i] for i in pool_idx]
    print(f"[FastWAM] Cached {len(wam_pool)} dataset frames sequentially in {time.time() - t_c0:.1f}s!", flush=True)
    default_key = next(iter(prompt_cache.keys()))
    dt_choices = torch.tensor([0.25, 0.5, 1.0], device=model.device)

    for seed in needed:
        path = wam_head_path(out, seed)
        torch.manual_seed(stable_seed("wam_train", seed))
        rng = np.random.default_rng(stable_seed("wam_data", seed))
        need_frames = steps * batch_size * grad_accum
        order = rng.choice(len(wam_pool), size=need_frames, replace=True).tolist()
        loader = DataLoader(Subset(wam_pool, order), batch_size=batch_size, shuffle=False, num_workers=0)
        it = iter(loader)

        heads = {k: make_zero_linear(in_dim, out_dim, model.device) for k in ("t1_readout", "t1_hybrid", "eb2")}
        opts = {k: torch.optim.AdamW(h.parameters(), lr=1e-4, weight_decay=1e-3) for k, h in heads.items()}
        scheds = {k: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=steps, eta_min=1e-5) for k, o in opts.items()}

        dim_mask = torch.ones((1, 1, out_dim), device=model.device)
        dim_mask[:, :, 6] = 0.0  # Gripper dim 6 strictly untouched
        t0 = time.time()

        for step in range(1, steps + 1):
            for o in opts.values():
                o.zero_grad(set_to_none=True)
            row = {k: 0.0 for k in heads}

            for _ in range(grad_accum):
                batch = next(it)
                ctxs, masks = [], []
                for p_str in batch["prompt"]:
                    c, m = prompt_cache.get(p_str, prompt_cache[default_key])
                    ctxs.append(c)
                    masks.append(m)
                ctx_b = torch.cat(ctxs, dim=0).to(device=model.device, dtype=model.torch_dtype)
                mask_b = torch.cat(masks, dim=0).to(device=model.device)

                with torch.no_grad():
                    vk, vv, ctx_p, ctx_mask_p, action_attn_mask = compute_video_cache_batch(
                        model, batch["image"], batch["proprio"], ctx_b, mask_b
                    )
                    x0 = batch["action"].to(device=model.device, dtype=model.torch_dtype)
                    B = x0.shape[0]
                    noise = torch.randn_like(x0)

                    # 50% mass at t = 1.0, dt = 1.0 (direct NFE=1 query calibration), 50% uniform in [0.2, 1.0]
                    t_b = torch.empty(B, device=model.device, dtype=torch.float32).uniform_(0.2, 1.0)
                    half = B // 2
                    t_b[:half] = 1.0
                    ts = (t_b * 1000.0).to(dtype=x0.dtype)
                    noisy_act = model.train_action_scheduler.add_noise(x0, noise, ts)

                    u_pred = model._denoise_action_with_video_cache(
                        latents_action=noisy_act,
                        timestep_action=ts,
                        context=ctx_p,
                        context_mask=ctx_mask_p,
                        video_cache_k=vk,
                        video_cache_v=vv,
                        action_attention_mask=action_attn_mask,
                    ).float()
                    h = model.action_expert.head.last_h

                    dt_m = dt_choices[torch.randint(0, 3, (B,), device=model.device)]
                    dt_m[:half] = 1.0
                    dt_m = torch.minimum(dt_m, (t_b - 1e-3).clamp_min(1e-3))
                    dv = dt_m.view(B, 1, 1)

                    x_mid = (noisy_act.float() - 0.5 * dv * u_pred).to(dtype=x0.dtype)
                    ts_mid = ((t_b - 0.5 * dt_m).clamp_min(1e-3) * 1000.0).to(dtype=x0.dtype)
                    u_mid = model._denoise_action_with_video_cache(
                        latents_action=x_mid,
                        timestep_action=ts_mid,
                        context=ctx_p,
                        context_mask=ctx_mask_p,
                        video_cache_k=vk,
                        video_cache_v=vv,
                        action_attention_mask=action_attn_mask,
                    ).float()

                    # FastWAM CFM velocity target: noisy_act = t*noise + (1-t)*x0 => target velocity is (noise - x0)
                    cfm_res = (noise.float() - x0.float()) - u_pred
                    mid_diff = (u_mid - u_pred).clamp(-3.0, 3.0)
                    denom = B * HORIZON * (out_dim - 1)

                for k, head in heads.items():
                    pred = head(h)
                    if k == "t1_readout":
                        err = pred - cfm_res
                    elif k == "t1_hybrid":
                        err = pred - (0.5 * cfm_res + 0.5 * 0.5 * mid_diff)
                    else:
                        err = (-0.5 * dv * pred) - mid_diff
                    loss = (((err ** 2) * dim_mask).sum() / denom) / grad_accum
                    loss.backward()
                    row[k] += float(loss.item())

            for k in heads:
                torch.nn.utils.clip_grad_norm_(heads[k].parameters(), 1.0)
                opts[k].step()
                scheds[k].step()
            if step == 1 or step % 50 == 0 or step == steps:
                print(f"[FastWAM seed{seed}] {step}/{steps} {time.time() - t0:.0f}s {row}", flush=True)

        cur_sd = model.state_dict()
        drift_full = sum(1 for k, v in snap_full.items() if not torch.equal(cur_sd[k].detach().cpu(), v))
        cur_bh = model.action_expert.head.base_head.state_dict()
        drift_bh = sum(1 for k, v in snap_base_head.items() if not torch.equal(cur_bh[k].detach().cpu(), v))
        if drift_full != 0 or drift_bh != 0:
            raise RuntimeError(f"FATAL FastWAM 6B backbone drift: full={drift_full}, base_head={drift_bh}")

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "heads": {k: h.state_dict() for k, h in heads.items()},
                "seed": seed,
                "steps": steps,
                "zero_backbone_drift": True,
                "params_per_head": in_dim * out_dim + out_dim,
            },
            tmp,
        )
        os.replace(tmp, path)
        print(f"[FastWAM seed{seed}] Saved {path} (0 backbone drift verified!)", flush=True)


@torch.no_grad()
def infer_wam_arm(model, spec, head_module, vk, vv, ctx, ctx_mask, action_attn_mask, noise, guide, prev_tail):
    x = noise.to(device=model.device, dtype=model.torch_dtype)
    n_steps = spec["nfe"]
    dt = 1.0 / float(n_steps)
    for k in range(n_steps):
        t_scalar = 1.0 - k * dt
        u_pred = _wam_raw_velocity(model, x, t_scalar, ctx, ctx_mask, vk, vv, action_attn_mask)
        if head_module is not None:
            h = model.action_expert.head.last_h
            raw_h = head_module(h)
            if spec["head"].startswith("t1_"):
                # Unclipped linear correction on arm dims 0..5 (dim 6 untouched)
                u_eff = u_pred.clone()
                u_eff[:, :, :6] = u_pred[:, :, :6] + raw_h[:, :, :6]
            else:
                corr = 0.5 * dt * raw_h
                u_norm = u_pred.norm(dim=(1, 2), keepdim=True).clamp_min(1e-4)
                c_norm = corr.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                scale = torch.clamp(spec["rho"] * u_norm / c_norm, max=1.0)
                u_eff = u_pred - scale * corr
                u_eff[:, :, 6] = u_pred[:, :, 6]
        else:
            u_eff = u_pred

        a_hat = x.float() - t_scalar * u_eff
        a_star = guide.guide_x1(a_hat, prev_tail=prev_tail, t_scalar=t_scalar) if (spec["guide"] and guide is not None) else a_hat
        r = min(1.0, dt / max(1e-5, t_scalar))
        x = ((1.0 - r) * x.float() + r * a_star).to(dtype=x.dtype)
    return x[0].detach().float().cpu()


@torch.no_grad()
def evaluate_wam(suites: list[str], out: str, shard: int, n_shards: int, n_init: int = 10):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from experiments.libero.libero_utils import (
        get_libero_dummy_action,
        get_libero_image,
        invert_gripper_action,
        quat2axisangle,
    )

    prompt_cache = ensure_prompt_cache_all()
    ckpt_path, stats_path = get_fwam_base_paths()
    model, processor, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda", load_text_encoder=False)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    if not isinstance(model.action_expert.head, CaptureHeadWrapper):
        model.action_expert.head = CaptureHeadWrapper(model.action_expert.head)

    in_dim = model.action_expert.head.base_head.in_features
    out_dim = model.action_expert.head.base_head.out_features
    heads = {}
    for s in TRAIN_SEEDS:
        saved = torch.load(wam_head_path(out, s), map_location=model.device, weights_only=True)
        heads[s] = {}
        for k, sd in saved["heads"].items():
            m_h = make_zero_linear(in_dim, out_dim, model.device)
            m_h.load_state_dict(sd)
            m_h.eval()
            heads[s][k] = m_h

    guide = ChunkProximalGuide(
        horizon=HORIZON,
        smooth_alpha=0.5,
        anchor_beta=2.0,
        anchor_len=4,
        first_order_dims=(6,),
        blend=0.5,
    )
    act_norm = processor.normalizer.normalizers["action"]["default"]
    state_norm = processor.normalizer.normalizers["state"]["default"]

    for suite in suites:
        ts = benchmark.get_benchmark_dict()[suite]()
        max_steps = 520 if suite == "libero_10" else 260

        res = Path(out) / "episodes_fastwam" / f"{suite}_{shard}of{n_shards}.jsonl"
        res.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        for f_prev in res.parent.glob(f"{suite}_*.jsonl"):
            for line in f_prev.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    done.add((r["arm"], r["task"], r["init"]))

        with open(res, "a") as f:
            for task_id in range(ts.n_tasks):
                todo = [
                    (i, a)
                    for i in range(n_init)
                    if (task_id * n_init + i) % n_shards == shard
                    for a in WAM_ARMS
                    if (a, task_id, i) not in done
                ]
                if not todo:
                    continue
                task, inits = ts.get_task(task_id), ts.get_task_init_states(task_id)
                bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                env = OffScreenRenderEnv(
                    bddl_file_name=bddl_file,
                    camera_heights=256,
                    camera_widths=256,
                    has_offscreen_renderer=True,
                    render_gpu_device_id=-1,
                )
                cams = [v for k, v in getattr(env.env, "_observables", {}).items() if "image" in k]
                ctx, ctx_mask = prompt_cache[task.language]
                ctx = ctx.to(device=model.device, dtype=model.torch_dtype)
                ctx_mask = ctx_mask.to(device=model.device)

                for init, arm in todo:
                    spec = WAM_ARMS[arm]
                    seed = head_seed_for(task_id, init)
                    head_mod = heads[seed][spec["head"]] if spec["head"] else None
                    t0 = time.time()

                    for c in cams:
                        c.set_enabled(False)
                    env.seed(stable_seed("wam_env", suite, task_id, init) % 2**31)
                    env.reset()
                    obs = env.set_init_state(inits[init])
                    for _ in range(10):
                        obs, _, _, _ = env.step(get_libero_dummy_action())

                    t, success, prev_raw, chunks, plan = 0, False, None, [], 0
                    act_buf = {}

                    while t < max_steps and not success:
                        for c in cams:
                            c.set_enabled(True)
                        obs = env.env._get_observations(force_update=True)
                        for c in cams:
                            c.set_enabled(False)

                        imgs = get_libero_image(obs)
                        p_img = center_crop_resize_np(imgs["image"], 224, 224)
                        w_img = center_crop_resize_np(imgs["wrist_image"], 224, 224)
                        rgb = np.concatenate([p_img, w_img], axis=1)
                        x_img = (
                            torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                            * (2.0 / 255.0)
                            - 1.0
                        )
                        st = np.concatenate(
                            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                        ).astype(np.float32)
                        proprio = state_norm.forward(torch.from_numpy(st).unsqueeze(0))[0].to(
                            device=model.device, dtype=model.torch_dtype
                        )

                        p_tail = None
                        if prev_raw is not None and prev_raw.shape[0] > REPLAN_STEPS:
                            rem = prev_raw[REPLAN_STEPS:].to(device=model.device)
                            p_tail = torch.cat([rem, rem[-1:].expand(HORIZON - rem.shape[0], -1)], dim=0).unsqueeze(0)

                        vk, vv, ctx_p, ctx_mask_p, action_attn_mask = compute_video_cache_batch(
                            model, x_img, proprio.unsqueeze(0), ctx, ctx_mask
                        )
                        g = torch.Generator(device="cpu").manual_seed(stable_seed("wam_noise", suite, task_id, init, plan))
                        noise = torch.randn((1, HORIZON, 7), generator=g, dtype=torch.float32)

                        raw_act = infer_wam_arm(
                            model, spec, head_mod, vk, vv, ctx_p, ctx_mask_p, action_attn_mask, noise, guide, p_tail
                        )
                        prev_raw = raw_act.clone()
                        denorm = act_norm.backward(raw_act.unsqueeze(0))[0].numpy()
                        denorm[..., -1] = denorm[..., -1] * 2.0 - 1.0
                        denorm = invert_gripper_action(denorm)
                        denorm[..., -1] = np.sign(denorm[..., -1])

                        if spec["act_ema"]:
                            for j in range(HORIZON):
                                act_buf.setdefault(t + j, []).append(denorm[j].copy())

                        done_actions = []
                        for j in range(REPLAN_STEPS):
                            if t >= max_steps or success:
                                break
                            if spec["act_ema"]:
                                preds = act_buf[t]
                                w = np.exp(-0.01 * np.arange(len(preds), dtype=np.float64))
                                w /= w.sum()
                                stacked = np.stack(preds, axis=0)
                                a = preds[-1].copy()
                                a[:6] = (w[:, None] * stacked[:, :6]).sum(axis=0).astype(np.float32)
                            else:
                                a = denorm[j]
                            obs, _, done_flag, _ = env.step(a.tolist())
                            done_actions.append(a)
                            success = bool(done_flag)
                            t += 1
                        if done_actions:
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
                        "sec": round(time.time() - t0, 2),
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(f"[FastWAM {suite} t{task_id} i{init}] {arm:18s} succ={rec['success']} {rec['sec']}s", flush=True)
                env.close()
                del env
                import gc
                gc.collect()
                torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--suite", choices=WAM_SUITES, action="append")
    ap.add_argument("--out", default=str(REPO / "results" / "decisive_ext"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--n-init", type=int, default=10)
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()
    if a.cmd == "train":
        train_wam_heads(a.out, steps=a.steps)
    else:
        evaluate_wam(a.suite or WAM_SUITES, a.out, a.shard, a.n_shards, n_init=a.n_init)


if __name__ == "__main__":
    main()
