#!/usr/bin/env python3
"""
Homogeneous Linux `EGL` NVIDIA A40 Closed-Loop Causal & Closed-Form Ridge Lambda-Sweep Evaluation
(`decisive_ext/run_causal_lambda_eval.py`).

Executes the three decisive closed-loop tests of the Conditional-Mean & White-Noise Leakage Framework:
  1. Causal Multi-Noise Prior Averaging (`euler_k8_mean`, zero training, zero temporal smoothing):
     Averages K=8 independent t=1 Euler draws sharing a single VLM / 5B-Video prefix cache across:
       - All 1,500 official LIBERO states on 450M SmolVLA
       - All 200 official 14-DoF Bimanual ALOHA states (`TransferCube` + `Insertion`) on 450M SmolVLA
       - All 400 official states across 4 suites on frozen 6B FastWAM
  2. Closed-Form Zero-Retraining Ridge Lambda-Sweep (`ridge_lam{00,05,10,15,20}_guide`):
     Solves W_CFM and W_2step in closed form via float64 Cholesky Ridge on frozen t=1 features
     (4,800 frames, identical regularization & gripper exemption, 0 retraining across lambda) and
     evaluates W(lambda) = max(0, 1 - lambda) * W_CFM + lambda * W_2step across lambda in {0, 0.5, 1.0, 1.5, 2.0}
     on all 1,500 official LIBERO states.
  3. Sequence-Aware Temporal-Mixing Head (`tempconv_mid`, `tempconv_mid_guide`, 11,959 params):
     Replaces the pointwise linear head with a chunk-wide temporal mixing head seeing all H=16 steps,
     trained on pure 2-step midpoint targets on the exact same 4,800-frame stream, tested across all 1,500 states.

Never modifies `decisive/`, `results/decisive/`, `eb2_fm.py`, or `chunk_guide.py`.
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

from chunk_guide import ChunkProximalGuide
from decisive.protocol import PROTOCOL as P, head_seed_for, protocol_hash, stable_seed
from decisive.run import ARM_DIMS, DATASET, load_base, load_data
from decisive_ext.probe_leakage_universality import TemporalChunkHead
from eb2_fm import _copy_kv, _fused_eb2_pass, attach_eb2_to_smolvla, sample_actions_eb2, smolvla_eb2_forward_step
from eval_universal_vla import compute_traj_metrics, normalize, prepare_libero_batch, unnormalize
from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

LIBERO_THEORY_ARMS = {
    "euler_k8_mean": {"kind": "k8", "guide": False},
    "ridge_lam00_guide": {"kind": "ridge", "lam": 0.0, "guide": True},
    "ridge_lam05_guide": {"kind": "ridge", "lam": 0.5, "guide": True},
    "ridge_lam10_guide": {"kind": "ridge", "lam": 1.0, "guide": True},
    "ridge_lam15_guide": {"kind": "ridge", "lam": 1.5, "guide": True},
    "ridge_lam20_guide": {"kind": "ridge", "lam": 2.0, "guide": True},
    "tempconv_mid": {"kind": "tempconv", "guide": False},
    "tempconv_mid_guide": {"kind": "tempconv", "guide": True},
}


def theory_ckpt_path(out: str, suite: str, seed: int) -> Path:
    return Path(out) / "heads_theory" / f"{suite}_seed{seed}.pt"


@torch.no_grad()
def sample_actions_k8_mean_smolvla(smolvla_model, images, img_masks, lang_tokens, lang_masks, state, noises_k8: torch.Tensor) -> torch.Tensor:
    """
    Computes VLM prefix KV cache ONCE, then evaluates 1-step Euler at t=1 across K=8 independent
    prior noise draws and returns their unweighted sample mean (zero smoothing, zero learned head).
    noises_k8: (K, H, D)
    """
    device = state.device
    K = noises_k8.shape[0]
    smolvla_model.eb2_accel_head.proj.weight.zero_()
    smolvla_model.eb2_accel_head.proj.bias.zero_()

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

    t_one = torch.ones((1,), device=device, dtype=torch.float32)
    a_preds = []
    for k in range(K):
        nk = noises_k8[k : k + 1]
        u_k, _ = smolvla_eb2_forward_step(smolvla_model, prefix_pad_masks, past_kv, nk, t_one)
        a_preds.append(nk - u_k)
    return torch.stack(a_preds, dim=0).mean(dim=0)  # (1, H, D)


def fit_theory_heads(suite: str, seed: int, out: str, device: torch.device, steps: int = 300, rel_gamma: float = 0.05):
    from torch.utils.data import DataLoader, Subset

    assert protocol_hash() == "ef07d06ca09d22c0"
    path = theory_ckpt_path(out, suite, seed)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("steps") == steps and "W_cfm" in saved and "tempconv_mid" in saved:
            print(f"skip existing {path}", flush=True)
            return

    cfg = P["train"]
    meta, tasks, idx, data = load_data(suite)
    need = steps * cfg["batch_size"]
    full_order = np.random.default_rng(stable_seed("data", suite, seed)).permutation(idx)[:need].tolist()
    nw = 2 if sys.platform != "win32" else 0
    full_loader = DataLoader(Subset(data, full_order), batch_size=cfg["batch_size"], shuffle=False, num_workers=nw, pin_memory=True)

    policy, sha = load_base(suite, device)
    base_snap = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    m = policy.model
    tokenizer = m.vlm_with_expert.processor.tokenizer
    attach_eb2_to_smolvla(m)
    m.eb2_accel_head.requires_grad_(False)
    m.eb2_accel_head.proj.weight.zero_()
    m.eb2_accel_head.proj.bias.zero_()

    d_h = m.action_out_proj.in_features
    d_a = m.action_out_proj.out_features

    # Streaming float64 sufficient statistics for exact Closed-Form Ridge at t=1!
    XtX = torch.zeros((d_h + 1, d_h + 1), device=device, dtype=torch.float64)
    XtY_cfm = torch.zeros((d_h + 1, d_a), device=device, dtype=torch.float64)
    XtY_2st = torch.zeros((d_h + 1, d_a), device=device, dtype=torch.float64)

    torch.manual_seed(stable_seed("tempconv", suite, seed))
    temp_head = TemporalChunkHead(d_h, d_a, horizon=16, bottleneck=16, exempt_dims=tuple(range(6, d_a))).to(device)
    n_temp_params = sum(p.numel() for p in temp_head.parameters())
    opt_th = torch.optim.AdamW(temp_head.parameters(), lr=2e-3, weight_decay=cfg["weight_decay"])
    sched_th = torch.optim.lr_scheduler.CosineAnnealingLR(opt_th, T_max=steps, eta_min=cfg["lr_min"])

    captured = {}
    hook = m.action_out_proj.register_forward_pre_hook(lambda _, a: captured.__setitem__("h", a[0].detach().float()))
    choices = torch.tensor(cfg["dt_choices"], device=device)
    c_clip = cfg["target_clip"]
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

            # 1. Exact t=1, dt=1 pass for Closed-Form Ridge sufficient statistics across all 4,800 frames!
            t_ones = torch.ones(n, device=device)
            t_halves = torch.full((n,), 0.5, device=device)
            u_1, _ = _fused_eb2_pass(m, *pre, noise, t_ones)
            h_1 = captured["h"].clone()  # (B, 16, 720)
            u_mid_1, _ = _fused_eb2_pass(m, *pre, noise - 0.5 * u_1, t_halves)

            pad = b.get("action_is_pad")
            valid = torch.ones(x0.shape[:2], device=device, dtype=torch.bool) if pad is None else (~pad)
            y_cfm_1 = (noise - x0) - u_1
            y_2st_1 = 0.5 * (u_mid_1 - u_1).clamp(-c_clip, c_clip)

            h_flat = h_1[valid].double()  # (M_b, d_h)
            ones = torch.ones((h_flat.shape[0], 1), device=device, dtype=torch.float64)
            X_b = torch.cat([h_flat, ones], dim=1)
            XtX.add_(X_b.t() @ X_b)
            XtY_cfm.add_(X_b.t() @ y_cfm_1[valid].double())
            XtY_2st.add_(X_b.t() @ y_2st_1[valid].double())

            # 2. 50% t=1 + 50% U[0.2, 1.0] batch for TemporalChunkHead (reusing exact [:half] t=1 pass!)
            t_t1 = torch.empty(n, device=device).uniform_(0.2, 1.0)
            half = n // 2
            dt_t1 = choices[torch.randint(len(choices), (n,), device=device)]
            t_sub = t_t1[half:]
            tv_sub = t_sub.view(-1, 1, 1)
            xt_sub = tv_sub * noise[half:] + (1.0 - tv_sub) * x0[half:]
            pre_sub = tuple(p[half:] for p in pre)
            u_sub, _ = _fused_eb2_pass(m, *pre_sub, xt_sub, t_sub)
            h_sub = captured["h"].clone()
            dt_sub = torch.minimum(dt_t1[half:], (t_sub - 1e-3).clamp_min(1e-3))
            dv_sub = dt_sub.view(-1, 1, 1)
            umid_sub, _ = _fused_eb2_pass(m, *pre_sub, xt_sub - 0.5 * dv_sub * u_sub, (t_sub - 0.5 * dt_sub).clamp_min(1e-3))
            mid_sub = 0.5 * (umid_sub - u_sub).clamp(-c_clip, c_clip)
            h_t1 = torch.cat([h_1[:half], h_sub], dim=0)
            mid_t1 = torch.cat([y_2st_1[:half], mid_sub], dim=0)
            dim_mask = torch.zeros((1, 1, d_a), device=device)
            dim_mask[:, :, :6] = 1.0
            w_t1 = valid.float().unsqueeze(-1) * dim_mask
            denom = valid.float().sum().clamp_min(1.0) * 6.0

        pred_th = temp_head(h_t1)
        loss_th = (((pred_th - mid_t1) ** 2) * w_t1).sum() / denom
        opt_th.zero_grad(set_to_none=True)
        loss_th.backward()
        torch.nn.utils.clip_grad_norm_(temp_head.parameters(), cfg["grad_clip"])
        opt_th.step()
        sched_th.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"[THEORY-FIT {suite} seed{seed}] {step}/{steps} loss_th={loss_th.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

    hook.remove()
    gamma_eff = max(1e-6, rel_gamma * float(torch.trace(XtX[:-1, :-1]).item()) / float(d_h))
    reg = torch.eye(d_h + 1, device=device, dtype=torch.float64) * gamma_eff
    reg[-1, -1] = 1e-8
    A = XtX + reg
    theta_cfm = torch.linalg.solve(A, XtY_cfm)
    theta_2st = torch.linalg.solve(A, XtY_2st)
    W_cfm = theta_cfm[:-1, :].t().float().cpu().contiguous()
    b_cfm = theta_cfm[-1, :].float().cpu().contiguous()
    W_2st = theta_2st[:-1, :].t().float().cpu().contiguous()
    b_2st = theta_2st[-1, :].float().cpu().contiguous()
    W_cfm[6:] = 0.0; b_cfm[6:] = 0.0
    W_2st[6:] = 0.0; b_2st[6:] = 0.0

    drifted = [k for k in base_snap if not torch.equal(policy.state_dict()[k].detach().cpu(), base_snap[k])]
    if drifted:
        raise RuntimeError(f"FATAL backbone drift in theory fit: {drifted[:3]}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "W_cfm": W_cfm,
            "b_cfm": b_cfm,
            "W_2step": W_2st,
            "b_2step": b_2st,
            "rel_gamma": rel_gamma,
            "gamma_eff": gamma_eff,
            "tempconv_mid": {k: v.detach().cpu() for k, v in temp_head.state_dict().items()},
            "tempconv_params": n_temp_params,
            "base_sha": sha,
            "base_protocol": protocol_hash(),
            "suite": suite,
            "seed": seed,
            "steps": steps,
            "zero_backbone_drift": True,
        },
        tmp,
    )
    os.replace(tmp, path)
    print(f"Saved {path} (0 drift, tempconv_params={n_temp_params})", flush=True)


class ScaledNeg2HeadWrapper(nn.Module):
    """Wraps TemporalChunkHead so sample_actions_eb2's `u_eff = u - 0.5 * a_pred` yields `u_eff = u + head(h)`."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return -2.0 * self.inner(h)


@torch.no_grad()
def evaluate_libero_theory(suite: str, out: str, device: torch.device, shard: int, n_shards: int, arms_filter=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    assert protocol_hash() == "ef07d06ca09d22c0"
    policy, sha = load_base(suite, device)
    linear_head = attach_eb2_to_smolvla(policy.model)
    d_h = policy.model.action_out_proj.in_features
    d_a = policy.model.action_out_proj.out_features

    ckpts = {}
    temp_wrappers = {}
    for s in P["train_seeds"]:
        saved = torch.load(theory_ckpt_path(out, suite, s), map_location=device, weights_only=True)
        if saved["base_sha"] != sha:
            raise RuntimeError(f"SHA mismatch for {suite} seed{s}")
        ckpts[s] = saved
        th = TemporalChunkHead(d_h, d_a, horizon=16, bottleneck=16, exempt_dims=tuple(range(6, d_a))).to(device)
        th.load_state_dict(saved["tempconv_mid"])
        th.eval()
        temp_wrappers[s] = ScaledNeg2HeadWrapper(th)

    raw = LeRobotDatasetMetadata(DATASET).stats
    stats = {
        n: torch.as_tensor(raw[k][v], device=device, dtype=torch.float32)
        for n, k, v in [("sm", "observation.state", "mean"), ("ss", "observation.state", "std"),
                        ("am", "action", "mean"), ("as", "action", "std")]
    }
    guide = ChunkProximalGuide(**P["guide"])
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    ts, max_steps = benchmark.get_benchmark_dict()[suite](), P["suites"][suite]["max_steps"]

    active_arms = [a for a in LIBERO_THEORY_ARMS if (not arms_filter or a in arms_filter)]
    res = Path(out) / "episodes_theory" / f"{suite}_{shard}of{n_shards}.jsonl"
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
                spec = LIBERO_THEORY_ARMS[arm]
                seed, t0 = head_seed_for(task_id, init), time.time()
                key = (suite, task_id, init)

                if spec["kind"] == "k8":
                    policy.model.eb2_accel_head = linear_head
                    linear_head.proj.weight.zero_()
                    linear_head.proj.bias.zero_()
                    rho_val = 0.0
                elif spec["kind"] == "ridge":
                    policy.model.eb2_accel_head = linear_head
                    lam = spec["lam"]
                    w_c = max(0.0, 1.0 - lam)
                    W_lam = w_c * ckpts[seed]["W_cfm"] + lam * ckpts[seed]["W_2step"]
                    b_lam = w_c * ckpts[seed]["b_cfm"] + lam * ckpts[seed]["b_2step"]
                    W_lam[6:] = 0.0; b_lam[6:] = 0.0
                    linear_head.proj.weight.copy_(-2.0 * W_lam)
                    linear_head.proj.bias.copy_(-2.0 * b_lam)
                    rho_val = 1e6
                elif spec["kind"] == "tempconv":
                    policy.model.eb2_accel_head = temp_wrappers[seed]
                    rho_val = 1e6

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
                    imgs, imasks = policy.prepare_images(batch)
                    act_dim = policy.model.config.max_action_dim

                    if spec["kind"] == "k8":
                        noises = []
                        g0 = torch.Generator().manual_seed(stable_seed("noise", *key, plan))
                        noises.append(torch.randn((16, act_dim), generator=g0))
                        for kk in range(1, 8):
                            gk = torch.Generator().manual_seed(stable_seed("noise_k", *key, plan, kk))
                            noises.append(torch.randn((16, act_dim), generator=gk))
                        noises_k8 = torch.stack(noises, dim=0).to(device)
                        out_act = sample_actions_k8_mean_smolvla(
                            policy.model,
                            imgs,
                            imasks,
                            batch["observation.language.tokens"],
                            batch["observation.language.attention_mask"],
                            policy.prepare_state(batch),
                            noises_k8,
                        )
                    else:
                        g = torch.Generator().manual_seed(stable_seed("noise", *key, plan))
                        noise = torch.randn((1, 16, act_dim), generator=g).to(device)
                        out_act = sample_actions_eb2(
                            policy.model,
                            imgs,
                            imasks,
                            batch["observation.language.tokens"],
                            batch["observation.language.attention_mask"],
                            policy.prepare_state(batch),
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
                print(f"[THEORY {suite} t{task_id} i{init}] {arm:20s} succ={rec['success']} d2={rec['d2']:.4f} {rec['sec']}s", flush=True)
            env.close()


@torch.no_grad()
def evaluate_aloha_k8(suite: str, out: str, device: torch.device, shard: int, n_shards: int, n_ep: int = 100):
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    import torch.nn.functional as F
    from decisive_ext.run_aloha_ext import ALOHA_SUITES, ARM_DIMS_14, CHUNK_SIZE, EXEC_STEPS, MAX_STEPS, load_aloha_base
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    scfg = ALOHA_SUITES[suite]
    policy, sha = load_aloha_base(suite, device)
    attach_eb2_to_smolvla(policy.model)
    raw = LeRobotDatasetMetadata(scfg["dataset"]).stats
    stats = {
        n: torch.as_tensor(raw[k][v], device=device, dtype=torch.float32)
        for n, k, v in [("sm", "observation.state", "mean"), ("ss", "observation.state", "std"),
                        ("am", "action", "mean"), ("as", "action", "std")]
    }
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    tok = tokenizer([scfg["prompt"]], return_tensors="pt", padding="max_length", max_length=24, truncation=True)
    lang = (tok["input_ids"].to(device), tok["attention_mask"].to(device, torch.bool))

    res = Path(out) / "episodes_theory_aloha" / f"{suite}_{shard}of{n_shards}.jsonl"
    res.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in res.parent.glob(f"{suite}_*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["ep"]))

    env = gym.make(scfg["env_id"], obs_type="pixels_agent_pos", max_episode_steps=MAX_STEPS)
    act_dim = policy.model.action_out_proj.out_features
    with open(res, "a") as f:
        for ep in range(n_ep):
            if ep % n_shards != shard or ("euler_k8_mean", ep) in done:
                continue
            t0 = time.time()
            obs, _ = env.reset(seed=2000 + ep)
            ep_max_r, t, finished, chunks, plan = 0.0, 0, False, [], 0
            while t < MAX_STEPS and not finished:
                img = (
                    torch.from_numpy(obs["pixels"]["top"].copy())
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )
                img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)
                st = normalize(
                    torch.from_numpy(obs["agent_pos"].copy()).unsqueeze(0).to(device=device, dtype=torch.float32),
                    stats["sm"],
                    stats["ss"],
                )
                batch = {
                    "observation.images.top": img,
                    "observation.state": st,
                    "observation.language.tokens": lang[0],
                    "observation.language.attention_mask": lang[1],
                }
                imgs, imasks = policy.prepare_images(batch)
                noises = []
                g0 = torch.Generator().manual_seed(stable_seed("aloha_noise", suite, ep, plan))
                noises.append(torch.randn((CHUNK_SIZE, act_dim), generator=g0))
                for kk in range(1, 8):
                    gk = torch.Generator().manual_seed(stable_seed("aloha_noise_k", suite, ep, plan, kk))
                    noises.append(torch.randn((CHUNK_SIZE, act_dim), generator=gk))
                noises_k8 = torch.stack(noises, dim=0).to(device)

                out_act = sample_actions_k8_mean_smolvla(
                    policy.model,
                    imgs,
                    imasks,
                    batch["observation.language.tokens"],
                    batch["observation.language.attention_mask"],
                    policy.prepare_state(batch),
                    noises_k8,
                )[:, :, :14]
                chunk = unnormalize(out_act, stats["am"], stats["as"])[0].cpu().numpy()
                done_actions = []
                for j in range(EXEC_STEPS):
                    if t >= MAX_STEPS or finished:
                        break
                    a_step = chunk[j]
                    obs, reward, terminated, truncated, _ = env.step(a_step)
                    done_actions.append(a_step)
                    ep_max_r = max(ep_max_r, float(reward))
                    finished = bool(terminated or truncated) or (ep_max_r >= 4.0)
                    t += 1
                if done_actions:
                    chunks.append(np.asarray(done_actions))
                plan += 1

            d2, bd2 = compute_traj_metrics(chunks, ARM_DIMS_14)
            succ = int(ep_max_r >= 4.0)
            rec = {
                "suite": suite,
                "ep": int(ep),
                "arm": "euler_k8_mean",
                "head_seed": int(ep % 3),
                "success": succ,
                "max_reward": round(float(ep_max_r), 3),
                "steps": int(t),
                "d2": float(d2),
                "bd2": float(bd2),
                "base_sha": sha[:16],
                "sec": round(time.time() - t0, 2),
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if ep % 10 == 0 or ep == n_ep - 1:
                print(f"[ALOHA-K8 {suite} ep={ep:02d}] succ={succ} r={ep_max_r:.1f} d2={rec['d2']:.5f} {rec['sec']}s", flush=True)
    env.close()


@torch.no_grad()
def evaluate_fastwam_k8(suites: list[str], out: str, shard: int, n_shards: int, n_init: int = 10):
    from decisive_ext.run_fastwam_ext import ARM_DIMS as WAM_ARM_DIMS, HORIZON, REPLAN_STEPS
    from experiments.libero.libero_utils import get_libero_dummy_action, get_libero_image, invert_gripper_action, quat2axisangle
    from fastwam_multisuite_eb2 import _wam_raw_velocity, ensure_prompt_cache_all, get_fwam_base_paths
    from fastwam_vtv_finetune_eval import build_fastwam_model_and_processor, center_crop_resize_np, compute_video_cache_batch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    prompt_cache = ensure_prompt_cache_all()
    ckpt_path, stats_path = get_fwam_base_paths()
    model, processor, _ = build_fastwam_model_and_processor(ckpt_path, stats_path, device="cuda", load_text_encoder=False)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    act_norm = processor.normalizer.normalizers["action"]["default"]
    state_norm = processor.normalizer.normalizers["state"]["default"]

    for suite in suites:
        ts = benchmark.get_benchmark_dict()[suite]()
        max_steps = 520 if suite == "libero_10" else 260
        res = Path(out) / "episodes_theory_fastwam" / f"{suite}_{shard}of{n_shards}.jsonl"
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
                    i
                    for i in range(n_init)
                    if (task_id * n_init + i) % n_shards == shard and ("euler_k8_mean", task_id, i) not in done
                ]
                if not todo:
                    continue
                task, inits = ts.get_task(task_id), ts.get_task_init_states(task_id)
                env = OffScreenRenderEnv(
                    bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                    camera_heights=256,
                    camera_widths=256,
                    has_offscreen_renderer=True,
                    render_gpu_device_id=-1,
                )
                cams = [v for k, v in getattr(env.env, "_observables", {}).items() if "image" in k]
                ctx, ctx_mask = prompt_cache[task.language]
                ctx = ctx.to(device=model.device, dtype=model.torch_dtype)
                ctx_mask = ctx_mask.to(device=model.device)

                for init in todo:
                    t0 = time.time()
                    for c in cams:
                        c.set_enabled(False)
                    env.seed(stable_seed("wam_env", suite, task_id, init) % 2**31)
                    env.reset()
                    obs = env.set_init_state(inits[init])
                    for _ in range(10):
                        obs, _, _, _ = env.step(get_libero_dummy_action())

                    t, success, chunks, plan = 0, False, [], 0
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

                        # Expensive 5B Video DiT KV-cache runs ONLY ONCE per replanning step!
                        vk, vv, ctx_p, ctx_mask_p, action_attn_mask = compute_video_cache_batch(
                            model, x_img, proprio.unsqueeze(0), ctx, ctx_mask
                        )

                        a_preds = []
                        for kk in range(8):
                            seed_k = stable_seed("wam_noise", suite, task_id, init, plan) if kk == 0 else stable_seed("wam_noise_k", suite, task_id, init, plan, kk)
                            gk = torch.Generator(device="cpu").manual_seed(seed_k)
                            nk = torch.randn((1, HORIZON, 7), generator=gk, dtype=torch.float32).to(
                                device=model.device, dtype=model.torch_dtype
                            )
                            uk = _wam_raw_velocity(model, nk, 1.0, ctx_p, ctx_mask_p, vk, vv, action_attn_mask)
                            a_preds.append(nk.float() - uk.float())
                        raw_act = torch.stack(a_preds, dim=0).mean(dim=0)[0].detach().float().cpu()

                        denorm = act_norm.backward(raw_act.unsqueeze(0))[0].numpy()
                        denorm[..., -1] = denorm[..., -1] * 2.0 - 1.0
                        denorm = invert_gripper_action(denorm)
                        denorm[..., -1] = np.sign(denorm[..., -1])

                        done_actions = []
                        for j in range(REPLAN_STEPS):
                            if t >= max_steps or success:
                                break
                            a = denorm[j]
                            obs, _, done_flag, _ = env.step(a.tolist())
                            done_actions.append(a)
                            success = bool(done_flag)
                            t += 1
                        if done_actions:
                            chunks.append(np.asarray(done_actions))
                        plan += 1

                    d2, bd2 = compute_traj_metrics(chunks, WAM_ARM_DIMS)
                    rec = {
                        "suite": suite,
                        "task": int(task_id),
                        "init": int(init),
                        "arm": "euler_k8_mean",
                        "head_seed": int(head_seed_for(task_id, init)),
                        "success": int(success),
                        "steps": int(t),
                        "d2": float(d2),
                        "bd2": float(bd2),
                        "sec": round(time.time() - t0, 2),
                    }
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(f"[WAM-K8 {suite} t{task_id} i{init}] succ={rec['success']} d2={rec['d2']:.4f} {rec['sec']}s", flush=True)
                env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "eval_libero", "eval_aloha_k8", "eval_fastwam_k8"])
    ap.add_argument("--suite", action="append")
    ap.add_argument("--arm", choices=list(LIBERO_THEORY_ARMS), action="append")
    ap.add_argument("--out", default=str(REPO / "results" / "decisive_ext"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--rel-gamma", type=float, default=0.05)
    a = ap.parse_args()
    device = torch.device("cuda")

    if a.cmd == "fit":
        for suite in a.suite or list(P["suites"]):
            for s in P["train_seeds"]:
                fit_theory_heads(suite, s, a.out, device, steps=a.steps, rel_gamma=a.rel_gamma)
    elif a.cmd == "eval_libero":
        for suite in a.suite or list(P["suites"]):
            evaluate_libero_theory(suite, a.out, device, a.shard, a.n_shards, arms_filter=set(a.arm) if a.arm else None)
    elif a.cmd == "eval_aloha_k8":
        for suite in a.suite or ["aloha_transfer_cube", "aloha_insertion"]:
            evaluate_aloha_k8(suite, a.out, device, a.shard, a.n_shards)
    elif a.cmd == "eval_fastwam_k8":
        evaluate_fastwam_k8(a.suite or ["libero_spatial", "libero_goal", "libero_object", "libero_10"], a.out, a.shard, a.n_shards)


if __name__ == "__main__":
    main()
