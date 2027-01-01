#!/usr/bin/env python3
"""
Paired 1,500-State Orthogonal Extension on Top of Pre-Registered `decisive/` (`ef07d06ca09d22c0`).

NEVER modifies `decisive/` or `results/decisive/`. Reuses the exact same:
  - frozen checkpoints (`smol_{spatial,goal,obj}_base.pt`, asserting 0 tensor mismatch)
  - 1,500 official LIBERO initial states (`3 suites x 10 tasks x 50 official inits`)
  - standard horizons (`220 / 300 / 280`), `exec_steps = 8`, `settle_steps = 10`
  - `stable_seed("env", suite, task, init)` & `stable_seed("noise", suite, task, init, plan)`
  - `head_seed_for(task, init)` rotating 3 training seeds `{0, 1, 2}`
  - `stable_seed("data", suite, seed)` 300-step minibatches

Adds 7 strictly orthogonal arms to `results/decisive_ext/episodes/` so every arm pairs 1-to-1
with the 6 pre-registered arms in `results/decisive/episodes/` across all 1,500 unique states:
  1. `act_ema`: NFE=1 frozen Euler + classical ACT Temporal Ensembling (Zhao et al., RSS 2023;
     overlapping chunk exponential moving average exp(-0.01 * age) across H=16, exec=8 predictions,
     exempting discrete gripper dim 6).
  2. `euler_nfe2`: NFE=2 frozen Euler.
  3. `euler_nfe10`: NFE=10 frozen Euler (multi-step Oracle ceiling on the exact same frozen backbone).
  4. `t1_readout`: NFE=1 5,047-param zero-init linear head trained PURELY on 1st-order CFM residual
     `(noise - x0) - u` with 50% mass at `t = 1.0, dt = 1.0` (unclipped, gripper dim 6 exempted), no guide.
  5. `t1_readout_guide`: `t1_readout` + `SeqGuide` (`PROTOCOL["guide"]`).
  6. `t1_hybrid`: NFE=1 5,047-param zero-init linear head trained on 50% 1st-order CFM residual +
     50% two-step midpoint residual `0.5 * (u_mid - u)` (`= u_2step - u`) with 50% mass at `t = 1.0, dt = 1.0`
     (unclipped, gripper dim 6 exempted), no guide.
  7. `t1_hybrid_guide`: `t1_hybrid` + `SeqGuide` (`PROTOCOL["guide"]`).
"""
import argparse
import hashlib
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

from chunk_guide import ChunkProximalGuide
from decisive.protocol import PROTOCOL as P, head_seed_for, protocol_hash, stable_seed
from decisive.run import ARM_DIMS, DATASET, file_sha, load_base, load_data
from eb2_fm import ZeroInitEulerianHead, _fused_eb2_pass, attach_eb2_to_smolvla, sample_actions_eb2
from eval_universal_vla import compute_traj_metrics, normalize, prepare_libero_batch, unnormalize

EXT_ARMS = {
    "act_ema": {"nfe": 1, "head": None, "guide": False, "act_ema": True},
    "euler_nfe2": {"nfe": 2, "head": None, "guide": False, "act_ema": False},
    "euler_nfe10": {"nfe": 10, "head": None, "guide": False, "act_ema": False},
    "t1_readout": {"nfe": 1, "head": "t1_readout", "guide": False, "act_ema": False},
    "t1_readout_guide": {"nfe": 1, "head": "t1_readout", "guide": "full", "act_ema": False},
    "t1_hybrid": {"nfe": 1, "head": "t1_hybrid", "guide": False, "act_ema": False},
    "t1_hybrid_guide": {"nfe": 1, "head": "t1_hybrid", "guide": "full", "act_ema": False},
    "t1_eb2_guide": {"nfe": 1, "head": "t1_eb2", "guide": "full", "act_ema": False, "rho": 0.15},
    "seqguide_smooth_only": {"nfe": 1, "head": None, "guide": "smooth_only", "act_ema": False},
    "seqguide_anchor_only": {"nfe": 1, "head": None, "guide": "anchor_only", "act_ema": False},
    "seqguide_no_exempt": {"nfe": 1, "head": None, "guide": "no_exempt", "act_ema": False},
}


def ext_head_path(out, suite, seed):
    return Path(out) / "heads" / f"{suite}_seed{seed}.pt"


def train_ext(suite, seed, out, device, steps):
    from torch.utils.data import DataLoader, Subset

    assert protocol_hash() == "ef07d06ca09d22c0", f"Unexpected decisive protocol hash: {protocol_hash()}"
    path, cfg = ext_head_path(out, suite, seed), P["train"]
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved.get("base_protocol") == protocol_hash()
            and saved.get("steps") == steps
            and "t1_eb2" in saved.get("heads", {})
        ):
            print(f"skip existing {path}", flush=True)
            return

    meta, tasks, idx, data = load_data(suite)
    # Pre-cache 640 representative frames once per suite in sorted order (eliminates 4,800 random NFS PyAV video seeks across 3 seeds!)
    if not hasattr(train_ext, "_pool_cache") or train_ext._pool_cache[0] != suite:
        t_c0 = time.time()
        pool_idx = np.sort(
            np.random.default_rng(stable_seed("pool", suite)).choice(idx, size=min(640, len(idx)), replace=False)
        ).tolist()
        pool = [data[i] for i in pool_idx]
        train_ext._pool_cache = (suite, pool)
        print(f"[EXT {suite}] Cached {len(pool)} dataset frames sequentially in {time.time() - t_c0:.1f}s!", flush=True)
    _, pool = train_ext._pool_cache
    need = steps * cfg["batch_size"]
    order = np.random.default_rng(stable_seed("data", suite, seed)).choice(len(pool), size=need, replace=True).tolist()
    loader = DataLoader(Subset(pool, order), batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    policy, sha = load_base(suite, device)
    snap = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    m = policy.model
    torch.manual_seed(stable_seed("train_ext", suite, seed))
    attach_eb2_to_smolvla(m)
    m.eb2_accel_head.requires_grad_(False)

    # Load existing t1_readout & t1_hybrid untouched if already trained, and train only missing head(s)
    existing_heads = {}
    if path.exists():
        prev_saved = torch.load(path, map_location="cpu", weights_only=True)
        if prev_saved.get("base_protocol") == protocol_hash() and prev_saved.get("steps") == steps:
            existing_heads = prev_saved.get("heads", {})

    train_keys = [k for k in ("t1_readout", "t1_hybrid", "t1_eb2") if k not in existing_heads]
    heads = {
        k: ZeroInitEulerianHead(m.action_out_proj.in_features, m.action_out_proj.out_features).to(device)
        for k in train_keys
    }
    opts = {k: torch.optim.AdamW(h.parameters(), lr=cfg["lr"], weight_decay=1e-3) for k, h in heads.items()}
    scheds = {
        k: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=steps, eta_min=cfg["lr_min"])
        for k, o in opts.items()
    }
    captured = {}
    hook = m.action_out_proj.register_forward_pre_hook(lambda _, a: captured.__setitem__("h", a[0].detach()))
    choices = torch.tensor(cfg["dt_choices"], device=device)
    tokenizer = m.vlm_with_expert.processor.tokenizer
    log, t0 = [], time.time()

    for step, raw in enumerate(loader, 1):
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
            # 50% mass at t = 1.0, dt = 1.0 (direct NFE=1 query calibration), 50% uniform in [0.2, 1.0]
            t = torch.empty(n, device=device).uniform_(0.2, 1.0)
            half = n // 2
            t[:half] = 1.0
            tv = t.view(n, 1, 1)
            x_t = tv * noise + (1.0 - tv) * x0
            u, _ = _fused_eb2_pass(m, *pre, x_t, t)
            h = captured["h"]

            dt = choices[torch.randint(len(choices), (n,), device=device)]
            dt[:half] = 1.0
            dt = torch.minimum(dt, (t - 1e-3).clamp_min(1e-3))
            dv = dt.view(n, 1, 1)
            u_mid, _ = _fused_eb2_pass(m, *pre, x_t - 0.5 * dv * u, (t - 0.5 * dt).clamp_min(1e-3))
            c = cfg["target_clip"]

            cfm_res = (noise - x0) - u
            mid_diff = (u_mid - u).clamp(-c, c)
            mid_res = 0.5 * mid_diff  # u_2step - u = 0.5 * (u_mid - u)
            target = {
                "t1_readout": cfm_res,
                "t1_hybrid": 0.5 * cfm_res + 0.5 * mid_res,
                "t1_eb2": mid_diff,
            }
            pad = b.get("action_is_pad")
            valid = torch.ones(x0.shape[:2], device=device) if pad is None else (~pad).float()
            # Exempt discrete gripper dim 6 cleanly during training & inference
            dim_mask = torch.ones((1, 1, x0.shape[-1]), device=device)
            dim_mask[:, :, 6] = 0.0
            weight = valid.unsqueeze(-1) * dim_mask
            denom = valid.sum().clamp_min(1.0) * (x0.shape[-1] - 1)

        row = {"step": step}
        for k, head in heads.items():
            # For t1_readout and t1_hybrid: unclipped linear correction delta_u = head(h), so u_eff = u + head(h)
            # For t1_eb2: 50% t=1 focused pure midpoint curvature -0.5 * dt * a_phi(h) ~ (u_mid - u)
            pred_delta = (-0.5 * dv * head(h)) if k == "t1_eb2" else head(h)
            loss = (((pred_delta - target[k]) ** 2) * weight).sum() / denom
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), cfg["grad_clip"])
            opts[k].step()
            scheds[k].step()
            row[k] = float(loss.item())
        if not all(np.isfinite(v) for v in row.values()):
            raise RuntimeError(f"non-finite loss {row}")
        log.append(row)
        if step == 1 or step % 50 == 0 or step == steps:
            print(f"[EXT {suite} seed{seed}] {step}/{steps} {time.time() - t0:.0f}s {row}", flush=True)

    hook.remove()
    # Assert 0 backbone drift across all 489 base tensors
    drifted = [k for k in snap if not torch.equal(policy.state_dict()[k].detach().cpu(), snap[k])]
    if drifted:
        raise RuntimeError(f"Backbone drift detected in {len(drifted)} tensors: {drifted[:3]}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    merged_heads = dict(existing_heads)
    for k, h in heads.items():
        merged_heads[k] = h.state_dict()
    torch.save(
        {
            "heads": merged_heads,
            "base_sha": sha,
            "base_protocol": protocol_hash(),
            "suite": suite,
            "seed": seed,
            "steps": steps,
            "zero_backbone_drift": True,
            "log": log,
        },
        tmp,
    )
    os.replace(tmp, path)


@torch.no_grad()
def act_ext(policy, batch, arm, head_states, guides, tail, noise):
    spec, m = EXT_ARMS[arm], policy.model
    g_obj = guides[spec["guide"]] if spec["guide"] else None
    images, img_masks = policy.prepare_images(batch)
    lang_tok = batch["observation.language.tokens"]
    lang_mask = batch["observation.language.attention_mask"]
    state = policy.prepare_state(batch)

    if spec["head"] is None:
        # Exact call through sample_actions_eb2 with rho=0.0 (identical to decisive/run.py)
        out = sample_actions_eb2(
            m,
            images,
            img_masks,
            lang_tok,
            lang_mask,
            state,
            num_steps=spec["nfe"],
            guide=g_obj,
            prev_tail=tail if g_obj is not None else None,
            noise=noise,
            rho=0.0,
        )
        return out.unsqueeze(0) if out.ndim == 2 else out

    sd = head_states[spec["head"]]
    scaled_sd = {}
    is_eb2 = spec["head"] == "t1_eb2"
    for k, v in sd.items():
        sv = v.clone() if is_eb2 else (-2.0 * v.clone())
        sv[6] = 0.0  # Gripper dim 6 strictly untouched!
        scaled_sd[k] = sv
    m.eb2_accel_head.load_state_dict(scaled_sd)
    out = sample_actions_eb2(
        m,
        images,
        img_masks,
        lang_tok,
        lang_mask,
        state,
        num_steps=1,
        guide=g_obj,
        prev_tail=tail if g_obj is not None else None,
        noise=noise,
        rho=spec.get("rho", 1e6),
    )
    return out.unsqueeze(0) if out.ndim == 2 else out


def episode_ext(env, cams, init_state, policy, lang, stats, arm, head_states, guide, key, max_steps, device):
    from robosuite.utils.transform_utils import quat2axisangle

    spec = EXT_ARMS[arm]

    def cameras(on):
        for c in cams:
            c.set_enabled(on)

    cameras(False)
    env.seed(stable_seed("env", *key) % 2**31)
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(P["settle_steps"]):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])

    t, success, tail, chunks, plan = 0, False, None, [], 0
    # Buffer for classical ACT Temporal Ensembling (Zhao et al., RSS 2023):
    # maps physical step index -> list of (replan_idx, predicted_unnormalized_action_7d)
    act_StepBuffer = {}

    while t < max_steps and not success:
        cameras(True)
        obs = env.env._get_observations(force_update=True)
        cameras(False)

        def image(name):
            x = torch.from_numpy(obs[name][::-1, ::-1].copy()).permute(2, 0, 1)[None]
            return x.to(device, torch.float32) / 255.0

        state = np.concatenate(
            [obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
        ).astype(np.float32)
        batch = {
            "observation.images.image": image("agentview_image"),
            "observation.images.image2": image("robot0_eye_in_hand_image"),
            "observation.state": normalize(torch.from_numpy(state)[None].to(device), stats["sm"], stats["ss"]),
            "observation.language.tokens": lang[0],
            "observation.language.attention_mask": lang[1],
        }
        g = torch.Generator().manual_seed(stable_seed("noise", *key, plan))
        noise = torch.randn((1, 16, policy.model.config.max_action_dim), generator=g).to(device)
        norm = act_ext(policy, batch, arm, head_states, guide, tail, noise)
        k = P["exec_steps"]
        tail = torch.cat([norm[:, k:], norm[:, -1:].expand(-1, k, -1)], dim=1)
        chunk = unnormalize(norm, stats["am"], stats["as"])[0].cpu().numpy()
        if not np.isfinite(chunk).all():
            raise RuntimeError(f"non-finite action in {arm} {key}")

        if spec["act_ema"]:
            # Record all H=16 predictions into physical-time buffer
            for j in range(chunk.shape[0]):
                act_StepBuffer.setdefault(t + j, []).append(chunk[j].copy())

        done_actions = []
        for j in range(k):
            if t >= max_steps or success:
                break
            if spec["act_ema"]:
                preds = act_StepBuffer[t]  # Ordered oldest -> newest (Zhao et al. RSS 2023 Eq. 2: w_i = exp(-m * i))
                m_decay = 0.01
                weights = np.exp(-m_decay * np.arange(len(preds), dtype=np.float64))
                weights /= weights.sum()
                stacked = np.stack(preds, axis=0)
                a = preds[-1].copy()
                # Exponential temporal ensemble on continuous arm dims 0..5; discrete gripper dim 6 uses latest query
                a[:6] = (weights[:, None] * stacked[:, :6]).sum(axis=0).astype(np.float32)
            else:
                a = chunk[j]
            obs, _, done, _ = env.step(a.tolist())
            done_actions.append(a)
            success, t = bool(done), t + 1
        chunks.append(np.asarray(done_actions))
        plan += 1

    d2, bd2 = compute_traj_metrics(chunks, ARM_DIMS)
    return {"success": int(success), "steps": int(t), "d2": float(d2), "bd2": float(bd2)}


@torch.no_grad()
def evaluate_ext(suite, out, device, shard, n_shards, tasks, n_init, arms_filter=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    assert protocol_hash() == "ef07d06ca09d22c0", f"Unexpected decisive protocol hash: {protocol_hash()}"
    policy, sha = load_base(suite, device)
    attach_eb2_to_smolvla(policy.model)
    heads = {}
    for s in P["train_seeds"]:
        saved = torch.load(ext_head_path(out, suite, s), map_location=device, weights_only=True)
        if saved["base_sha"] != sha or saved["base_protocol"] != protocol_hash():
            raise RuntimeError(f"ext head {suite} seed{s} mismatch")
        heads[s] = saved["heads"]

    raw = LeRobotDatasetMetadata(DATASET).stats
    stats = {
        n: torch.as_tensor(raw[k][v], device=device, dtype=torch.float32)
        for n, k, v in [
            ("sm", "observation.state", "mean"),
            ("ss", "observation.state", "std"),
            ("am", "action", "mean"),
            ("as", "action", "std"),
        ]
    }
    guides = {
        "full": ChunkProximalGuide(**P["guide"]),
        "smooth_only": ChunkProximalGuide(**{**P["guide"], "anchor_beta": 0.0}),
        "anchor_only": ChunkProximalGuide(**{**P["guide"], "smooth_alpha": 0.0}),
        "no_exempt": ChunkProximalGuide(**{**P["guide"], "first_order_dims": ()}),
    }
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    ts, max_steps = benchmark.get_benchmark_dict()[suite](), P["suites"][suite]["max_steps"]

    active_arms = [a for a in EXT_ARMS if (not arms_filter or a in arms_filter)]
    res = Path(out) / "episodes" / f"{suite}_{shard}of{n_shards}.jsonl"
    res.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in res.parent.glob(f"{suite}_*.jsonl"):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["arm"], r["task"], r["init"]))

    with open(res, "a") as f:
        for task_id in range(tasks):
            todo = [
                (i, a)
                for i in range(n_init)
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
                seed, t0 = head_seed_for(task_id, init), time.time()
                r = episode_ext(
                    env,
                    cams,
                    inits[init],
                    policy,
                    lang,
                    stats,
                    arm,
                    heads[seed],
                    guides,
                    (suite, task_id, init),
                    max_steps,
                    device,
                )
                r.update(
                    suite=suite,
                    task=int(task_id),
                    init=int(init),
                    arm=arm,
                    head_seed=int(seed),
                    base_sha=sha[:16],
                    base_protocol=protocol_hash(),
                    sec=round(time.time() - t0, 2),
                )
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"[EXT {suite} task{task_id} init{init}] {arm:18s} success={r['success']} {r['sec']}s", flush=True)
            env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--suite", choices=list(P["suites"]), action="append")
    ap.add_argument("--arm", choices=list(EXT_ARMS), action="append")
    ap.add_argument("--out", default=str(REPO / "results" / "decisive_ext"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if not 0 <= a.shard < a.n_shards:
        ap.error("need 0 <= shard < n-shards")
    device = torch.device("cuda")
    for suite in a.suite or P["suites"]:
        if a.cmd == "train":
            for s in P["train_seeds"]:
                train_ext(suite, s, a.out, device, 2 if a.smoke else P["train"]["steps"])
        else:
            evaluate_ext(
                suite,
                a.out,
                device,
                a.shard,
                a.n_shards,
                1 if a.smoke else P["n_tasks"],
                1 if a.smoke else P["n_init"],
                arms_filter=set(a.arm) if a.arm else None,
            )


if __name__ == "__main__":
    main()
