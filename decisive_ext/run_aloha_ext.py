#!/usr/bin/env python3
"""
Cross-Morphology 14-DoF Bimanual Frozen-Backbone Orthogonal Evaluation (`smol_aloha_base.pt` & `smol_insertion_base.pt`).

Guarantees 100% Zero Backbone Drift (`assert 0` differing tensors across all 489 base weights!),
trains 3 seeds `{0, 1, 2}` of lightweight 14-DoF output heads (10,094 params, 0.002% of 450M SmolVLA,
exempting both discrete gripper dims `(6, 13)`), and evaluates `100` paired unique episodes per arm per suite
(rotating head training seed `ep % 3` and pairing exact `(suite, ep, plan)` noise draws!) across 8 arms:
  1. `euler` (`NFE = 1`)
  2. `act_ema` (`NFE = 1`, Zhao et al. RSS 2023 overlapping chunk temporal ensembling, `exp(-0.01 * age)`, grippers `(6, 13)` exempted)
  3. `seqguide` (`NFE = 1`, zero-training boundary-anchored Cholesky smoother, grippers `(6, 13)` exempted)
  4. `t1_readout_guide` (`NFE = 1`, pure 1st-order CFM residual head focused 50% at `t=1`, unclipped + `SeqGuide`)
  5. `t1_hybrid_guide` (`NFE = 1`, 50% 1st-order CFM + 50% two-step midpoint `u_2step` head focused 50% at `t=1`, unclipped + `SeqGuide`)
  6. `eb2_guide` (`NFE = 1`, pure midpoint curvature head, `rho = 0.15` + `SeqGuide`)
  7. `euler_nfe2` (`NFE = 2` Euler)
  8. `euler_nfe10` (`NFE = 10` Euler multi-step Oracle ceiling)
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO)]
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "win32" else "egl")

import numpy as np
import torch
import torch.nn.functional as F

from chunk_guide import ChunkProximalGuide
from decisive.protocol import stable_seed
from decisive.run import file_sha
from eb2_fm import ZeroInitEulerianHead, _fused_eb2_pass, attach_eb2_to_smolvla, sample_actions_eb2
from eval_multiseed_icml import build_policy
from eval_universal_vla import compute_traj_metrics, normalize, prepare_aloha_batch, unnormalize

ALOHA_SUITES = {
    "aloha_transfer_cube": {
        "base": "smol_aloha_base.pt",
        "dataset": "lerobot/aloha_sim_transfer_cube_human",
        "env_id": "gym_aloha/AlohaTransferCube-v0",
        "prompt": "Transfer the red cube from the right arm to the left arm.",
    },
    "aloha_insertion": {
        "base": "smol_insertion_base.pt",
        "dataset": "lerobot/aloha_sim_insertion_human",
        "env_id": "gym_aloha/AlohaInsertion-v0",
        "prompt": "Insert the peg into the socket.",
    },
}

ARM_DIMS_14 = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER_DIMS_14 = [6, 13]
CHUNK_SIZE = 50
EXEC_STEPS = 25
MAX_STEPS = 400
TRAIN_SEEDS = [0, 1, 2]

ALOHA_ARMS = {
    "euler": {"nfe": 1, "head": None, "guide": False, "act_ema": False, "rho": 0.0},
    "act_ema": {"nfe": 1, "head": None, "guide": False, "act_ema": True, "rho": 0.0},
    "seqguide": {"nfe": 1, "head": None, "guide": True, "act_ema": False, "rho": 0.0},
    "t1_readout_guide": {"nfe": 1, "head": "t1_readout", "guide": True, "act_ema": False, "rho": 1e6},
    "t1_hybrid_guide": {"nfe": 1, "head": "t1_hybrid", "guide": True, "act_ema": False, "rho": 1e6},
    "eb2_guide": {"nfe": 1, "head": "eb2", "guide": True, "act_ema": False, "rho": 0.15},
    "euler_nfe2": {"nfe": 2, "head": None, "guide": False, "act_ema": False, "rho": 0.0},
    "euler_nfe10": {"nfe": 10, "head": None, "guide": False, "act_ema": False, "rho": 0.0},
}


def load_aloha_base(suite: str, device: torch.device):
    path = REPO / "checkpoints" / ALOHA_SUITES[suite]["base"]
    policy = build_policy(True, "baseline", str(path), device)
    want = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    have = policy.state_dict()
    bad = [k for k in have if k not in want or not torch.equal(have[k].cpu(), want[k])]
    if bad:
        raise RuntimeError(f"{path.name}: {len(bad)} tensors not loaded exactly, e.g. {bad[:3]}")
    for p in policy.parameters():
        p.requires_grad_(False)
    policy.eval()
    return policy, file_sha(path)


def aloha_head_path(out, suite, seed):
    return Path(out) / "heads_aloha" / f"{suite}_seed{seed}.pt"


def train_aloha_heads(suite: str, seed: int, out: str, device: torch.device, steps: int = 300):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from torch.utils.data import DataLoader, Subset

    path = aloha_head_path(out, suite, seed)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("steps") == steps and saved.get("zero_backbone_drift"):
            print(f"skip existing {path}", flush=True)
            return

    scfg = ALOHA_SUITES[suite]
    meta = LeRobotDatasetMetadata(scfg["dataset"])
    dataset = LeRobotDataset(scfg["dataset"], delta_timestamps={"action": [i / meta.fps for i in range(CHUNK_SIZE)]})
    n_train = int(len(dataset) * 0.85)
    # Pre-cache 640 representative frames once per suite in memory -> eliminates 4,800 redundant PyAV video seeks!
    if not hasattr(train_aloha_heads, "_frame_cache") or train_aloha_heads._frame_cache[0] != suite:
        t_c0 = time.time()
        rng_c = np.random.default_rng(stable_seed("aloha_pool", suite))
        pool_idx = np.sort(rng_c.choice(n_train, size=min(640, n_train), replace=False)).tolist()
        pool = [dataset[i] for i in pool_idx]
        train_aloha_heads._frame_cache = (suite, pool)
        print(f"[ALOHA {suite}] Cached {len(pool)} dataset frames in {time.time() - t_c0:.1f}s!", flush=True)
    _, pool = train_aloha_heads._frame_cache
    need = steps * 16
    rng = np.random.default_rng(stable_seed("aloha_data", suite, seed))
    order = rng.choice(len(pool), size=need, replace=True).tolist()
    loader = DataLoader(Subset(pool, order), batch_size=16, shuffle=False, num_workers=0)

    policy, sha = load_aloha_base(suite, device)
    snap = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    m = policy.model
    torch.manual_seed(stable_seed("aloha_train", suite, seed))
    attach_eb2_to_smolvla(m)
    m.eb2_accel_head.requires_grad_(False)

    heads = {
        k: ZeroInitEulerianHead(m.action_out_proj.in_features, m.action_out_proj.out_features).to(device)
        for k in ("t1_readout", "t1_hybrid", "eb2")
    }
    opts = {k: torch.optim.AdamW(h.parameters(), lr=1e-4, weight_decay=1e-3) for k, h in heads.items()}
    scheds = {k: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=steps, eta_min=1e-5) for k, o in opts.items()}

    captured = {}
    hook = m.action_out_proj.register_forward_pre_hook(lambda _, a: captured.__setitem__("h", a[0].detach()))
    choices = torch.tensor([0.25, 0.5, 1.0], device=device)
    tokenizer = m.vlm_with_expert.processor.tokenizer
    t0 = time.time()

    for step, raw in enumerate(loader, 1):
        b = prepare_aloha_batch(raw, tokenizer, meta.stats, device, prompt_text=scfg["prompt"])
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

            cfm_res = (noise - x0) - u
            mid_diff = (u_mid - u).clamp(-2.0, 2.0)
            pad = b.get("action_is_pad")
            valid = torch.ones(x0.shape[:2], device=device) if pad is None else (~pad).float()
            dim_mask = torch.ones((1, 1, x0.shape[-1]), device=device)
            for gd in GRIPPER_DIMS_14:
                dim_mask[:, :, gd] = 0.0
            weight = valid.unsqueeze(-1) * dim_mask
            denom = valid.sum().clamp_min(1.0) * len(ARM_DIMS_14)

        losses = {}
        for k, head in heads.items():
            out_h = head(h)
            if k == "t1_readout":
                err = out_h - cfm_res
            elif k == "t1_hybrid":
                err = out_h - (0.5 * cfm_res + 0.5 * 0.5 * mid_diff)
            else:  # eb2 midpoint curvature: -0.5 * dt * a_pred ~ (u_mid - u)
                err = (-0.5 * dv * out_h) - mid_diff
            loss = ((err ** 2) * weight).sum() / denom
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opts[k].step()
            scheds[k].step()
            losses[k] = round(float(loss.item()), 5)
        if step == 1 or step % 50 == 0 or step == steps:
            print(f"[ALOHA {suite} seed{seed}] {step}/{steps} {time.time() - t0:.0f}s {losses}", flush=True)

    hook.remove()
    drifted = [k for k in snap if not torch.equal(policy.state_dict()[k].detach().cpu(), snap[k])]
    if drifted:
        raise RuntimeError(f"FATAL backbone drift in {suite}: {len(drifted)} tensors")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "heads": {k: h.state_dict() for k, h in heads.items()},
            "base_sha": sha,
            "suite": suite,
            "seed": seed,
            "steps": steps,
            "zero_backbone_drift": True,
        },
        tmp,
    )
    os.replace(tmp, path)


@torch.no_grad()
def act_aloha(policy, batch, arm, head_states, guide, tail, noise):
    spec, m = ALOHA_ARMS[arm], policy.model
    images, img_masks = policy.prepare_images(batch)
    lang_tok = batch["observation.language.tokens"]
    lang_mask = batch["observation.language.attention_mask"]
    state = policy.prepare_state(batch)

    if spec["head"] is not None:
        sd = head_states[spec["head"]]
        scaled_sd = {}
        for k, v in sd.items():
            # For t1_readout and t1_hybrid, head predicts delta_u directly -> scale by -2.0 so u - 0.5*a = u + delta_u
            sv = (-2.0 * v.clone()) if spec["head"].startswith("t1_") else v.clone()
            for gd in GRIPPER_DIMS_14:
                sv[gd] = 0.0
            scaled_sd[k] = sv
        m.eb2_accel_head.load_state_dict(scaled_sd)

    out = sample_actions_eb2(
        m,
        images,
        img_masks,
        lang_tok,
        lang_mask,
        state,
        num_steps=spec["nfe"],
        guide=guide if spec["guide"] else None,
        prev_tail=tail if spec["guide"] else None,
        noise=noise,
        rho=spec["rho"] if spec["head"] else 0.0,
    )
    return out.unsqueeze(0) if out.ndim == 2 else out


@torch.no_grad()
def evaluate_aloha(suite: str, out: str, device: torch.device, n_episodes: int = 100, shard: int = 0, n_shards: int = 1):
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    scfg = ALOHA_SUITES[suite]
    policy, sha = load_aloha_base(suite, device)
    attach_eb2_to_smolvla(policy.model)
    heads = {}
    for s in TRAIN_SEEDS:
        saved = torch.load(aloha_head_path(out, suite, s), map_location=device, weights_only=True)
        if saved["base_sha"] != sha:
            raise RuntimeError(f"SHA mismatch for {suite} seed{s}")
        heads[s] = saved["heads"]

    raw_stats = LeRobotDatasetMetadata(scfg["dataset"]).stats
    stats = {
        n: torch.as_tensor(raw_stats[k][v], device=device, dtype=torch.float32)
        for n, k, v in [
            ("sm", "observation.state", "mean"),
            ("ss", "observation.state", "std"),
            ("am", "action", "mean"),
            ("as", "action", "std"),
        ]
    }
    guide = ChunkProximalGuide(
        horizon=CHUNK_SIZE,
        smooth_alpha=0.5,
        anchor_beta=2.0,
        anchor_len=4,
        first_order_dims=GRIPPER_DIMS_14,
        blend=0.5,
    )
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    tok = tokenizer([scfg["prompt"]], return_tensors="pt", padding="max_length", max_length=24, truncation=True)
    lang = (tok["input_ids"].to(device), tok["attention_mask"].to(device, torch.bool))

    res_path = Path(out) / "episodes_aloha" / f"{suite}_{shard}of{n_shards}.jsonl"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for f_prev in res_path.parent.glob(f"{suite}*.jsonl"):
        for line in f_prev.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["ep"]))

    env = gym.make(scfg["env_id"], obs_type="pixels_agent_pos", max_episode_steps=MAX_STEPS)
    with open(res_path, "a") as f:
        for ep in range(n_episodes):
            if ep % n_shards != shard:
                continue
            seed = TRAIN_SEEDS[ep % len(TRAIN_SEEDS)]
            for arm, spec in ALOHA_ARMS.items():
                if (arm, ep) in done:
                    continue
                t0 = time.time()
                obs, _ = env.reset(seed=2000 + ep)
                ep_max_r, t, finished, tail, chunks, plan = 0.0, 0, False, None, [], 0
                act_buf = {}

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
                    g = torch.Generator().manual_seed(stable_seed("aloha_noise", suite, ep, plan))
                    noise = torch.randn((1, CHUNK_SIZE, 14), generator=g).to(device)
                    norm = act_aloha(policy, batch, arm, heads[seed], guide, tail, noise)
                    rem = norm[:, EXEC_STEPS:, :]
                    tail = torch.cat([rem, rem[:, -1:, :].expand(-1, CHUNK_SIZE - rem.shape[1], -1)], dim=1)
                    chunk = unnormalize(norm, stats["am"], stats["as"])[0].cpu().numpy()

                    if spec["act_ema"]:
                        for j in range(CHUNK_SIZE):
                            act_buf.setdefault(t + j, []).append(chunk[j].copy())

                    done_actions = []
                    for j in range(EXEC_STEPS):
                        if t >= MAX_STEPS or finished:
                            break
                        if spec["act_ema"]:
                            preds = act_buf[t]
                            w = np.exp(-0.01 * np.arange(len(preds), dtype=np.float64))
                            w /= w.sum()
                            stacked = np.stack(preds, axis=0)
                            a = preds[-1].copy()
                            a[ARM_DIMS_14] = (w[:, None] * stacked[:, ARM_DIMS_14]).sum(axis=0).astype(np.float32)
                        else:
                            a = chunk[j]
                        obs, reward, terminated, truncated, _ = env.step(a)
                        done_actions.append(a)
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
                    "arm": arm,
                    "head_seed": int(seed),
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
                if ep % 10 == 0 or ep == n_episodes - 1:
                    print(f"[ALOHA {suite} ep={ep:02d}] {arm:18s} succ={succ} r={ep_max_r:.1f} {rec['sec']}s", flush=True)
    env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "all"])
    ap.add_argument("--suite", choices=list(ALOHA_SUITES), action="append")
    ap.add_argument("--out", default=str(REPO / "results" / "decisive_ext"))
    ap.add_argument("--n-episodes", type=int, default=100)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    a = ap.parse_args()
    device = torch.device("cuda")
    for suite in a.suite or list(ALOHA_SUITES):
        if a.cmd in ("train", "all"):
            for s in TRAIN_SEEDS:
                train_aloha_heads(suite, s, a.out, device, steps=a.steps)
        if a.cmd in ("eval", "all"):
            evaluate_aloha(suite, a.out, device, n_episodes=a.n_episodes, shard=a.shard, n_shards=a.n_shards)


if __name__ == "__main__":
    main()
