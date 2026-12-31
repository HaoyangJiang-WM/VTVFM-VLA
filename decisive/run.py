#!/usr/bin/env python3
"""Train the curvature and readout heads, or evaluate all arms. See decisive/README.md."""
import argparse
import functools
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "LIBERO_repo")]
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
# Must precede eval_universal_vla, whose default "egl" does not exist on Windows.
os.environ.setdefault("MUJOCO_GL", "wgl" if sys.platform == "win32" else "egl")

import numpy as np
import torch
import torch.nn.functional as F

from chunk_guide import ChunkProximalGuide
from decisive.protocol import PROTOCOL as P, head_seed_for, protocol_hash, stable_seed
from eb2_fm import ZeroInitEulerianHead, _fused_eb2_pass, attach_eb2_to_smolvla, sample_actions_eb2
from eval_multiseed_icml import build_policy
from eval_universal_vla import compute_traj_metrics, normalize, prepare_libero_batch, unnormalize

DATASET = "HuggingFaceVLA/libero"
ARM_DIMS = [0, 1, 2, 3, 4, 5]


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def load_base(suite, device):
    path = REPO / "checkpoints" / P["suites"][suite]["base"]
    policy = build_policy(False, "baseline", str(path), device)
    # build_policy loads with strict=False, so verify that every tensor really arrived.
    want, have = torch.load(path, map_location="cpu", mmap=True, weights_only=True), policy.state_dict()
    bad = [k for k in have if k not in want or not torch.equal(have[k].cpu(), want[k])]
    if bad:
        raise RuntimeError(f"{path.name}: {len(bad)} tensors not loaded exactly, e.g. {bad[:3]}")
    for p in policy.parameters():
        p.requires_grad_(False)
    policy.eval()
    return policy, file_sha(path)


def head_path(out, suite, seed):
    return Path(out) / "heads" / f"{suite}_seed{seed}.pt"


@functools.lru_cache(maxsize=1)
def load_data(suite):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from libero.libero import benchmark

    meta = LeRobotDatasetMetadata(DATASET)
    tasks = list(meta.tasks.index)
    ts = benchmark.get_benchmark_dict()[suite]()
    langs = {ts.get_task(i).language for i in range(ts.n_tasks)}
    eps = meta.episodes
    idx = [i for a, b, names in zip(eps["dataset_from_index"], eps["dataset_to_index"], eps["tasks"])
           if any(n in langs for n in names) for i in range(int(a), int(b))]
    data = LeRobotDataset(DATASET, delta_timestamps={"action": [i / meta.fps for i in range(16)]})
    return meta, tasks, idx, data


def train(suite, seed, out, device, steps):
    from torch.utils.data import DataLoader, Subset

    path, cfg = head_path(out, suite, seed), P["train"]
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["protocol"] != protocol_hash() or saved["steps"] != steps:
            raise RuntimeError(f"{path} belongs to another protocol; use a new --out")
        print(f"skip existing {path}")
        return

    meta, tasks, idx, data = load_data(suite)
    need = steps * cfg["batch_size"]
    order = np.random.default_rng(stable_seed("data", suite, seed)).permutation(idx)[:need].tolist()
    if len(order) < need:
        raise RuntimeError(f"{suite}: only {len(order)} frames, need {need}")
    loader = DataLoader(Subset(data, order), batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    policy, sha = load_base(suite, device)
    m = policy.model
    torch.manual_seed(stable_seed("train", suite, seed))
    attach_eb2_to_smolvla(m)  # needed by _fused_eb2_pass; its own output is ignored
    m.eb2_accel_head.requires_grad_(False)
    heads = {k: ZeroInitEulerianHead(m.action_out_proj.in_features, m.action_out_proj.out_features).to(device)
             for k in ("eb2", "readout")}
    opts = {k: torch.optim.AdamW(h.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            for k, h in heads.items()}
    scheds = {k: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=steps, eta_min=cfg["lr_min"])
              for k, o in opts.items()}
    captured = {}
    hook = m.action_out_proj.register_forward_pre_hook(lambda _, a: captured.__setitem__("h", a[0].detach()))
    choices, tokenizer = torch.tensor(cfg["dt_choices"], device=device), m.vlm_with_expert.processor.tokenizer
    log, t0 = [], time.time()

    for step, raw in enumerate(loader, 1):
        b = prepare_libero_batch(raw, tasks, tokenizer, meta.stats, device)
        with torch.no_grad():
            images, img_masks = policy.prepare_images(b)
            pre = m.embed_prefix(images, img_masks, b["observation.language.tokens"],
                                 b["observation.language.attention_mask"], state=policy.prepare_state(b))
            x0, n = b["action"], b["action"].shape[0]
            noise, t = m.sample_noise(x0.shape, device), m.sample_time(n, device)
            tv = t.view(n, 1, 1)
            x_t = tv * noise + (1 - tv) * x0
            u, _ = _fused_eb2_pass(m, *pre, x_t, t)
            h = captured["h"]
            dt = torch.minimum(choices[torch.randint(len(choices), (n,), device=device)], (t - 1e-3).clamp_min(1e-3))
            dv = dt.view(n, 1, 1)
            u_mid, _ = _fused_eb2_pass(m, *pre, x_t - 0.5 * dv * u, (t - 0.5 * dt).clamp_min(1e-3))
            c = cfg["target_clip"]
            # At NFE=1 the sampler applies u - 0.5*a, so the readout head regresses the plain FM residual.
            target = {"eb2": (u_mid - u).clamp(-c, c), "readout": (noise - x0) - u}
            scale = {"eb2": -0.5 * dv, "readout": torch.full_like(dv, -0.5)}
            pad = b.get("action_is_pad")
            valid = torch.ones(x0.shape[:2], device=device) if pad is None else (~pad).float()
            weight = valid.unsqueeze(-1) * (tv > cfg["t_min"]).float()
            denom = valid.sum().clamp_min(1) * x0.shape[-1]
        row = {"step": step}
        for k, head in heads.items():
            loss = ((scale[k] * head(h) - target[k]) ** 2 * weight).sum() / denom
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), cfg["grad_clip"])
            opts[k].step()
            scheds[k].step()
            row[k], row[f"{k}_zero"] = loss.item(), ((target[k] ** 2 * weight).sum() / denom).item()
        if not all(np.isfinite(v) for v in row.values()):
            raise RuntimeError(f"non-finite loss {row}")
        log.append(row)
        if step == 1 or step % 50 == 0 or step == steps:
            print(f"[{suite} seed{seed}] {step}/{steps} {time.time() - t0:.0f}s {row}", flush=True)
    hook.remove()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"heads": {k: h.state_dict() for k, h in heads.items()}, "base_sha": sha,
                "protocol": protocol_hash(), "suite": suite, "seed": seed, "steps": steps, "log": log}, tmp)
    os.replace(tmp, path)


def act(policy, batch, arm, head_states, guide, tail, noise):
    spec, m = P["arms"][arm], policy.model
    if spec["head"]:
        m.eb2_accel_head.load_state_dict(head_states[spec["head"]])
    images, img_masks = policy.prepare_images(batch)
    out = sample_actions_eb2(
        m, images, img_masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"],
        policy.prepare_state(batch), num_steps=P["nfe"], guide=guide if spec["guide"] else None,
        prev_tail=tail if spec["guide"] else None, noise=noise, rho=P["rho"] if spec["head"] else 0.0)
    return out.unsqueeze(0) if out.ndim == 2 else out


def episode(env, cams, init_state, policy, lang, stats, arm, head_states, guide, key, max_steps, device):
    from robosuite.utils.transform_utils import quat2axisangle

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
    while t < max_steps and not success:
        cameras(True)
        obs = env.env._get_observations(force_update=True)
        cameras(False)
        def image(name):
            x = torch.from_numpy(obs[name][::-1, ::-1].copy()).permute(2, 0, 1)[None]
            return x.to(device, torch.float32) / 255.0
        state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"]]).astype(np.float32)
        batch = {"observation.images.image": image("agentview_image"),
                 "observation.images.image2": image("robot0_eye_in_hand_image"),
                 "observation.state": normalize(torch.from_numpy(state)[None].to(device), stats["sm"], stats["ss"]),
                 "observation.language.tokens": lang[0], "observation.language.attention_mask": lang[1]}
        # Noise depends only on episode and replan index, so all arms get identical draws.
        g = torch.Generator().manual_seed(stable_seed("noise", *key, plan))
        noise = torch.randn((1, 16, policy.model.config.max_action_dim), generator=g).to(device)
        norm = act(policy, batch, arm, head_states, guide, tail, noise)
        k = P["exec_steps"]
        tail = torch.cat([norm[:, k:], norm[:, -1:].expand(-1, k, -1)], dim=1)
        chunk, done_actions = unnormalize(norm, stats["am"], stats["as"])[0].cpu().numpy(), []
        if not np.isfinite(chunk).all():
            raise RuntimeError(f"non-finite action in {arm} {key}")
        for a in chunk[:k]:
            if t >= max_steps or success:
                break
            obs, _, done, _ = env.step(a.tolist())
            done_actions.append(a)
            success, t = bool(done), t + 1
        chunks.append(np.asarray(done_actions))
        plan += 1
    d2, bd2 = compute_traj_metrics(chunks, ARM_DIMS)
    return {"success": int(success), "steps": t, "d2": d2, "bd2": bd2}


@torch.no_grad()
def evaluate(suite, out, device, shard, n_shards, tasks, n_init):
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    policy, sha = load_base(suite, device)
    attach_eb2_to_smolvla(policy.model)
    heads = {}
    for s in P["train_seeds"]:
        saved = torch.load(head_path(out, suite, s), map_location=device, weights_only=True)
        if saved["base_sha"] != sha or saved["protocol"] != protocol_hash():
            raise RuntimeError(f"head {suite} seed{s} was trained on another backbone or protocol")
        heads[s] = saved["heads"]
    raw = LeRobotDatasetMetadata(DATASET).stats
    stats = {n: torch.as_tensor(raw[k][v], device=device, dtype=torch.float32) for n, k, v in
             [("sm", "observation.state", "mean"), ("ss", "observation.state", "std"),
              ("am", "action", "mean"), ("as", "action", "std")]}
    guide = ChunkProximalGuide(**P["guide"])
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    ts, max_steps = benchmark.get_benchmark_dict()[suite](), P["suites"][suite]["max_steps"]

    res = Path(out) / "episodes" / f"{suite}_{shard}of{n_shards}.jsonl"
    res.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    # Read every shard file, so changing the shard count on resume never duplicates episodes.
    for f in res.parent.glob(f"{suite}_*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["protocol"] != protocol_hash():
                raise RuntimeError(f"{f} belongs to another protocol; use a new --out")
            done.add((r["arm"], r["task"], r["init"]))

    with open(res, "a") as f:
        for task_id in range(tasks):
            todo = [(i, a) for i in range(n_init) if (task_id * P["n_init"] + i) % n_shards == shard
                    for a in P["arms"] if (a, task_id, i) not in done]
            if not todo:
                continue
            task, inits = ts.get_task(task_id), ts.get_task_init_states(task_id)
            env = OffScreenRenderEnv(bddl_file_name=os.path.join(
                get_libero_path("bddl_files"), task.problem_folder, task.bddl_file), camera_heights=256, camera_widths=256)
            cams = [v for k, v in env.env._observables.items() if "image" in k]
            tok = tokenizer([task.language], return_tensors="pt", padding="max_length", max_length=32, truncation=True)
            lang = (tok["input_ids"].to(device), tok["attention_mask"].to(device, torch.bool))
            for init, arm in todo:
                seed, t0 = head_seed_for(task_id, init), time.time()
                r = episode(env, cams, inits[init], policy, lang, stats, arm, heads[seed], guide,
                            (suite, task_id, init), max_steps, device)
                r.update(suite=suite, task=task_id, init=init, arm=arm, head_seed=seed, base_sha=sha[:16],
                         protocol=protocol_hash(), sec=round(time.time() - t0, 2))
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"[{suite} task{task_id} init{init}] {arm:14s} success={r['success']} {r['sec']}s", flush=True)
            env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--suite", choices=list(P["suites"]), action="append", help="default: all suites")
    ap.add_argument("--out", default=str(REPO / "results" / "decisive"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="2 train steps or 1 init of 1 task; never the real --out")
    a = ap.parse_args()
    if not 0 <= a.shard < a.n_shards:
        ap.error("need 0 <= shard < n-shards")
    if a.smoke and Path(a.out).resolve() == (REPO / "results" / "decisive").resolve():
        ap.error("--smoke needs its own --out")
    device = torch.device("cuda")
    for suite in a.suite or P["suites"]:
        if a.cmd == "train":
            for s in P["train_seeds"]:
                train(suite, s, a.out, device, 2 if a.smoke else P["train"]["steps"])
        else:
            for s in P["train_seeds"]:
                if not a.smoke and torch.load(head_path(a.out, suite, s), weights_only=True)["steps"] != P["train"]["steps"]:
                    raise RuntimeError("smoke-trained heads cannot be used for the real evaluation")
            evaluate(suite, a.out, device, a.shard, a.n_shards, 1 if a.smoke else P["n_tasks"], 1 if a.smoke else P["n_init"])


if __name__ == "__main__":
    main()
