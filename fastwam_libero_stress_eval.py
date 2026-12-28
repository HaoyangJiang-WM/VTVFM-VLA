#!/usr/bin/env python3
"""
Zero-cost stress & dynamics evaluation on saved 1800-step FastWAM checkpoints
(fwam_baseline_1800.pt vs fwam_scheme_b_1800.pt) on LIBERO-10:
1. Standard replan_steps=10 -> SR, global arm_d2, chunk-boundary d2, p99_d2
2. Long open-loop replan_steps=20 -> SR, arm_d2, boundary_d2
3. Observation perturbation (img_noise=0.10, proprio_noise=0.05) -> SR, arm_d2
"""
import argparse
import collections
import json
import os
import sys

FASTWAM_ROOT = "/sciclone/scr10/hjiang16/FastWAM"
for p in [
    f"{FASTWAM_ROOT}/src",
    FASTWAM_ROOT,
    f"{FASTWAM_ROOT}/experiments/libero",
    "/sciclone/scr10/hjiang16/vtvfm_vla/lerobot/src/lerobot/policies/smolvla",
    "/sciclone/scr10/hjiang16/vtvfm_vla",
]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from libero.libero import benchmark
from experiments.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    invert_gripper_action,
    quat2axisangle,
)

from vtv_fm_bridge import SpatioTemporalVariationalBridge
from chunk_guide import ChunkProximalGuide
from fastwam_vtv_finetune_eval import (
    VTVActionEncoder,
    build_fastwam_model_and_processor,
    center_crop_resize_np,
    infer_action_vtv,
)


def run_stress_eval(
    model,
    processor,
    mode: str,
    bridge,
    prompt_cache: dict,
    suite_name: str,
    task_ids: list[int],
    num_trials: int,
    num_inference_steps: int,
    replan_steps: int,
    img_noise_std: float,
    proprio_noise_std: float,
    infer_sigma_v: float = 0.05,
    warm_start_gain: float = 0.3,
    guide: ChunkProximalGuide | None = None,
    seed: int = 42,
):
    bench_dict = benchmark.get_benchmark_dict()
    task_suite = bench_dict[suite_name]()
    max_steps = 520 if suite_name == "libero_10" else 300
    act_norm = processor.normalizer.normalizers["action"]["default"]
    state_norm = processor.normalizer.normalizers["state"]["default"]

    total_succ = 0
    total_eps = 0
    all_d2 = []
    boundary_d2 = []
    per_task = {}

    rng = np.random.default_rng(seed)

    for tid in task_ids:
        task = task_suite.get_task(tid)
        init_states = task_suite.get_task_init_states(tid)
        env, task_desc = get_libero_env(task, resolution=256, seed=seed)
        ctx, ctx_mask = prompt_cache[task_desc]

        task_succ = 0
        for trial in range(num_trials):
            env.reset()
            obs = env.set_init_state(init_states[trial % len(init_states)])
            action_plan = collections.deque()
            exec_arms = []
            is_boundary = []
            prev_raw_act = None
            t_step = 0
            just_replanned = False

            while t_step < max_steps + 10:
                if t_step < 10:
                    obs, _, done, _ = env.step(get_libero_dummy_action())
                    t_step += 1
                    continue

                if not action_plan:
                    imgs = get_libero_image(obs)
                    p = center_crop_resize_np(imgs["image"], 224, 224)
                    w = center_crop_resize_np(imgs["wrist_image"], 224, 224)
                    rgb = np.concatenate([p, w], axis=1)
                    x_img = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(
                        device=model.device, dtype=model.torch_dtype
                    )
                    x_img = x_img * (2.0 / 255.0) - 1.0
                    if img_noise_std > 0.0:
                        noise_t = torch.from_numpy(
                            rng.normal(0.0, img_noise_std, size=x_img.shape).astype(np.float32)
                        ).to(device=model.device, dtype=model.torch_dtype)
                        x_img = (x_img + noise_t).clamp(-1.0, 1.0)

                    state = np.concatenate(
                        (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                    ).astype(np.float32)
                    proprio = state_norm.forward(torch.from_numpy(state).unsqueeze(0))[0].to(
                        device=model.device, dtype=model.torch_dtype
                    )
                    if proprio_noise_std > 0.0:
                        p_noise = torch.from_numpy(
                            rng.normal(0.0, proprio_noise_std, size=proprio.shape).astype(np.float32)
                        ).to(device=model.device, dtype=model.torch_dtype)
                        proprio = proprio + p_noise

                    v0_warm = None
                    if mode == "scheme_b" and warm_start_gain > 0.0 and prev_raw_act is not None:
                        tail = prev_raw_act[replan_steps:, :6]
                        if tail.shape[0] > 0:
                            v_res = torch.zeros((1, 32, 6), dtype=torch.float32)
                            v_res[:, : tail.shape[0], :] = (tail - tail[0:1, :]) * warm_start_gain
                            v0_warm = v_res

                    raw_act = infer_action_vtv(
                        model=model,
                        mode=mode,
                        bridge=bridge,
                        input_image=x_img,
                        proprio=proprio,
                        context=ctx,
                        context_mask=ctx_mask,
                        num_inference_steps=num_inference_steps,
                        seed=seed + trial,
                        infer_sigma_v=infer_sigma_v,
                        v0_warm=v0_warm,
                    )
                    if guide is not None:
                        p_tail = None
                        if prev_raw_act is not None and prev_raw_act.shape[0] > replan_steps:
                            rem = prev_raw_act[replan_steps:]
                            pad_len = raw_act.shape[0] - rem.shape[0]
                            p_tail = torch.cat([rem, rem[-1:].expand(pad_len, -1)], dim=0).unsqueeze(0)
                        raw_act = guide.guide_x1(raw_act.unsqueeze(0), prev_tail=p_tail)[0]
                    prev_raw_act = raw_act.clone()
                    denorm = act_norm.backward(raw_act.unsqueeze(0))[0].numpy()
                    denorm[..., -1] = denorm[..., -1] * 2.0 - 1.0
                    denorm = invert_gripper_action(denorm)
                    denorm[..., -1] = np.sign(denorm[..., -1])
                    action_plan.extend(denorm[:replan_steps])
                    just_replanned = True

                act = action_plan.popleft()
                exec_arms.append(act[:6].copy())
                is_boundary.append(just_replanned)
                just_replanned = False

                obs, _, done, _ = env.step(act.tolist())
                if done:
                    task_succ += 1
                    break
                t_step += 1

            total_eps += 1
            if len(exec_arms) >= 4:
                arr = np.asarray(exec_arms)
                d2 = np.diff(arr, n=2, axis=0)  # [T-2, 6] corresponding to index 1..T-2
                d2_sq = np.mean(d2**2, axis=1)  # [T-2]
                all_d2.extend(d2_sq.tolist())
                # Boundary indices: where step i or i+1 was a replan step
                for idx in range(len(d2_sq)):
                    if is_boundary[idx + 1] or is_boundary[idx + 2]:
                        boundary_d2.append(float(d2_sq[idx]))

        total_succ += task_succ
        per_task[tid] = {"success": task_succ, "trials": num_trials}
        print(
            f"  [replan={replan_steps} img_n={img_noise_std} prop_n={proprio_noise_std}] task {tid}: {task_succ}/{num_trials}",
            flush=True,
        )
        env.close()

    return {
        "replan_steps": replan_steps,
        "img_noise_std": img_noise_std,
        "proprio_noise_std": proprio_noise_std,
        "N": num_inference_steps,
        "success_rate": total_succ / max(1, total_eps),
        "successes": total_succ,
        "episodes": total_eps,
        "arm_d2": float(np.mean(all_d2)) if all_d2 else 0.0,
        "boundary_d2": float(np.mean(boundary_d2)) if boundary_d2 else 0.0,
        "p99_d2": float(np.percentile(all_d2, 99)) if all_d2 else 0.0,
        "per_task": per_task,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "scheme_b"], required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--save_json", type=str, required=True)
    parser.add_argument("--num_trials", type=int, default=5)
    parser.add_argument("--use_chunk_guide", action="store_true")
    parser.add_argument("--guide_blend", type=float, default=0.5)
    args = parser.parse_args()

    ckpt_path = hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224.pt")
    stats_path = hf_hub_download("yuanty/fastwam", "libero_uncond_2cam224_dataset_stats.json")
    prompt_cache_path = "/sciclone/scr10/hjiang16/vtvfm_vla/checkpoints/prompt_cache.pt"
    use_cached_prompts = os.path.exists(prompt_cache_path)
    model, processor, _ = build_fastwam_model_and_processor(
        ckpt_path, stats_path, device="cuda", load_text_encoder=not use_cached_prompts
    )

    bench_dict = benchmark.get_benchmark_dict()
    task_suite = bench_dict["libero_10"]()
    if use_cached_prompts:
        raw_cache = torch.load(prompt_cache_path, map_location="cpu")
        prompt_cache = {
            k: (v[0].to(device="cuda", dtype=model.torch_dtype), v[1].to(device="cuda"))
            for k, v in raw_cache.items()
        }
    else:
        prompt_cache = {}
        with torch.no_grad():
            for tid in range(task_suite.n_tasks):
                p = task_suite.get_task(tid).language
                c, m = model.encode_prompt(p)
                prompt_cache[p] = (c.detach(), m.detach())
        if model.text_encoder is not None:
            model.text_encoder.to("cpu")
            torch.cuda.empty_cache()

    bridge = None
    if args.mode == "scheme_b":
        bridge = SpatioTemporalVariationalBridge(
            horizon=32, sigma_v=0.25, gp_lengthscale=3.0, alpha=0.5, gamma=0.5, lam=2.0
        )
        model.action_expert.action_encoder = VTVActionEncoder(model.action_expert.action_encoder, action_dim=7)

    payload = torch.load(args.ckpt, map_location="cpu")
    model.action_expert.load_state_dict(payload["action_expert"])
    if model.proprio_encoder is not None and "proprio_encoder" in payload:
        model.proprio_encoder.load_state_dict(payload["proprio_encoder"])
    print(f"Loaded {args.mode} checkpoint from {args.ckpt}", flush=True)

    task_ids = list(range(10))
    configs = [
        ("standard_n2", 2, 10, 0.0, 0.0),
        ("long_openloop_r20_n2", 2, 20, 0.0, 0.0),
        ("obs_noise_n2", 2, 10, 0.15, 0.08),
    ]
    guide = ChunkProximalGuide(horizon=32, smooth_alpha=0.5, anchor_beta=2.0, anchor_len=4, first_order_dims=(6,), blend=args.guide_blend) if args.use_chunk_guide else None
    out = {"mode": f"{args.mode}_chunk_guide" if args.use_chunk_guide else args.mode, "ckpt": args.ckpt, "stress_tests": {}}
    for name, n_inf, replan, img_n, prop_n in configs:
        print(f"=== Running {name} ===", flush=True)
        res = run_stress_eval(
            model=model,
            processor=processor,
            mode=args.mode,
            bridge=bridge,
            prompt_cache=prompt_cache,
            suite_name="libero_10",
            task_ids=task_ids,
            num_trials=args.num_trials,
            num_inference_steps=n_inf,
            replan_steps=replan,
            img_noise_std=img_n,
            proprio_noise_std=prop_n,
            guide=guide,
        )
        out["stress_tests"][name] = res
        print(
            f"=== {name} SUMMARY: SR={res['success_rate']*100:.1f}% ({res['successes']}/{res['episodes']}), "
            f"arm_d2={res['arm_d2']:.6f}, boundary_d2={res['boundary_d2']:.6f}, p99_d2={res['p99_d2']:.6f} ===",
            flush=True,
        )

    os.makedirs(os.path.dirname(args.save_json), exist_ok=True)
    with open(args.save_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved stress eval to {args.save_json}", flush=True)


if __name__ == "__main__":
    main()
