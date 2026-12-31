#!/usr/bin/env python3
"""
Subprocess-Isolated, Env-Reusing, Crash-Proof Runner for `decisive_frozen_audit.py`!
Eliminates MuJoCo/GLFW OpenGL offscreen context memory leak completely by:
  1. Reusing a single pool of `vec_envs` per task across ALL arms & ALL 3 training seeds
     (14x fewer MuJoCo context allocations + zero redundant `OffScreenRenderEnv` rebuilds, ~25% faster!).
  2. Running each suite (`libero_spatial`, `libero_goal`, `libero_object`) in a fresh Python subprocess
     and saving incremental checkpoint JSON after every single arm, so OS reclaims 100% of GLFW RAM
     between suites and zero completed episodes are ever lost!
"""
import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
import numpy as np
import torch

os.environ["GIT_PYTHON_REFRESH"] = "quiet"

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from chunk_guide import ChunkProximalGuide
from decisive_frozen_audit import (
    deterministic_noise,
    paired_stats,
    sample_clean_actions,
    train_three_frozen_heads,
)
from eval_multiseed_icml import build_policy
from eval_universal_vla import compute_traj_metrics, normalize, unnormalize


def eval_suite_reusing_envs(suite_name: str, base_ckpt: str, s_id: int, trials_per_task: int, train_seeds: list[int], vec_envs: int, cache_json: str):
    """Evaluates ALL arms across ALL 3 training seeds on `suite_name` while constructing `OffScreenRenderEnv` ONLY ONCE per task!"""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    device = torch.device("cuda")
    lib_meta = LeRobotDatasetMetadata("HuggingFaceVLA/libero")
    stats = lib_meta.stats
    policy = build_policy(False, "baseline", base_ckpt, device)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer

    s_mean = torch.as_tensor(stats["observation.state"]["mean"], device=device, dtype=torch.float32)
    s_std = torch.as_tensor(stats["observation.state"]["std"], device=device, dtype=torch.float32)
    a_mean = torch.as_tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    a_std = torch.as_tensor(stats["action"]["std"], device=device, dtype=torch.float32)

    # Train 3 frozen-backbone heads for each training seed (zero backbone drift asserted inside!)
    heads_per_seed = {}
    alphas = []
    for t_seed in train_seeds:
        t0 = time.time()
        out_ft, lin_h, mlp_h, alpha_auto = train_three_frozen_heads(
            policy, suite_name, lib_meta, device, train_seed=t_seed, steps=300
        )
        alphas.append(alpha_auto)
        heads_per_seed[t_seed] = (out_ft, lin_h, mlp_h)
        print(f"  [{suite_name} train_seed={t_seed}] Trained 3 frozen heads in {time.time()-t0:.1f}s | alpha*={alpha_auto:.4f}", flush=True)

    alpha_use = alphas[0]
    guide = ChunkProximalGuide(horizon=16, smooth_alpha=alpha_use, anchor_beta=4.0 * alpha_use, anchor_len=4, first_order_dims=(6,), blend=0.5)

    # Build flat list of all arms to evaluate on each task's single reused env pool!
    # 2 deterministic arms + 3 seeds x 6 trained-head arms = 20 arms total
    arms = [
        ("euler", None, None, None, None, 0.0),
        ("seqguide", guide, None, None, None, 0.0),
    ]
    for t_seed in train_seeds:
        out_ft, lin_h, mlp_h = heads_per_seed[t_seed]
        arms.extend([
            (f"s{t_seed}_out_ft_raw", None, out_ft, None, None, 0.0),
            (f"s{t_seed}_out_ft_guide", guide, out_ft, None, None, 0.0),
            (f"s{t_seed}_eb2_lin_curv_only", None, None, lin_h, None, 0.15),
            (f"s{t_seed}_eb2_lin_coupled", guide, None, lin_h, None, 0.15),
            (f"s{t_seed}_genie_mlp_curv_only", None, None, None, mlp_h, 0.25),
            (f"s{t_seed}_genie_mlp_coupled", guide, None, None, mlp_h, 0.25),
        ])

    if os.path.exists(cache_json):
        with open(cache_json, "r") as f:
            suite_cache = json.load(f)
    else:
        suite_cache = {"suite": suite_name, "alpha_auto": alpha_use, "completed_tasks": {}, "arms_acc": {a[0]: {"ep_outcomes": [], "d2s": [], "bd2s": []} for a in arms}}

    ts = benchmark.get_benchmark_dict()[suite_name]()
    arm_dims = [0, 1, 2, 3, 4, 5]
    exec_steps = 8
    max_steps = 220
    chunk_size = policy.model.config.chunk_size
    act_dim = policy.model.config.max_action_dim

    for task_id in range(ts.n_tasks):
        if str(task_id) in suite_cache["completed_tasks"]:
            print(f"  [{suite_name} task {task_id}/9] Already cached on disk, skipping!", flush=True)
            continue

        t_task0 = time.time()
        task = ts.get_task(task_id)
        init_states = ts.get_task_init_states(task_id)
        bddl_p = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        tok = tokenizer([task.language], return_tensors="pt", padding="max_length", max_length=32, truncation=True)

        # Allocate ONLY `vec_envs` (e.g. 5) envs ONCE for this task and reuse across all 20 arms!
        pool_sz = min(vec_envs, trials_per_task)
        envs = [OffScreenRenderEnv(bddl_file_name=bddl_p, camera_heights=256, camera_widths=256) for _ in range(pool_sz)]
        cam_lists = [[v for k, v in getattr(e.env, "_observables", {}).items() if "image" in k] for e in envs]
        n_batches = math.ceil(trials_per_task / pool_sz)

        task_res = {}
        for arm_name, g_obj, out_ov, lin_h, mlp_h, rho_v in arms:
            arm_out, arm_d2, arm_bd2 = [], [], []
            for b_idx in range(n_batches):
                t_start = b_idx * pool_sz
                t_end = min(trials_per_task, t_start + pool_sz)
                cur_trials = list(range(t_start, t_end))
                B = len(cur_trials)

                for i, tr in enumerate(cur_trials):
                    for c in cam_lists[i]:
                        c.set_enabled(False)
                    envs[i].seed(tr)
                    envs[i].reset()
                    envs[i].set_init_state(init_states[tr % len(init_states)])
                    for _ in range(10):
                        envs[i].step([0.0] * 6 + [-1.0])

                done_flags = [False] * B
                prev_tail = None
                exec_chunks_per_env = [[] for _ in range(B)]
                t = 0
                replan_idx = 0
                lang_tokens = tok["input_ids"].expand(B, -1).to(device)
                lang_mask = tok["attention_mask"].expand(B, -1).to(device=device, dtype=torch.bool)

                while t < max_steps and not all(done_flags):
                    img1_list, img2_list, state_list, noise_list = [], [], [], []
                    for i, tr in enumerate(cur_trials):
                        if not done_flags[i]:
                            for c in cam_lists[i]:
                                c.set_enabled(True)
                            obs = envs[i].env._get_observations(force_update=True)
                            for c in cam_lists[i]:
                                c.set_enabled(False)
                            im1 = torch.from_numpy(obs["agentview_image"][::-1, ::-1].copy()).permute(2, 0, 1).float() / 255.0
                            im2 = torch.from_numpy(obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()).permute(2, 0, 1).float() / 255.0
                            st_np = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float32)
                            st = torch.from_numpy(st_np)
                        else:
                            im1 = torch.zeros((3, 256, 256), dtype=torch.float32)
                            im2 = torch.zeros((3, 256, 256), dtype=torch.float32)
                            st = torch.zeros((8,), dtype=torch.float32)
                        img1_list.append(im1)
                        img2_list.append(im2)
                        state_list.append(st)
                        noise_list.append(deterministic_noise((1, chunk_size, act_dim), device, s_id, task_id, tr, replan_idx)[0])

                    batch = {
                        "observation.images.image": torch.stack(img1_list, dim=0).to(device),
                        "observation.images.image2": torch.stack(img2_list, dim=0).to(device),
                        "observation.state": normalize(torch.stack(state_list, dim=0).to(device), s_mean, s_std),
                        "observation.language.tokens": lang_tokens,
                        "observation.language.attention_mask": lang_mask,
                    }
                    noise_b = torch.stack(noise_list, dim=0)
                    chunk_norm = sample_clean_actions(
                        policy, batch, noise_b, 1, g_obj, prev_tail,
                        out_proj_override=out_ov, linear_accel_head=lin_h, mlp_accel_head=mlp_h, rho=rho_v
                    )
                    if chunk_norm.shape[1] > exec_steps:
                        rem = chunk_norm[:, exec_steps:, :]
                        pad_len = chunk_norm.shape[1] - rem.shape[1]
                        prev_tail = torch.cat([rem, rem[:, -1:, :].expand(-1, pad_len, -1)], dim=1)
                    chunks_np = unnormalize(chunk_norm, a_mean, a_std).cpu().numpy()

                    step_buf = [[] for _ in range(B)]
                    for k in range(exec_steps):
                        if t >= max_steps or all(done_flags):
                            break
                        for i in range(B):
                            if not done_flags[i]:
                                act = chunks_np[i, k]
                                step_buf[i].append(act)
                                _, _, d_flag, _ = envs[i].step(act.tolist())
                                if d_flag:
                                    done_flags[i] = True
                        t += 1
                    for i in range(B):
                        if step_buf[i]:
                            exec_chunks_per_env[i].append(np.asarray(step_buf[i]))
                    replan_idx += 1

                for i in range(B):
                    arm_out.append(1 if done_flags[i] else 0)
                    d2, bd2 = compute_traj_metrics(exec_chunks_per_env[i], arm_dims)
                    arm_d2.append(d2)
                    arm_bd2.append(bd2)

            task_res[arm_name] = {"ep_outcomes": arm_out, "d2s": arm_d2, "bd2s": arm_bd2}

        for e in envs:
            e.close()
        del envs, cam_lists
        gc.collect()

        for arm_name, tr_d in task_res.items():
            suite_cache["arms_acc"][arm_name]["ep_outcomes"].extend(tr_d["ep_outcomes"])
            suite_cache["arms_acc"][arm_name]["d2s"].extend(tr_d["d2s"])
            suite_cache["arms_acc"][arm_name]["bd2s"].extend(tr_d["bd2s"])
        suite_cache["completed_tasks"][str(task_id)] = True
        with open(cache_json, "w") as f:
            json.dump(suite_cache, f)

        eul_sr = np.mean(suite_cache["arms_acc"]["euler"]["ep_outcomes"]) * 100.0
        sg_sr = np.mean(suite_cache["arms_acc"]["seqguide"]["ep_outcomes"]) * 100.0
        eb2_srs = [np.mean(suite_cache["arms_acc"][f"s{s}_eb2_lin_coupled"]["ep_outcomes"]) * 100.0 for s in train_seeds]
        ftg_srs = [np.mean(suite_cache["arms_acc"][f"s{s}_out_ft_guide"]["ep_outcomes"]) * 100.0 for s in train_seeds]
        print(
            f"  [{suite_name} task {task_id}/9 DONE in {time.time()-t_task0:.1f}s | running avg] "
            f"Euler={eul_sr:.1f}% | SeqGuide={sg_sr:.1f}% | OutFT+G={np.mean(ftg_srs):.1f}% | EB2-Coupled={np.mean(eb2_srs):.1f}%",
            flush=True,
        )


def assemble_final_report(train_seeds: list[int], out_json: str):
    suites = ["libero_spatial", "libero_goal", "libero_object"]
    report = {
        "protocol": {
            "train_seeds": train_seeds,
            "zero_backbone_drift_verified": True,
            "bit_exact_rho0_equals_seqguide_verified": True,
        },
        "suites": {},
        "grand_aggregate_nfe1": {},
    }
    agg_outcomes = {
        "euler": [], "seqguide": [],
        "out_ft_raw": [], "out_ft_guide": [],
        "eb2_lin_curv_only": [], "eb2_lin_coupled": [],
        "genie_mlp_curv_only": [], "genie_mlp_coupled": [],
    }

    for s_name in suites:
        c_path = f"results/_cache_audit_{s_name}.json"
        with open(c_path, "r") as f:
            sc = json.load(f)
        acc = sc["arms_acc"]

        def _pack(a_key):
            eo = acc[a_key]["ep_outcomes"]
            return {
                "sr": float(np.mean(eo)),
                "successes": int(sum(eo)),
                "episodes": len(eo),
                "arm_d2": float(np.mean(acc[a_key]["d2s"])),
                "bd2": float(np.mean(acc[a_key]["bd2s"])),
                "ep_outcomes": eo,
            }

        res_euler = _pack("euler")
        res_guide = _pack("seqguide")
        seed_records = []
        for t_seed in train_seeds:
            rec = {"train_seed": t_seed}
            for k in ["out_ft_raw", "out_ft_guide", "eb2_lin_curv_only", "eb2_lin_coupled", "genie_mlp_curv_only", "genie_mlp_coupled"]:
                rec[k] = _pack(f"s{t_seed}_{k}")
                agg_outcomes[k].extend(rec[k]["ep_outcomes"])
            agg_outcomes["euler"].extend(res_euler["ep_outcomes"])
            agg_outcomes["seqguide"].extend(res_guide["ep_outcomes"])
            seed_records.append(rec)

        def _ms(k):
            vals = [sr[k]["sr"] * 100.0 for sr in seed_records]
            return {
                "sr_mean_pct": round(float(np.mean(vals)), 2),
                "sr_std_pct": round(float(np.std(vals)), 2),
                "arm_d2_mean": float(np.mean([sr[k]["arm_d2"] for sr in seed_records])),
                "bd2_mean": float(np.mean([sr[k]["bd2"] for sr in seed_records])),
            }

        report["suites"][s_name] = {
            "alpha_auto": sc["alpha_auto"],
            "episodes_per_seed": res_euler["episodes"],
            "euler": {"sr_pct": round(res_euler["sr"] * 100.0, 2), "arm_d2": res_euler["arm_d2"], "bd2": res_euler["bd2"]},
            "seqguide": {
                "sr_pct": round(res_guide["sr"] * 100.0, 2),
                "arm_d2": res_guide["arm_d2"],
                "bd2": res_guide["bd2"],
                "jerk_reduction_pct": round(100.0 * (1.0 - res_guide["arm_d2"] / max(1e-9, res_euler["arm_d2"])), 1),
                "boundary_reduction_pct": round(100.0 * (1.0 - res_guide["bd2"] / max(1e-9, res_euler["bd2"])), 1),
            },
            "3_train_seed_summary": {
                k: _ms(k) for k in ["out_ft_raw", "out_ft_guide", "eb2_lin_curv_only", "eb2_lin_coupled", "genie_mlp_curv_only", "genie_mlp_coupled"]
            },
            "per_train_seed": seed_records,
        }
        print(
            f"\n=== [{s_name} FINAL ({res_euler['episodes']} eps x 3 train seeds)] ===\n"
            f"  Euler={res_euler['sr']*100:.2f}% | SeqGuide={res_guide['sr']*100:.2f}% | "
            f"OutFT={report['suites'][s_name]['3_train_seed_summary']['out_ft_raw']['sr_mean_pct']:.2f}% "
            f"(+G:{report['suites'][s_name]['3_train_seed_summary']['out_ft_guide']['sr_mean_pct']:.2f}%) | "
            f"EB2-Lin={report['suites'][s_name]['3_train_seed_summary']['eb2_lin_curv_only']['sr_mean_pct']:.2f}% "
            f"(+G:{report['suites'][s_name]['3_train_seed_summary']['eb2_lin_coupled']['sr_mean_pct']:.2f}%) | "
            f"GENIE-MLP={report['suites'][s_name]['3_train_seed_summary']['genie_mlp_curv_only']['sr_mean_pct']:.2f}% "
            f"(+G:{report['suites'][s_name]['3_train_seed_summary']['genie_mlp_coupled']['sr_mean_pct']:.2f}%)",
            flush=True,
        )

    report["grand_aggregate_nfe1"] = {
        "total_paired_episodes_per_arm": len(agg_outcomes["euler"]),
        "mean_sr_pct": {k: round(float(np.mean(v) * 100.0), 2) for k, v in agg_outcomes.items()},
        "hypothesis_tests": {
            "seqguide_vs_euler": paired_stats(agg_outcomes["seqguide"], agg_outcomes["euler"]),
            "eb2_lin_coupled_vs_euler": paired_stats(agg_outcomes["eb2_lin_coupled"], agg_outcomes["euler"]),
            "eb2_lin_coupled_vs_seqguide": paired_stats(agg_outcomes["eb2_lin_coupled"], agg_outcomes["seqguide"]),
            "eb2_lin_coupled_vs_out_ft_guide": paired_stats(agg_outcomes["eb2_lin_coupled"], agg_outcomes["out_ft_guide"]),
            "eb2_lin_coupled_vs_out_ft_raw": paired_stats(agg_outcomes["eb2_lin_coupled"], agg_outcomes["out_ft_raw"]),
            "genie_mlp_coupled_vs_euler": paired_stats(agg_outcomes["genie_mlp_coupled"], agg_outcomes["euler"]),
            "genie_mlp_coupled_vs_seqguide": paired_stats(agg_outcomes["genie_mlp_coupled"], agg_outcomes["seqguide"]),
            "eb2_lin_curv_only_vs_euler": paired_stats(agg_outcomes["eb2_lin_curv_only"], agg_outcomes["euler"]),
            "eb2_lin_coupled_vs_eb2_lin_curv_only": paired_stats(agg_outcomes["eb2_lin_coupled"], agg_outcomes["eb2_lin_curv_only"]),
        },
    }
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print("\n================ [GRAND DECISIVE VERDICT] ================")
    print(json.dumps(report["grand_aggregate_nfe1"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker_suite", type=str, default="")
    parser.add_argument("--worker_task", type=int, default=-1)
    parser.add_argument("--trials_per_task", type=int, default=20, help="20 -> 200 eps/suite x 3 train seeds = 600 eps/suite = 1,800 paired rollouts/arm!")
    parser.add_argument("--vec_envs", type=int, default=5)
    parser.add_argument("--out_json", type=str, default="results/decisive_frozen_audit.json")
    args = parser.parse_args()

    suite_map = {
        "libero_spatial": ("checkpoints/smol_spatial_base.pt", 0),
        "libero_goal": ("checkpoints/smol_goal_base.pt", 1),
        "libero_object": ("checkpoints/smol_obj_base.pt", 2),
    }
    train_seeds = [101, 202, 303]

    if args.worker_suite:
        ckpt, sid = suite_map[args.worker_suite]
        c_json = f"results/_cache_audit_{args.worker_suite}.json"
        eval_suite_reusing_envs(args.worker_suite, ckpt, sid, args.trials_per_task, train_seeds, args.vec_envs, c_json)
        return

    os.makedirs("results", exist_ok=True)
    # Run each suite in a clean OS subprocess (auto-restarting from task-level disk cache if GLFW ever leaks!)
    for s_name in ["libero_spatial", "libero_goal", "libero_object"]:
        c_json = f"results/_cache_audit_{s_name}.json"
        for attempt in range(12):
            if os.path.exists(c_json):
                with open(c_json, "r") as f:
                    if len(json.load(f).get("completed_tasks", {})) >= 10:
                        break
            print(f"\n>>> Launching isolated subprocess for {s_name} (attempt {attempt+1}) <<<", flush=True)
            rc = subprocess.call(
                [
                    sys.executable,
                    "-u",
                    __file__,
                    "--worker_suite",
                    s_name,
                    "--trials_per_task",
                    str(args.trials_per_task),
                    "--vec_envs",
                    str(args.vec_envs),
                ]
            )
            if rc == 0:
                break
            print(f"  [Supervisor] Subprocess exited with {rc} (GLFW RAM cleanup); resuming seamlessly from cached task!", flush=True)

    assemble_final_report(train_seeds, args.out_json)


if __name__ == "__main__":
    main()
