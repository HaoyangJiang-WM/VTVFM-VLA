#!/usr/bin/env python3
"""
Unified Independent-Episode Statistical Aggregator for the Complete Orthogonal Dissection:
  1. 1,500-State Paired LIBERO 450M SmolVLA Benchmark (`13 arms x 1,500 official init states = 19,500 episodes`):
     Combines the immutable 9,000-episode pre-registered table (`results/decisive/episodes/*.jsonl`,
     protocol `ef07d06ca09d22c0`) with the 10,500-episode paired extension (`results/decisive_ext/episodes/*.jsonl`),
     verifying 1-to-1 `(suite, task, init, head_seed, base_sha)` pairing across all 13 arms!
  2. 200-Episode Paired 14-DoF Bimanual Frozen SmolVLA Benchmark (`aloha_transfer_cube` + `aloha_insertion`,
     `100` unique seeded episodes/task x 8 arms = `1,600` episodes, 0 backbone drift).
  3. 400-Unique-Episode Paired 6B FastWAM Video WAM Benchmark (`4 LIBERO suites x 10 tasks x 10 official init states`
     x 7 arms = `2,800` episodes, 0 backbone drift).

Computes exact two-sided McNemar binomial p-values, paired Wilcoxon p-values, and 10,000-resample
task-stratified paired bootstrap 95% confidence intervals (seed = 2027) with ZERO baseline replication!
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_1samp, wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from decisive.protocol import PROTOCOL as P, head_seed_for, protocol_hash

ALL_LIBERO_ARMS = [
    "euler",
    "act_ema",
    "seqguide",
    "seqguide_smooth_only",
    "seqguide_anchor_only",
    "seqguide_no_exempt",
    "readout",
    "readout_guide",
    "eb2",
    "eb2_guide",
    "t1_eb2_guide",
    "t1_readout",
    "t1_readout_guide",
    "t1_hybrid",
    "t1_hybrid_guide",
    "lora_cfm_guide",
    "ofp_lora",
    "ofp_lora_guide",
    "c2x2_glb_1st_guide",
    "c2x2_glb_mid_guide",
    "c2x2_t1_1st_guide",
    "c2x2_t1_mid_guide",
    "c2x2_t1_hyb_guide",
    "euler_k8_mean",
    "ridge_lam00_guide",
    "ridge_lam05_guide",
    "ridge_lam10_guide",
    "ridge_lam15_guide",
    "ridge_lam20_guide",
    "tempconv_mid",
    "tempconv_mid_guide",
    "euler_nfe2",
    "euler_nfe10",
]


def stratified_bootstrap_ci(d: np.ndarray, n_boot: int = 10000, seed: int = 2027) -> list[float]:
    """Resamples episodes within each stratum along the last axis (`[..., n_eps]`), preserving arm pairing."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, d.shape[-1], d.shape)
        vals.append(float(np.mean(np.take_along_axis(d, idx, axis=-1))))
    return [float(x) for x in np.quantile(vals, [0.025, 0.975])]


def paired_binary_compare(y_a: np.ndarray, y_b: np.ndarray, suites: list[str] | None = None) -> dict:
    d = y_a - y_b
    wins = int((d > 0).sum())
    losses = int((d < 0).sum())
    p_mcnemar = float(binomtest(wins, wins + losses).pvalue) if (wins + losses) > 0 else 1.0
    out = {
        "n_unique": int(d.size),
        "diff_pp": round(100.0 * float(d.mean()), 3),
        "ci95_pp": [round(100.0 * x, 3) for x in stratified_bootstrap_ci(d)],
        "wins": wins,
        "losses": losses,
        "ties": int((d == 0).sum()),
        "p_mcnemar_two_sided": p_mcnemar,
    }
    if suites is not None and d.ndim == 3:
        out["per_suite_pp"] = {s: round(100.0 * float(d[i].mean()), 3) for i, s in enumerate(suites)}
        # Task-cluster paired t-test & Wilcoxon across all tasks (30 on LIBERO, 40 on FastWAM)
        task_diffs = 100.0 * d.mean(axis=2).reshape(-1)
        out["n_tasks"] = int(task_diffs.size)
        out["p_task_cluster_ttest"] = float(ttest_1samp(task_diffs, 0.0).pvalue)
        out["p_task_cluster_wilcoxon"] = float(wilcoxon(task_diffs).pvalue) if np.any(task_diffs != 0) else 1.0
        # Per-head-seed breakdown (rotating (task + init) % 3)
        n_tasks_per_s, n_inits = d.shape[1], d.shape[2]
        seed_grid = np.array([[(t + i) % 3 for i in range(n_inits)] for t in range(n_tasks_per_s)])
        out["per_head_seed_pp"] = {
            f"seed{s}": round(100.0 * float(d[:, seed_grid == s].mean()), 2) for s in range(3)
        }
    return out


def analyze_libero_1500(dec_dir: Path, ext_dir: Path) -> dict:
    assert protocol_hash() == "ef07d06ca09d22c0"
    table = {}
    for f in sorted((dec_dir / "episodes").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            assert r["protocol"] == "ef07d06ca09d22c0"
            k = (r["arm"], r["suite"], r["task"], r["init"])
            if k in table:
                raise ValueError(f"Duplicate key in decisive/: {k}")
            table[k] = r

    for sub in ("episodes", "episodes_baselines", "episodes_theory"):
        sub_dir = ext_dir / sub
        if not sub_dir.exists():
            continue
        for f in sorted(sub_dir.glob("*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if "base_protocol" in r:
                    assert r["base_protocol"] == "ef07d06ca09d22c0"
                k = (r["arm"], r["suite"], r["task"], r["init"])
                if k in table:
                    raise ValueError(f"Duplicate key {k}")
                # Verify exact base_sha and head_seed parity with pre-registered euler episode
                ref = table[("euler", r["suite"], r["task"], r["init"])]
                assert r["base_sha"] == ref["base_sha"], f"SHA mismatch on {k}"
                assert r["head_seed"] == ref["head_seed"] == head_seed_for(r["task"], r["init"])
                table[k] = r

    suites = list(P["suites"])
    present_arms = [
        a
        for a in ALL_LIBERO_ARMS
        if all((a, s, t, i) in table for s in suites for t in range(10) for i in range(50))
    ]

    def arr(field):
        return {
            a: np.array(
                [[[table[(a, s, t, i)][field] for i in range(50)] for t in range(10)] for s in suites],
                dtype=float,
            )
            for a in present_arms
        }

    y = arr("success")
    d2 = arr("d2")
    bd2 = arr("bd2")
    ref_d2 = d2["euler"].mean(axis=(1, 2))
    ref_bd2 = bd2["euler"].mean(axis=(1, 2))

    summary_arms = {}
    for a in present_arms:
        summary_arms[a] = {
            "pooled_sr_pct": round(100.0 * float(y[a].mean()), 2),
            "per_suite_sr_pct": {s: round(100.0 * float(y[a][i].mean()), 2) for i, s in enumerate(suites)},
            "d2_change_vs_euler_pct": {
                s: round(100.0 * float(d2[a][i].mean() / ref_d2[i] - 1.0), 1) for i, s in enumerate(suites)
            },
            "bd2_change_vs_euler_pct": {
                s: round(100.0 * float(bd2[a][i].mean() / ref_bd2[i] - 1.0), 1) for i, s in enumerate(suites)
            },
        }

    comparisons = {}
    pairs = [
        ("seqguide", "euler"),
        ("seqguide_smooth_only", "euler"),
        ("seqguide_anchor_only", "euler"),
        ("seqguide_no_exempt", "euler"),
        ("seqguide", "seqguide_smooth_only"),
        ("seqguide", "seqguide_anchor_only"),
        ("seqguide", "seqguide_no_exempt"),
        ("act_ema", "euler"),
        ("seqguide", "act_ema"),
        ("eb2_guide", "readout_guide"),
        ("eb2_guide", "seqguide"),
        ("t1_eb2_guide", "euler"),
        ("t1_eb2_guide", "seqguide"),
        ("t1_eb2_guide", "eb2_guide"),
        ("t1_readout_guide", "euler"),
        ("t1_readout_guide", "seqguide"),
        ("t1_readout_guide", "readout_guide"),
        ("t1_readout_guide", "eb2_guide"),
        ("t1_readout_guide", "t1_eb2_guide"),
        ("t1_hybrid_guide", "euler"),
        ("t1_hybrid_guide", "seqguide"),
        ("t1_hybrid_guide", "t1_readout_guide"),
        ("t1_hybrid_guide", "eb2_guide"),
        ("t1_hybrid_guide", "t1_eb2_guide"),
        ("lora_cfm_guide", "euler"),
        ("ofp_lora", "euler"),
        ("ofp_lora_guide", "euler"),
        ("ofp_lora_guide", "ofp_lora"),
        ("t1_hybrid_guide", "lora_cfm_guide"),
        ("t1_hybrid_guide", "ofp_lora"),
        ("t1_hybrid_guide", "ofp_lora_guide"),
        ("c2x2_glb_mid_guide", "c2x2_glb_1st_guide"),
        ("c2x2_t1_1st_guide", "c2x2_glb_1st_guide"),
        ("c2x2_t1_mid_guide", "c2x2_glb_mid_guide"),
        ("c2x2_t1_mid_guide", "c2x2_t1_1st_guide"),
        ("c2x2_t1_hyb_guide", "c2x2_t1_1st_guide"),
        ("c2x2_t1_hyb_guide", "c2x2_t1_mid_guide"),
        ("c2x2_t1_hyb_guide", "c2x2_glb_1st_guide"),
        ("c2x2_t1_hyb_guide", "c2x2_glb_mid_guide"),
        ("c2x2_t1_hyb_guide", "seqguide"),
        ("c2x2_t1_hyb_guide", "lora_cfm_guide"),
        ("c2x2_t1_hyb_guide", "ofp_lora"),
        ("c2x2_t1_hyb_guide", "ofp_lora_guide"),
        ("c2x2_t1_hyb_guide", "euler"),
        ("euler_nfe2", "euler"),
        ("euler_nfe10", "euler"),
        ("t1_hybrid_guide", "euler_nfe10"),
        ("t1_readout_guide", "euler_nfe10"),
        ("euler_k8_mean", "euler"),
        ("euler_k8_mean", "seqguide"),
        ("ridge_lam00_guide", "euler"),
        ("ridge_lam05_guide", "euler"),
        ("ridge_lam10_guide", "euler"),
        ("ridge_lam15_guide", "euler"),
        ("ridge_lam20_guide", "euler"),
        ("ridge_lam05_guide", "ridge_lam00_guide"),
        ("ridge_lam05_guide", "ridge_lam10_guide"),
        ("ridge_lam05_guide", "ridge_lam20_guide"),
        ("ridge_lam10_guide", "ridge_lam00_guide"),
        ("ridge_lam20_guide", "ridge_lam00_guide"),
        ("ridge_lam05_guide", "c2x2_t1_hyb_guide"),
        ("ridge_lam05_guide", "lora_cfm_guide"),
        ("tempconv_mid", "euler"),
        ("tempconv_mid_guide", "euler"),
        ("tempconv_mid_guide", "tempconv_mid"),
        ("tempconv_mid_guide", "c2x2_t1_mid_guide"),
        ("tempconv_mid_guide", "ridge_lam10_guide"),
        ("tempconv_mid_guide", "ridge_lam05_guide"),
        ("tempconv_mid_guide", "c2x2_t1_hyb_guide"),
    ]
    for a, b in pairs:
        if a in y and b in y:
            comparisons[f"{a}_vs_{b}"] = paired_binary_compare(y[a], y[b], suites=suites)

    return {
        "n_unique_states": 1500,
        "arms_complete": present_arms,
        "total_paired_episodes": 1500 * len(present_arms),
        "arms": summary_arms,
        "comparisons": comparisons,
    }


def analyze_aloha(ext_dir: Path) -> dict:
    aloha_dir = ext_dir / "episodes_aloha"
    if not aloha_dir.exists():
        return {}
    rows = [json.loads(x) for f in sorted(aloha_dir.glob("*.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    th_aloha_dir = ext_dir / "episodes_theory_aloha"
    if th_aloha_dir.exists():
        rows.extend([json.loads(x) for f in sorted(th_aloha_dir.glob("*.jsonl")) for x in f.read_text().splitlines() if x.strip()])
    suites = ["aloha_transfer_cube", "aloha_insertion"]
    base_arms = ["euler", "act_ema", "seqguide", "t1_readout_guide", "t1_hybrid_guide", "eb2_guide", "euler_nfe2", "euler_nfe10"]
    all_cand_arms = base_arms + ["euler_k8_mean"]
    table = {}
    for r in rows:
        k = (r["arm"], r["suite"], r["ep"])
        if k in table:
            raise ValueError(f"Duplicate ALOHA episode key: {k}")
        table[k] = r

    out = {"suites": {}, "pooled": {}}
    present_suites = []
    for s in suites:
        n_eps = max([r["ep"] + 1 for r in rows if r["suite"] == s], default=0)
        arms = [a for a in all_cand_arms if n_eps > 0 and all((a, s, e) in table for e in range(n_eps))]
        if n_eps == 0 or not all(a in arms for a in base_arms):
            continue
        present_suites.append((s, n_eps))
        y = {a: np.array([table[(a, s, e)]["success"] for e in range(n_eps)], dtype=float) for a in arms}
        rew = {a: np.array([table[(a, s, e)]["max_reward"] for e in range(n_eps)], dtype=float) for a in arms}
        d2 = {a: np.array([table[(a, s, e)]["d2"] for e in range(n_eps)], dtype=float) for a in arms}
        bd2 = {a: np.array([table[(a, s, e)]["bd2"] for e in range(n_eps)], dtype=float) for a in arms}
        ref_d2 = float(d2["euler"].mean())
        ref_bd2 = float(bd2["euler"].mean())
        out["suites"][s] = {
            "n_unique": n_eps,
            "arms": {
                a: {
                    "sr_pct": round(100.0 * float(y[a].mean()), 2),
                    "mean_max_reward": round(float(rew[a].mean()), 3),
                    "peg_contact_pct_r_ge_2": round(100.0 * float((rew[a] >= 2.0).mean()), 2),
                    "d2_change_vs_euler_pct": round(100.0 * float(d2[a].mean() / max(ref_d2, 1e-12) - 1.0), 1),
                    "bd2_change_vs_euler_pct": round(100.0 * float(bd2[a].mean() / max(ref_bd2, 1e-12) - 1.0), 1),
                }
                for a in arms
            },
            "comparisons": {
                "seqguide_vs_euler": paired_binary_compare(y["seqguide"], y["euler"]),
                "seqguide_vs_act_ema": paired_binary_compare(y["seqguide"], y["act_ema"]),
                "t1_readout_guide_vs_euler": paired_binary_compare(y["t1_readout_guide"], y["euler"]),
                "t1_hybrid_guide_vs_euler": paired_binary_compare(y["t1_hybrid_guide"], y["euler"]),
                "t1_hybrid_guide_vs_seqguide": paired_binary_compare(y["t1_hybrid_guide"], y["seqguide"]),
                "t1_hybrid_guide_vs_t1_readout_guide": paired_binary_compare(y["t1_hybrid_guide"], y["t1_readout_guide"]),
                "t1_hybrid_guide_vs_eb2_guide": paired_binary_compare(y["t1_hybrid_guide"], y["eb2_guide"]),
                **({"euler_k8_mean_vs_euler": paired_binary_compare(y["euler_k8_mean"], y["euler"]),
                    "euler_k8_mean_vs_seqguide": paired_binary_compare(y["euler_k8_mean"], y["seqguide"])} if "euler_k8_mean" in y else {}),
            },
        }
    if len(present_suites) == 2 and present_suites[0][1] == present_suites[1][1]:
        n_eps = present_suites[0][1]
        pool_arms = [a for a in all_cand_arms if all((a, s, e) in table for s, _ in present_suites for e in range(n_eps))]
        y_pool = {a: np.array([[table[(a, s, e)]["success"] for e in range(n_eps)] for s, _ in present_suites], dtype=float) for a in pool_arms}
        out["pooled"] = {
            "n_unique": 2 * n_eps,
            "sr_pct": {a: round(100.0 * float(y_pool[a].mean()), 2) for a in pool_arms},
            "comparisons": {
                "seqguide_vs_euler": paired_binary_compare(y_pool["seqguide"], y_pool["euler"]),
                "seqguide_vs_act_ema": paired_binary_compare(y_pool["seqguide"], y_pool["act_ema"]),
                "t1_readout_guide_vs_euler": paired_binary_compare(y_pool["t1_readout_guide"], y_pool["euler"]),
                "t1_hybrid_guide_vs_euler": paired_binary_compare(y_pool["t1_hybrid_guide"], y_pool["euler"]),
                "t1_hybrid_guide_vs_seqguide": paired_binary_compare(y_pool["t1_hybrid_guide"], y_pool["seqguide"]),
                "t1_hybrid_guide_vs_t1_readout_guide": paired_binary_compare(y_pool["t1_hybrid_guide"], y_pool["t1_readout_guide"]),
                "t1_hybrid_guide_vs_eb2_guide": paired_binary_compare(y_pool["t1_hybrid_guide"], y_pool["eb2_guide"]),
                **({"euler_k8_mean_vs_euler": paired_binary_compare(y_pool["euler_k8_mean"], y_pool["euler"]),
                    "euler_k8_mean_vs_seqguide": paired_binary_compare(y_pool["euler_k8_mean"], y_pool["seqguide"])} if "euler_k8_mean" in y_pool else {}),
            },
        }
    return out


def analyze_fastwam(ext_dir: Path, n_init: int = 10) -> dict:
    wam_dir = ext_dir / "episodes_fastwam"
    if not wam_dir.exists():
        return {}
    rows = [json.loads(x) for f in sorted(wam_dir.glob("*.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    th_wam_dir = ext_dir / "episodes_theory_fastwam"
    if th_wam_dir.exists():
        rows.extend([json.loads(x) for f in sorted(th_wam_dir.glob("*.jsonl")) for x in f.read_text().splitlines() if x.strip()])
    suites = ["libero_spatial", "libero_goal", "libero_object", "libero_10"]
    arms = ["euler", "euler_k8_mean", "act_ema", "seqguide", "t1_readout_guide", "t1_hybrid_guide", "eb2_guide", "euler_nfe2"]
    table = {}
    for r in rows:
        k = (r["arm"], r["suite"], r["task"], r["init"])
        if k in table:
            raise ValueError(f"Duplicate FastWAM episode key: {k}")
        table[k] = r

    present_arms = [
        a for a in arms if all((a, s, t, i) in table for s in suites for t in range(10) for i in range(n_init))
    ]
    if not present_arms:
        return {"episodes_found": len(table)}

    y = {
        a: np.array([[[table[(a, s, t, i)]["success"] for i in range(n_init)] for t in range(10)] for s in suites], dtype=float)
        for a in present_arms
    }
    d2 = {
        a: np.array([[[table[(a, s, t, i)]["d2"] for i in range(n_init)] for t in range(10)] for s in suites], dtype=float)
        for a in present_arms
    }
    bd2 = {
        a: np.array([[[table[(a, s, t, i)]["bd2"] for i in range(n_init)] for t in range(10)] for s in suites], dtype=float)
        for a in present_arms
    }
    ref_d2 = d2["euler"].mean(axis=(1, 2))
    ref_bd2 = bd2["euler"].mean(axis=(1, 2))

    summary = {}
    for a in present_arms:
        summary[a] = {
            "pooled_sr_pct": round(100.0 * float(y[a].mean()), 2),
            "per_suite_sr_pct": {s: round(100.0 * float(y[a][i].mean()), 2) for i, s in enumerate(suites)},
            "d2_change_vs_euler_pct": {
                s: round(100.0 * float(d2[a][i].mean() / max(ref_d2[i], 1e-12) - 1.0), 1) for i, s in enumerate(suites)
            },
            "bd2_change_vs_euler_pct": {
                s: round(100.0 * float(bd2[a][i].mean() / max(ref_bd2[i], 1e-12) - 1.0), 1) for i, s in enumerate(suites)
            },
        }

    comparisons = {}
    for a, b in [
        ("seqguide", "euler"),
        ("act_ema", "euler"),
        ("seqguide", "act_ema"),
        ("t1_readout_guide", "euler"),
        ("t1_readout_guide", "seqguide"),
        ("t1_hybrid_guide", "euler"),
        ("t1_hybrid_guide", "seqguide"),
        ("t1_hybrid_guide", "t1_readout_guide"),
        ("t1_hybrid_guide", "eb2_guide"),
        ("eb2_guide", "euler"),
        ("eb2_guide", "seqguide"),
        ("eb2_guide", "t1_readout_guide"),
        ("euler_nfe2", "euler"),
        ("euler_k8_mean", "euler"),
        ("euler_k8_mean", "seqguide"),
    ]:
        if a in y and b in y:
            comparisons[f"{a}_vs_{b}"] = paired_binary_compare(y[a], y[b], suites=suites)

    return {
        "n_unique_states": 4 * 10 * n_init,
        "arms_complete": present_arms,
        "total_paired_episodes": 4 * 10 * n_init * len(present_arms),
        "arms": summary,
        "comparisons": comparisons,
    }


def analyze_same_cluster_a40(dec_dir: Path, ext_dir: Path) -> dict:
    """
    100% Homogeneous Hardware-EGL (`gulf` NVIDIA A40) Paired Analysis across all 1,500 LIBERO states:
    Replaces ONLY the two local Windows-WGL shards (`libero_{spatial,goal}_5of6.jsonl`) with their
    hardware-EGL `gulf` A40 evaluations stored in `results/decisive_ext/same_cluster_decisive/episodes/`,
    without modifying a single byte of `results/decisive/`!
    """
    sc_dir = ext_dir / "same_cluster_decisive" / "episodes"
    if not sc_dir.exists():
        return {}
    sc_files = {f.name: f for f in sc_dir.glob("*.jsonl")}
    if not {"libero_spatial_5of6.jsonl", "libero_goal_5of6.jsonl"}.issubset(sc_files.keys()):
        return {"shards_present": sorted(sc_files.keys())}

    table = {}
    for f in sorted((dec_dir / "episodes").glob("*.jsonl")):
        use_f = sc_files.get(f.name, f)
        for line in use_f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["arm"], r["suite"], r["task"], r["init"])
            if k in table:
                raise ValueError(f"Duplicate key in same_cluster decisive: {k}")
            table[k] = r

    for sub in ("episodes", "episodes_baselines", "episodes_theory"):
        sub_dir = ext_dir / sub
        if not sub_dir.exists():
            continue
        for f in sorted(sub_dir.glob("*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                k = (r["arm"], r["suite"], r["task"], r["init"])
                if k in table:
                    raise ValueError(f"Duplicate key in same_cluster ext: {k}")
                table[k] = r

    suites = list(P["suites"])
    present_arms = [
        a
        for a in ALL_LIBERO_ARMS
        if all((a, s, t, i) in table for s in suites for t in range(10) for i in range(50))
    ]
    y = {
        a: np.array(
            [[[table[(a, s, t, i)]["success"] for i in range(50)] for t in range(10)] for s in suites],
            dtype=float,
        )
        for a in present_arms
    }
    d2 = {
        a: np.array(
            [[[table[(a, s, t, i)]["d2"] for i in range(50)] for t in range(10)] for s in suites],
            dtype=float,
        )
        for a in present_arms
    }
    ref_d2 = d2["euler"].mean(axis=(1, 2))
    summary_arms = {
        a: {
            "pooled_sr_pct": round(100.0 * float(y[a].mean()), 2),
            "per_suite_sr_pct": {s: round(100.0 * float(y[a][i].mean()), 2) for i, s in enumerate(suites)},
            "d2_change_vs_euler_pct": {
                s: round(100.0 * float(d2[a][i].mean() / ref_d2[i] - 1.0), 1) for i, s in enumerate(suites)
            },
        }
        for a in present_arms
    }
    return {
        "n_unique_states": 1500,
        "hardware": "100% homogeneous gulf NVIDIA A40 (MUJOCO_GL=egl)",
        "arms_complete": present_arms,
        "total_paired_episodes": 1500 * len(present_arms),
        "pooled_sr_pct": {a: round(100.0 * float(y[a].mean()), 2) for a in present_arms},
        "arms": summary_arms,
        "comparisons": {
            f"{a}_vs_{b}": paired_binary_compare(y[a], y[b], suites=suites)
            for a, b in [
                ("seqguide", "euler"),
                ("seqguide_anchor_only", "euler"),
                ("act_ema", "euler"),
                ("readout_guide", "euler"),
                ("eb2_guide", "euler"),
                ("eb2_guide", "readout_guide"),
                ("t1_readout_guide", "euler"),
                ("t1_eb2_guide", "euler"),
                ("t1_hybrid_guide", "euler"),
                ("t1_hybrid_guide", "seqguide"),
                ("t1_hybrid_guide", "eb2_guide"),
                ("t1_hybrid_guide", "t1_readout_guide"),
                ("t1_hybrid_guide", "t1_eb2_guide"),
                ("lora_cfm_guide", "euler"),
                ("ofp_lora", "euler"),
                ("ofp_lora_guide", "euler"),
                ("ofp_lora_guide", "ofp_lora"),
                ("t1_hybrid_guide", "lora_cfm_guide"),
                ("t1_hybrid_guide", "ofp_lora"),
                ("t1_hybrid_guide", "ofp_lora_guide"),
                ("c2x2_glb_mid_guide", "c2x2_glb_1st_guide"),
                ("c2x2_t1_1st_guide", "c2x2_glb_1st_guide"),
                ("c2x2_t1_mid_guide", "c2x2_glb_mid_guide"),
                ("c2x2_t1_mid_guide", "c2x2_t1_1st_guide"),
                ("c2x2_t1_hyb_guide", "c2x2_t1_1st_guide"),
                ("c2x2_t1_hyb_guide", "c2x2_t1_mid_guide"),
                ("c2x2_t1_hyb_guide", "c2x2_glb_1st_guide"),
                ("c2x2_t1_hyb_guide", "c2x2_glb_mid_guide"),
                ("c2x2_t1_hyb_guide", "seqguide"),
                ("c2x2_t1_hyb_guide", "lora_cfm_guide"),
                ("c2x2_t1_hyb_guide", "ofp_lora"),
                ("c2x2_t1_hyb_guide", "ofp_lora_guide"),
                ("c2x2_t1_hyb_guide", "euler"),
                ("euler_nfe10", "euler"),
                ("euler_k8_mean", "euler"),
                ("euler_k8_mean", "seqguide"),
                ("ridge_lam00_guide", "euler"),
                ("ridge_lam05_guide", "euler"),
                ("ridge_lam10_guide", "euler"),
                ("ridge_lam15_guide", "euler"),
                ("ridge_lam20_guide", "euler"),
                ("ridge_lam05_guide", "ridge_lam00_guide"),
                ("ridge_lam05_guide", "ridge_lam10_guide"),
                ("ridge_lam05_guide", "ridge_lam20_guide"),
                ("ridge_lam10_guide", "ridge_lam00_guide"),
                ("ridge_lam20_guide", "ridge_lam00_guide"),
                ("ridge_lam05_guide", "c2x2_t1_hyb_guide"),
                ("ridge_lam05_guide", "lora_cfm_guide"),
                ("tempconv_mid", "euler"),
                ("tempconv_mid_guide", "euler"),
                ("tempconv_mid_guide", "tempconv_mid"),
                ("tempconv_mid_guide", "c2x2_t1_mid_guide"),
                ("tempconv_mid_guide", "ridge_lam10_guide"),
                ("tempconv_mid_guide", "ridge_lam05_guide"),
                ("tempconv_mid_guide", "c2x2_t1_hyb_guide"),
            ]
            if a in y and b in y
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisive", default=str(REPO / "results" / "decisive"))
    ap.add_argument("--ext", default=str(REPO / "results" / "decisive_ext"))
    ap.add_argument("--out", default=str(REPO / "results" / "decisive_ext" / "unified_report.json"))
    a = ap.parse_args()

    report = {
        "libero_1500_smolvla": analyze_libero_1500(Path(a.decisive), Path(a.ext)),
        "libero_1500_same_cluster_a40": analyze_same_cluster_a40(Path(a.decisive), Path(a.ext)),
        "aloha_14dof_smolvla": analyze_aloha(Path(a.ext)),
        "fastwam_6b_libero400": analyze_fastwam(Path(a.ext)),
    }
    text = json.dumps(report, indent=2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
