#!/usr/bin/env python3
"""
Strictly Independent-Episode Statistical Aggregator for `run_decisive_audit_safe.py` caches.
Follows the exact pre-registered unit-of-analysis principle:
  - Each unique `(suite, task, init_state)` is counted ONCE (200 per suite, 600 unique initial states total).
  - For arms trained across 3 head seeds (`101, 202, 303`), the 3 seed outcomes on each unique initial state
    are averaged FIRST into a single per-episode score y_i in {0, 1/3, 2/3, 1} before computing paired
    differences, task-stratified bootstrap 95% CIs (10,000 resamples), and paired sign/Wilcoxon/t tests.
  - Never replicates deterministic `euler` or `seqguide` outcomes 3x!
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, wilcoxon, ttest_rel

SUITES = ["libero_spatial", "libero_goal", "libero_object"]
SEEDS = [101, 202, 303]
SEEDED_ARMS = [
    "out_ft_raw",
    "out_ft_guide",
    "eb2_lin_curv_only",
    "eb2_lin_coupled",
    "genie_mlp_curv_only",
    "genie_mlp_coupled",
]
ALL_ARMS = ["euler", "seqguide"] + SEEDED_ARMS


def load_suite_arrays(cache_path: Path, trials_per_task: int = 20):
    data = json.loads(cache_path.read_text())
    completed = sorted(int(k) for k in data["completed_tasks"].keys())
    acc = data["arms_acc"]
    n_tasks = len(completed)
    # Build [n_tasks, trials_per_task] arrays for success, d2, bd2
    out = {a: {} for a in ALL_ARMS}
    for field_src, field_dst in [("ep_outcomes", "success"), ("d2s", "d2"), ("bd2s", "bd2")]:
        for det_arm in ["euler", "seqguide"]:
            arr = np.asarray(acc[det_arm][field_src], dtype=float)
            assert len(arr) == n_tasks * trials_per_task, f"{cache_path}: expected {n_tasks*trials_per_task}, got {len(arr)}"
            out[det_arm][field_dst] = arr.reshape(n_tasks, trials_per_task)
        for s_arm in SEEDED_ARMS:
            seed_arrs = []
            for sd in SEEDS:
                arr = np.asarray(acc[f"s{sd}_{s_arm}"][field_src], dtype=float)
                assert len(arr) == n_tasks * trials_per_task
                seed_arrs.append(arr.reshape(n_tasks, trials_per_task))
            stack = np.stack(seed_arrs, axis=0)  # [3, n_tasks, trials_per_task]
            out[s_arm][field_dst] = stack.mean(axis=0)
            out[s_arm][f"{field_dst}_by_seed"] = stack
    return completed, out, data.get("alpha_auto", None)


def stratified_bootstrap_ci(diff_cells: list[np.ndarray], n_boot: int = 10000, seed: int = 2027):
    """diff_cells: list of 1D arrays (one per suite x task cell, length=trials_per_task)."""
    rng = np.random.default_rng(seed)
    mat = np.stack(diff_cells, axis=0)  # [n_cells, trials_per_task]
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, mat.shape[1], size=mat.shape)
        boot_means[b] = np.take_along_axis(mat, idx, axis=1).mean()
    return [float(x) for x in np.quantile(boot_means, [0.025, 0.975])]


def paired_independent_comparison(cells_a: list[np.ndarray], cells_b: list[np.ndarray]):
    diff_cells = [a - b for a, b in zip(cells_a, cells_b)]
    flat_d = np.concatenate(diff_cells, axis=0)
    wins = int((flat_d > 1e-9).sum())
    losses = int((flat_d < -1e-9).sum())
    ties = int((np.abs(flat_d) <= 1e-9).sum())
    ci95 = stratified_bootstrap_ci(diff_cells)
    p_sign = float(binomtest(wins, wins + losses).pvalue) if (wins + losses) > 0 else 1.0
    nonzero = flat_d[np.abs(flat_d) > 1e-9]
    p_wilcoxon = float(wilcoxon(nonzero).pvalue) if len(nonzero) > 0 else 1.0
    # Task-level paired t-test across the 30 tasks (treats task as cluster unit)
    task_means_a = np.array([c.mean() for c in cells_a])
    task_means_b = np.array([c.mean() for c in cells_b])
    p_task_t = float(ttest_rel(task_means_a, task_means_b).pvalue) if len(cells_a) > 1 else 1.0
    return {
        "n_unique_episodes": int(len(flat_d)),
        "n_tasks": int(len(cells_a)),
        "diff_pp": round(float(100.0 * flat_d.mean()), 3),
        "ci95_pp": [round(100.0 * ci95[0], 3), round(100.0 * ci95[1], 3)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_sign_two_sided": round(p_sign, 6),
        "p_wilcoxon_two_sided": round(p_wilcoxon, 6),
        "p_task_cluster_ttest": round(p_task_t, 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_json", default="results/decisive_frozen_audit_independent600.json")
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    suite_reports = {}
    pooled_cells = {a: [] for a in ALL_ARMS}
    total_unique = 0

    for s in SUITES:
        cpath = rdir / f"_cache_audit_{s}.json"
        if not cpath.exists():
            continue
        tasks, arrays, alpha_auto = load_suite_arrays(cpath)
        n_ep = len(tasks) * 20
        total_unique += n_ep
        s_rep = {
            "completed_tasks": len(tasks),
            "unique_episodes": n_ep,
            "alpha_auto": alpha_auto,
            "arms": {},
        }
        ref_d2 = float(arrays["euler"]["d2"].mean())
        ref_bd2 = float(arrays["euler"]["bd2"].mean())
        for a in ALL_ARMS:
            sr = float(100.0 * arrays[a]["success"].mean())
            d2 = float(arrays[a]["d2"].mean())
            bd2 = float(arrays[a]["bd2"].mean())
            entry = {
                "sr_pct": round(sr, 2),
                "d2": round(d2, 5),
                "d2_vs_euler_pct": round(100.0 * (d2 / ref_d2 - 1.0), 2),
                "bd2": round(bd2, 5),
                "bd2_vs_euler_pct": round(100.0 * (bd2 / ref_bd2 - 1.0), 2),
            }
            if "success_by_seed" in arrays[a]:
                seed_srs = [float(100.0 * arrays[a]["success_by_seed"][i].mean()) for i in range(len(SEEDS))]
                entry["seed_srs_pct"] = [round(x, 2) for x in seed_srs]
                entry["seed_std_pct"] = round(float(np.std(seed_srs, ddof=1)), 2)
            s_rep["arms"][a] = entry
            for t_idx in range(len(tasks)):
                pooled_cells[a].append(arrays[a]["success"][t_idx])
        suite_reports[s] = s_rep

    pooled_sr = {
        a: round(float(100.0 * np.concatenate(pooled_cells[a]).mean()), 2)
        for a in ALL_ARMS
    }

    comparisons = {
        "eb2_coupled_vs_seqguide": paired_independent_comparison(pooled_cells["eb2_lin_coupled"], pooled_cells["seqguide"]),
        "eb2_coupled_vs_euler": paired_independent_comparison(pooled_cells["eb2_lin_coupled"], pooled_cells["euler"]),
        "eb2_coupled_vs_out_ft_guide": paired_independent_comparison(pooled_cells["eb2_lin_coupled"], pooled_cells["out_ft_guide"]),
        "out_ft_guide_vs_seqguide": paired_independent_comparison(pooled_cells["out_ft_guide"], pooled_cells["seqguide"]),
        "out_ft_guide_vs_euler": paired_independent_comparison(pooled_cells["out_ft_guide"], pooled_cells["euler"]),
        "out_ft_raw_vs_euler": paired_independent_comparison(pooled_cells["out_ft_raw"], pooled_cells["euler"]),
        "eb2_curv_only_vs_euler": paired_independent_comparison(pooled_cells["eb2_lin_curv_only"], pooled_cells["euler"]),
        "genie_mlp_coupled_vs_out_ft_guide": paired_independent_comparison(pooled_cells["genie_mlp_coupled"], pooled_cells["out_ft_guide"]),
        "seqguide_vs_euler": paired_independent_comparison(pooled_cells["seqguide"], pooled_cells["euler"]),
    }

    # Synergy interaction: (EB2+G - EB2) - (SeqGuide - Euler)
    synergy_cells = [
        eg - e - sg + eu
        for eg, e, sg, eu in zip(
            pooled_cells["eb2_lin_coupled"],
            pooled_cells["eb2_lin_curv_only"],
            pooled_cells["seqguide"],
            pooled_cells["euler"],
        )
    ]
    synergy_ci = stratified_bootstrap_ci(synergy_cells)

    summary = {
        "unit_of_analysis": "unique_initial_state (3 training seeds averaged within each unique initial state first; zero replication of deterministic arms)",
        "total_unique_episodes": total_unique,
        "pooled_sr_pct": pooled_sr,
        "synergy_interaction_eb2_guide_pp": {
            "diff_pp": round(float(100.0 * np.concatenate(synergy_cells).mean()), 3),
            "ci95_pp": [round(100.0 * synergy_ci[0], 3), round(100.0 * synergy_ci[1], 3)],
        },
        "comparisons": comparisons,
        "suites": suite_reports,
    }

    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
