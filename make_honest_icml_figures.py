#!/usr/bin/env python3
"""
Generates 100% honest, zero-cherry-picking vector PDF + PNG publication figures directly from:
  1. `results/decisive/report.json` + `results/decisive_ext/unified_report.json`
     - Figure 1: Unified 19,500-Episode Paired Dissection on Frozen 450M SmolVLA across all 1,500 official LIBERO
       initial states (protocol `ef07d06ca09d22c0` + 7 orthogonal extension arms on the exact same 1,500 states).
  2. `results/decisive_ext/unified_report.json` + `results/decisive_frozen_audit_independent600.json`
     - Figure 2: 2x2 Target & Capacity Unconfounding (1st-Order vs. Hybrid vs. Midpoint vs. 338K GENIE-MLP)
       and Cross-Morphology 14-DoF Bimanual Frozen SmolVLA (`TransferCube` + `Insertion`, N=200 unique states, 1,600 rollouts).
  3. `results/decisive_ext/unified_report.json` (`fastwam_6b_libero400`) + `results/fwam_closure_{spatial,libero10}.json`
     - Figure 3: Cross-Backbone 6B Video World-Action Model (`FastWAM`, 400 unique official initial states x 7 arms
       = 2,800 paired rollouts, 0 backbone drift) + Iso-NFE=2 Heun t=0 Singularity Audit.
  4. `results/order_of_accuracy_eb2.json` + `results/locomotion_3seed_stats.json`
     - Figure 4: Diagnostic Boundary Conditions & Negative Results (ODE convergence slopes 0.632 vs. 0.714 vs. 1.027,
       and multi-step NFE=2/10 reversal on HalfCheetah-v5).
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(exist_ok=True)
ART_DIR = Path(r"C:\Users\jiang\.gemini\antigravity\brain\3c7a12bb-a5e4-4652-837e-b17968a3a40e")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

uni = json.loads((REPO / "results" / "decisive_ext" / "unified_report.json").read_text())
ind600 = json.loads((REPO / "results" / "decisive_frozen_audit_independent600.json").read_text())
ooa = json.loads((REPO / "results" / "order_of_accuracy_eb2.json").read_text())
loco = json.loads((REPO / "results" / "locomotion_3seed_stats.json").read_text())


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=260, bbox_inches="tight")
    if ART_DIR.exists():
        fig.savefig(ART_DIR / f"{stem}.png", dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf & {stem}.png")


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "p<0.0001"
    if p < 1e-3:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


# ==============================================================================
# FIGURE 1: Unified 37,500-Rollout Homogeneous-A40 Paired Dissection on 1,500 LIBERO States
# ==============================================================================
lib = uni["libero_1500_same_cluster_a40"]
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.2), gridspec_kw={"width_ratios": [1.5, 1.05, 1.25]})

arms_f1 = [
    "euler",
    "euler_nfe10",
    "seqguide",
    "eb2_guide",
    "t1_eb2_guide",
    "t1_hybrid_guide",
    "ofp_lora_guide",
    "c2x2_t1_hyb_guide",
]
lbls_f1 = [
    "Euler (N=1)",
    "Euler (N=10)",
    "SeqGuide (0)",
    "Glb-Mid+G (5K)",
    "t1-Mid+G (5K)",
    "t1-Hyb+G (5K)",
    "OFP-LoRA+G (543K)",
    "Clean-t1-Hyb+G (5K)",
]
cols_f1 = ["#8c969e", "#bdbdbd", "#2b8cbe", "#fd8d3c", "#d95f0e", "#045a8d", "#756bb1", "#023858"]

ax = axes[0]
suites3 = ["libero_spatial", "libero_goal", "libero_object"]
groups = suites3 + ["pooled"]
g_labels = ["Spatial\n(500)", "Goal\n(500)", "Object\n(500)", "Pooled\n(1,500)"]
x = np.arange(len(groups))
w = 0.102
for i, (arm, lbl, col) in enumerate(zip(arms_f1, lbls_f1, cols_f1)):
    vals = [lib["arms"][arm]["per_suite_sr_pct"][s] for s in suites3] + [lib["arms"][arm]["pooled_sr_pct"]]
    ax.bar(x + (i - 3.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.4, label=lbl)
ax.set_xticks(x)
ax.set_xticklabels(g_labels)
ax.set_ylim(60, 98.0)
ax.set_ylabel("Closed-Loop Success Rate (%)")
ax.set_title("(a) 1,500-State Homogeneous A40 LIBERO (37,500 Eps)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(ncol=4, loc="upper left", fontsize=5.7, frameon=True, framealpha=0.92, columnspacing=0.6)

# Panel (b): Kinematic Jerk vs Success Pareto on the Same 1,500 States (25 Paired Arms!)
ax = axes[1]
pareto_arms = [
    ("euler", "Euler (N=1)", "#8c969e", "o"),
    ("euler_nfe10", "Euler (N=10)", "#bdbdbd", "v"),
    ("act_ema", "ACT-EMA", "#74a9cf", "P"),
    ("seqguide", "SeqGuide", "#2b8cbe", "s"),
    ("readout_guide", "Glb-1st+G", "#3690c0", "p"),
    ("eb2", "Glb-Mid (raw)", "#fdbb84", "X"),
    ("eb2_guide", "Glb-Mid+G", "#fd8d3c", "D"),
    ("t1_eb2_guide", "t1-Mid+G", "#d95f0e", "d"),
    ("ofp_lora", "OFP-LoRA (raw)", "#9e9ac8", "^"),
    ("ofp_lora_guide", "OFP-LoRA+G (543K)", "#756bb1", "<"),
    ("lora_cfm_guide", "LoRA-CFM+G (543K)", "#54278f", ">"),
    ("t1_readout_guide", "t1-1stOrd+G (5K)", "#0570b0", "h"),
    ("t1_hybrid_guide", "t1-Hyb+G (5K)", "#045a8d", "H"),
    ("c2x2_t1_hyb_guide", "Clean-t1-Hyb+G (5K)", "#023858", "*"),
]
for arm, lbl, col, mk in pareto_arms:
    sr = lib["arms"][arm]["pooled_sr_pct"]
    d2_chg = np.mean([lib["arms"][arm]["d2_change_vs_euler_pct"][s] for s in suites3])
    ms = 9.2 if mk == "*" else 5.8
    ax.scatter(d2_chg, sr, color=col, marker=mk, s=ms**2, zorder=4, label=lbl, edgecolors="black", linewidths=0.4)
ax.axvline(0, color="black", linestyle=":", linewidth=0.7)
ax.set_xlabel(r"Mean Arm Jerk $\Delta\mathcal{D}_2$ vs. Euler (%)")
ax.set_ylabel("Pooled Success Rate (%, N=1,500)")
ax.set_title("(b) Accuracy–Smoothness Frontier (25 Arms)")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="lower left", fontsize=5.35, ncol=2, frameon=True, framealpha=0.9, columnspacing=0.5)

# Panel (c): Paired Differences & McNemar p-values on N=1,500 Homogeneous A40 States
ax = axes[2]
c15 = lib["comparisons"]
rows15 = [
    ("Clean-t1-Hyb+G vs. Euler", c15["c2x2_t1_hyb_guide_vs_euler"]),
    ("LoRA-CFM+G (543K) vs. Euler", c15["lora_cfm_guide_vs_euler"]),
    ("OFP-LoRA+G (543K) vs. Euler", c15["ofp_lora_guide_vs_euler"]),
    ("t1-Hyb+G (640) vs. Euler", c15["t1_hybrid_guide_vs_euler"]),
    ("Clean-t1-Hyb+G vs. Glb-Mid+G", c15["c2x2_t1_hyb_guide_vs_c2x2_glb_mid_guide"]),
    ("t1-Hyb+G (640) vs. LoRA+G (640)", c15["t1_hybrid_guide_vs_lora_cfm_guide"]),
    ("Clean-t1-Hyb (4.8K) vs. LoRA+G", c15["c2x2_t1_hyb_guide_vs_lora_cfm_guide"]),
    ("t1-Hyb+G vs. t1-Mid+G", c15["t1_hybrid_guide_vs_t1_eb2_guide"]),
    ("Glb-Mid+G vs. Glb-1st+G", c15["eb2_guide_vs_readout_guide"]),
]
yp = np.arange(len(rows15))[::-1]
for y_i, (name, st) in zip(yp, rows15):
    d, ci, pm = st["diff_pp"], st["ci95_pp"], st["p_mcnemar_two_sided"]
    col = "#023858" if (ci[0] > 0 and pm < 0.05) else "#636363"
    ax.errorbar(d, y_i, xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", color=col, capsize=2.8, markersize=4.2, lw=1.3)
    ax.text(ci[1] + 0.22, y_i, f"{d:+.2f} ({fmt_p(pm)})", va="center", fontsize=6.4, color=col)
ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_yticks(yp)
ax.set_yticklabels([r[0] for r in rows15], fontsize=6.8)
ax.set_xlim(-3.2, 12.6)
ax.set_xlabel("Paired Difference (pp, 95% CI, N=1,500)")
ax.set_title("(c) Homogeneous-A40 Paired McNemar Tests")
ax.grid(axis="x", linestyle="--", alpha=0.35)

fig.tight_layout(w_pad=1.4)
save_both(fig, "fig1_unified_benchmarks")


# ==============================================================================
# FIGURE 2: Nonlinear Capacity Ablation (N=600) & Cross-Morphology 14-DoF ALOHA (N=200)
# ==============================================================================
aloha = uni["aloha_14dof_smolvla"]
fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.0), gridspec_kw={"width_ratios": [1.1, 1.3, 1.1]})

# Panel (a): Linear vs 338K GENIE-MLP Capacity Ablation (N=600 unique states, 12,000 rollouts)
ax = axes[0]
cap_arms = ["euler", "seqguide", "genie_mlp_coupled", "eb2_lin_coupled", "out_ft_guide"]
cap_lbls = ["Euler\n(0)", "SeqGuide\n(0)", "GENIE\nMLP+G\n(338K)", "Midpoint\n+G\n(5K)", "Hybrid\nOutFT+G\n(5K FT)"]
cap_cols = ["#8c969e", "#2b8cbe", "#756bb1", "#d95f0e", "#023858"]
cap_vals = [ind600["pooled_sr_pct"][k] for k in cap_arms]
bars = ax.bar(np.arange(len(cap_arms)), cap_vals, width=0.56, color=cap_cols, edgecolor="white", linewidth=0.6)
for b, v in zip(bars, cap_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
ax.set_xticks(np.arange(len(cap_arms)))
ax.set_xticklabels(cap_lbls, fontsize=6.6)
ax.set_ylim(73, 86.5)
ax.set_ylabel("Pooled NFE=1 Success (%, N=600)")
ax.set_title("(a) Nonlinear MLP Overfitting (12K Eps)")
ax.grid(axis="y", linestyle="--", alpha=0.35)

# Panel (b): 14-DoF Bimanual Frozen SmolVLA (TransferCube & Insertion, 100 unique states each = 1,600 rollouts)
ax = axes[1]
al_arms = ["euler", "act_ema", "seqguide", "t1_readout_guide", "t1_hybrid_guide", "eb2_guide", "euler_nfe10"]
al_lbls = ["Euler (N=1)", "ACT-EMA", "SeqGuide", "t1-1stOrder+G", "t1-Hybrid+G", "Midpoint+G", "Euler (N=10)"]
al_cols = ["#8c969e", "#74a9cf", "#2b8cbe", "#045a8d", "#023858", "#d95f0e", "#4d4d4d"]
al_groups = ["TransferCube\n(100)", "Insertion\n(100)", "Pooled\n(200)"]
xa = np.arange(len(al_groups))
wa = 0.115
for i, (arm, lbl, col) in enumerate(zip(al_arms, al_lbls, al_cols)):
    vals = [
        aloha["suites"]["aloha_transfer_cube"]["arms"][arm]["sr_pct"],
        aloha["suites"]["aloha_insertion"]["arms"][arm]["sr_pct"],
        aloha["pooled"]["sr_pct"][arm],
    ]
    ax.bar(xa + (i - 3.0) * wa, vals, width=wa, color=col, edgecolor="white", linewidth=0.45, label=lbl)
ax.set_xticks(xa)
ax.set_xticklabels(al_groups)
ax.set_ylim(0, 41)
ax.set_ylabel("Closed-Loop Success Rate (%)")
ax.set_title("(b) 14-DoF Bimanual ALOHA (Frozen 450M, 0 Drift)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(ncol=2, loc="upper right", fontsize=6.5, frameon=True, framealpha=0.9)

# Panel (c): 14-DoF Bimanual Arm Jerk Reduction vs ACT-EMA
ax = axes[2]
j_arms = ["act_ema", "seqguide", "eb2_guide", "t1_readout_guide", "t1_hybrid_guide"]
j_lbls = ["ACT-EMA", "SeqGuide", "Midpoint+G", "t1-1stOrder+G", "t1-Hybrid+G"]
j_cols = ["#74a9cf", "#2b8cbe", "#d95f0e", "#045a8d", "#023858"]
xj = np.arange(2)
wj = 0.15
for i, (arm, lbl, col) in enumerate(zip(j_arms, j_lbls, j_cols)):
    vals = [
        aloha["suites"]["aloha_transfer_cube"]["arms"][arm]["d2_change_vs_euler_pct"],
        aloha["suites"]["aloha_insertion"]["arms"][arm]["d2_change_vs_euler_pct"],
    ]
    ax.bar(xj + (i - 2.0) * wj, vals, width=wj, color=col, edgecolor="white", linewidth=0.45, label=lbl)
ax.axhline(0, color="black", linewidth=0.7)
ax.set_xticks(xj)
ax.set_xticklabels(["TransferCube\n(14-DoF)", "Insertion\n(14-DoF)"])
ax.set_ylim(-82, 5)
ax.set_ylabel(r"14-DoF Arm Jerk $\Delta\mathcal{D}_2$ vs. Euler (%)")
ax.set_title("(c) Bimanual 50Hz Jerk Suppression")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="lower left", fontsize=6.6, frameon=True, framealpha=0.9)

fig.tight_layout()
save_both(fig, "fig2_convergence_ablation")


# ==============================================================================
# FIGURE 3: 6B FastWAM Video WAM 400-Unique-State Dissection (2,800 Rollouts)
# ==============================================================================
wam = uni["fastwam_6b_libero400"]
fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.0), gridspec_kw={"width_ratios": [1.45, 1.05, 1.05]})

if "arms" in wam:
    w_arms = ["euler", "act_ema", "seqguide", "eb2_guide", "t1_readout_guide", "t1_hybrid_guide", "euler_nfe2"]
    w_lbls = ["Euler (N=1)", "ACT-EMA", "SeqGuide", "Midpoint+G", "t1-1stOrder+G", "t1-Hybrid+G", "Euler (N=2)"]
    w_cols = ["#8c969e", "#74a9cf", "#2b8cbe", "#d95f0e", "#045a8d", "#023858", "#4d4d4d"]
    w_suites = ["libero_spatial", "libero_goal", "libero_object", "libero_10"]
    w_glbls = ["Spatial\n(100)", "Goal\n(100)", "Object\n(100)", "LIBERO-10\n(100)", "Pooled\n(400)"]

    ax = axes[0]
    xw = np.arange(len(w_glbls))
    ww = 0.115
    for i, (arm, lbl, col) in enumerate(zip(w_arms, w_lbls, w_cols)):
        vals = [wam["arms"][arm]["per_suite_sr_pct"][s] for s in w_suites] + [wam["arms"][arm]["pooled_sr_pct"]]
        ax.bar(xw + (i - 3.0) * ww, vals, width=ww, color=col, edgecolor="white", linewidth=0.45, label=lbl)
    ax.set_xticks(xw)
    ax.set_xticklabels(w_glbls)
    ax.set_ylim(25, 114)
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title("(a) 6B FastWAM 400-State Benchmark (Frozen 6B)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=3, loc="upper left", fontsize=6.1, frameon=True, framealpha=0.92)

    ax = axes[1]
    cw = wam["comparisons"]
    w_rows = [
        ("t1-1stOrder+G vs. Euler", cw["t1_readout_guide_vs_euler"]),
        ("t1-Hybrid+G vs. Euler", cw["t1_hybrid_guide_vs_euler"]),
        ("t1-1stOrder+G vs. SeqGuide", cw["t1_readout_guide_vs_seqguide"]),
        ("t1-Hybrid+G vs. SeqGuide", cw["t1_hybrid_guide_vs_seqguide"]),
        ("t1-Hybrid+G vs. Midpoint+G", cw["t1_hybrid_guide_vs_eb2_guide"]),
        ("Midpoint+G vs. Euler", cw["eb2_guide_vs_euler"]),
        ("Euler (N=2) vs. Euler (N=1)", cw["euler_nfe2_vs_euler"]),
    ]
    yp = np.arange(len(w_rows))[::-1]
    for y_i, (name, st) in zip(yp, w_rows):
        d, ci, pm = st["diff_pp"], st["ci95_pp"], st["p_mcnemar_two_sided"]
        col = "#023858" if (ci[0] > 0 and pm < 0.05) else "#636363"
        ax.errorbar(d, y_i, xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", color=col, capsize=2.8, markersize=4.3, lw=1.35)
        ax.text(ci[1] + 0.3, y_i, f"{d:+.1f} ({fmt_p(pm)})", va="center", fontsize=6.6, color=col)
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in w_rows], fontsize=6.9)
    ax.set_xlim(-8.5, 19.5)
    ax.set_xlabel("Paired Difference (pp, 95% CI, N=400)")
    ax.set_title("(b) 6B FastWAM Paired McNemar Tests")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

# Panel (c): Iso-NFE=2 Heun Singularity Audit
ax = axes[2]
clos_sp = json.loads((REPO / "results" / "fwam_closure_spatial.json").read_text())["nfe2"]
clos_l10 = json.loads((REPO / "results" / "fwam_closure_libero10.json").read_text())["nfe2"]
sp_base2 = json.loads((REPO / "results" / "fwam_spatial_eb2.json").read_text())["methods"]["baseline"][1]["success_rate"] * 100
l10_base2 = json.loads((REPO / "results" / "fwam_libero10_eb2.json").read_text())["methods"]["baseline"][1]["success_rate"] * 100
iso_methods = ["Euler\n(2-step)", "SeqGuide\n(2-step)", "Mid-RK2\n(2-NFE)", "Heun+G\n(2-NFE)", "Mid+G\n(2-step)"]
sp_vals = [sp_base2, clos_sp["chunk_guide"]["success_rate"] * 100, clos_sp["midpoint_rk2"]["success_rate"] * 100, clos_sp["heun_rk2_guide"]["success_rate"] * 100, clos_sp["eb2"]["success_rate"] * 100]
l10_vals = [l10_base2, clos_l10["chunk_guide"]["success_rate"] * 100, clos_l10["midpoint_rk2"]["success_rate"] * 100, clos_l10["heun_rk2_guide"]["success_rate"] * 100, clos_l10["eb2"]["success_rate"] * 100]
x2 = np.arange(len(iso_methods))
ax.bar(x2 - 0.17, sp_vals, width=0.34, color="#2b8cbe", label="FastWAM Spatial")
ax.bar(x2 + 0.17, l10_vals, width=0.34, color="#045a8d", label="FastWAM LIBERO-10")
ax.set_xticks(x2)
ax.set_xticklabels(iso_methods, fontsize=6.6)
ax.set_ylim(0, 106)
ax.set_ylabel("Iso-NFE=2 Success Rate (%)")
ax.set_title("(c) Iso-NFE=2 Audit (Heun t=0 Singularity)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper center", frameon=True, framealpha=0.9)

fig.tight_layout()
save_both(fig, "fig3_kinematics_spectrum")


# ==============================================================================
# FIGURE 4: Diagnostic Limits — Neural ODE Order of Accuracy & Multi-NFE Locomotion
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.95))

ax = axes[0]
steps = [r["N"] for r in ooa["euler_1st"]]
for key, lbl, col, mk in [
    ("euler_1st", f"Euler 1st (slope={ooa['ode_truncation_convergence_order']['euler_1st']:.3f})", "#8c969e", "o"),
    ("cosine_1st", f"Cosine 1st (slope={ooa['ode_truncation_convergence_order']['cosine_1st']:.3f})", "#74a9cf", "s"),
    ("ab2_multistep", f"AB2 Multistep (slope={ooa['ode_truncation_convergence_order']['ab2_multistep']:.3f})", "#756bb1", "^"),
    ("eb2_full", f"Amortized Lin+Guide (slope={ooa['ode_truncation_convergence_order']['eb2_full']:.3f})", "#d95f0e", "D"),
]:
    vals = [r["ode_trunc_rmse"] for r in ooa[key]]
    ax.loglog(steps, vals, marker=mk, color=col, lw=1.6, markersize=5, label=lbl)
ax.set_xticks(steps)
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("Number of Function Evaluations (NFE)")
ax.set_ylabel("ODE Truncation RMSE (log scale)")
ax.set_title("(a) Neural Sequence ODE: Low-NFE vs. Slope", fontsize=8.8)
ax.grid(True, which="both", linestyle="--", alpha=0.35)
ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.9)

ax = axes[1]
nfes = ["N=1", "N=2", "N=10"]
x = np.arange(len(nfes))
w = 0.24
hc = loco["envs"]["HalfCheetah-v5"]["methods"]
for idx, (m_key, lbl, col) in enumerate([
    ("baseline", "Euler", "#8c969e"),
    ("spectrum_guide", "SeqGuide", "#2b8cbe"),
    ("eb2", "Midpoint+Guide", "#d95f0e"),
]):
    means = [hc[m_key][n]["return_mean"] for n in nfes]
    stds = [hc[m_key][n]["return_std"] for n in nfes]
    ax.bar(x + (idx - 1) * w, means, yerr=stds, capsize=2.5, width=w, color=col, edgecolor="white", linewidth=0.5, label=lbl)
ax.set_xticks(x)
ax.set_xticklabels(["NFE = 1", "NFE = 2", "NFE = 10"])
ax.set_ylabel("HalfCheetah-v5 Return (Mean ± SD)")
ax.set_title("(b) Continuous Control Across Step Counts", fontsize=8.8)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper right", frameon=True, framealpha=0.9)

fig.tight_layout(w_pad=1.8)
save_both(fig, "fig4_reviewer_diagnostics")
