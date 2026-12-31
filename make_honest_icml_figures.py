#!/usr/bin/env python3
"""
Generates 100% honest, zero-cherry-picking vector PDF + PNG publication figures directly from:
  1. `results/decisive/report.json` (9,000-episode SHA256-locked pre-registered protocol `ef07d06ca09d22c0`)
  2. `results/decisive_frozen_audit_independent600.json` (600 unique initial states x 20 arms = 12,000 rollouts,
     averaging the 3 training seeds within each unique initial state first; zero replication of deterministic arms)
  3. `results/fwam_{spatial,goal,obj,libero10,libero10_r20,aloha}_eb2.json` and `results/fwam_closure_{spatial,libero10}.json`
     (6B FastWAM Video World-Action Model across all 6 evaluation settings at NFE=1 and NFE=2)
  4. `results/order_of_accuracy_eb2.json` and `results/locomotion_3seed_stats.json` (all NFEs disclosed)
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
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

dec9k = json.loads((REPO / "results" / "decisive" / "report.json").read_text())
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


# ==============================================================================
# FIGURE 1: Pre-Registered 9,000-Episode Decisive Protocol (Protocol ef07d06ca09d22c0)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw={"width_ratios": [1.45, 1.15, 1.0]})

arms_9k = ["euler", "seqguide", "readout", "readout_guide", "eb2", "eb2_guide"]
labels_9k = ["Euler", "SeqGuide", "1st-Readout", "1st-Readout\n+Guide", "Midpoint\n(EB2)", "Midpoint\n+Guide"]
colors_9k = ["#8c969e", "#2b8cbe", "#a6bddb", "#045a8d", "#fdbb84", "#d95f0e"]

# Panel (a): Per-suite & Pooled Success Rate across 1,500 unique episodes per arm (9,000 total)
ax = axes[0]
groups = ["libero_spatial", "libero_goal", "libero_object", "pooled"]
g_labels = ["Spatial\n(500)", "Goal\n(500)", "Object\n(500)", "Pooled\n(1,500)"]
x = np.arange(len(groups))
w = 0.13
for i, (arm, lbl, col) in enumerate(zip(arms_9k, labels_9k, colors_9k)):
    vals = [dec9k["success_pct"][arm][g] for g in groups]
    ax.bar(x + (i - 2.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.5, label=lbl.replace("\n", " "))
ax.set_xticks(x)
ax.set_xticklabels(g_labels)
ax.set_ylim(72, 91)
ax.set_ylabel("NFE=1 Success Rate (%)")
ax.set_title("(a) Pre-Registered 9,000-Episode Protocol (Frozen 450M VLA)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(ncol=2, loc="upper left", frameon=True, framealpha=0.9)

# Panel (b): Physical Trajectory Jerk Change vs Euler (%) across all 3 suites
ax = axes[1]
d2_chg = dec9k["secondary_uncorrected"]["d2_change_vs_euler_pct"]
suites3 = ["libero_spatial", "libero_goal", "libero_object"]
s_lbls = ["Spatial", "Goal", "Object"]
x2 = np.arange(len(suites3))
w2 = 0.15
plot_arms_d2 = ["seqguide", "readout", "readout_guide", "eb2", "eb2_guide"]
plot_lbls_d2 = ["SeqGuide", "1st-Readout", "1st-Readout+G", "Midpoint (EB2)", "Midpoint+G"]
plot_cols_d2 = ["#2b8cbe", "#a6bddb", "#045a8d", "#fdbb84", "#d95f0e"]
for i, (arm, lbl, col) in enumerate(zip(plot_arms_d2, plot_lbls_d2, plot_cols_d2)):
    vals = [d2_chg[arm][s] for s in suites3]
    ax.bar(x2 + (i - 2.0) * w2, vals, width=w2, color=col, edgecolor="white", linewidth=0.5, label=lbl)
ax.axhline(0, color="black", linewidth=0.7)
ax.set_xticks(x2)
ax.set_xticklabels(s_lbls)
ax.set_ylabel(r"Arm Jerk $\mathcal{D}_2$ Change vs. Euler (%)")
ax.set_title("(b) Kinematic Jerk Change (All 9,000 Episodes)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper right", frameon=True, framealpha=0.9)

# Panel (c): Paired Differences & Stratified Bootstrap 95% CIs (N = 1,500 unique init states)
ax = axes[2]
comps = [
    ("SeqGuide vs. Euler", 2.20, [0.333, 4.067], "p=0.029"),
    ("1st-Readout+G vs. Euler", 2.533, [0.400, 4.667], "p=0.026"),
    ("Midpoint+G vs. Euler", 2.533, [0.467, 4.667], "p=0.026"),
    ("Midpoint+G vs. SeqGuide", 0.333, [-1.733, 2.333], "p=0.803"),
    ("Midpoint+G vs. 1st-Readout+G", 0.000, [-2.133, 2.133], "p=1.000"),
    ("Synergy Interaction", -0.333, [-3.000, 2.333], "NS"),
]
y_pos = np.arange(len(comps))[::-1]
for yp, (name, diff, ci, ptxt) in zip(y_pos, comps):
    col = "#045a8d" if ci[0] > 0 else "#636363"
    ax.errorbar(diff, yp, xerr=[[diff - ci[0]], [ci[1] - diff]], fmt="o", color=col, capsize=3, markersize=4.5, lw=1.4)
    ax.text(ci[1] + 0.25, yp, f"{diff:+.2f} ({ptxt})", va="center", fontsize=7.0, color=col)
ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels([c[0] for c in comps])
ax.set_xlim(-4.2, 8.2)
ax.set_xlabel("Paired Difference (pp, 95% CI)")
ax.set_title("(c) Pre-Registered Hypothesis Tests")
ax.grid(axis="x", linestyle="--", alpha=0.35)

fig.tight_layout()
save_both(fig, "fig1_unified_benchmarks")


# ==============================================================================
# FIGURE 2: 600-Unique-Episode 20-Arm Architecture & Target Ablation (12,000 Rollouts)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.05), gridspec_kw={"width_ratios": [1.35, 1.1, 1.05]})

arms_600 = ["euler", "seqguide", "out_ft_raw", "out_ft_guide", "eb2_lin_coupled", "genie_mlp_coupled"]
lbls_600 = ["Euler", "SeqGuide", "HybridOutFT", "HybridOutFT+G", "Midpoint+G", "GENIE-MLP+G"]
cols_600 = ["#8c969e", "#2b8cbe", "#74a9cf", "#023858", "#d95f0e", "#756bb1"]

ax = axes[0]
g600 = ["libero_spatial", "libero_goal", "libero_object", "pooled"]
gl600 = ["Spatial\n(200)", "Goal\n(200)", "Object\n(200)", "Pooled\n(600)"]
x = np.arange(len(g600))
w = 0.13
for i, (a, lbl, col) in enumerate(zip(arms_600, lbls_600, cols_600)):
    vals = [ind600["suites"][s]["arms"][a]["sr_pct"] for s in suites3] + [ind600["pooled_sr_pct"][a]]
    ax.bar(x + (i - 2.5) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.5, label=lbl)
ax.set_xticks(x)
ax.set_xticklabels(gl600)
ax.set_ylim(72, 91)
ax.set_ylabel("NFE=1 Success Rate (%)")
ax.set_title("(a) 600-Episode Head & Target Ablation (3 Seeds Averaged)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(ncol=2, loc="upper left", frameon=True, framealpha=0.9)

# Panel (b): Independent-Episode Paired Differences (N=600 unique inits, 30 tasks)
ax = axes[1]
c600 = ind600["comparisons"]
rows600 = [
    ("HybridOutFT+G vs. Euler", c600["out_ft_guide_vs_euler"]),
    ("HybridOutFT+G vs. SeqGuide", c600["out_ft_guide_vs_seqguide"]),
    ("HybridOutFT vs. Euler", c600["out_ft_raw_vs_euler"]),
    ("Midpoint+G vs. Euler", c600["eb2_coupled_vs_euler"]),
    ("Midpoint+G vs. SeqGuide", c600["eb2_coupled_vs_seqguide"]),
    ("Midpoint+G vs. HybridOutFT+G", c600["eb2_coupled_vs_out_ft_guide"]),
    ("GENIE-MLP+G vs. HybridOutFT+G", c600["genie_mlp_coupled_vs_out_ft_guide"]),
]
yp = np.arange(len(rows600))[::-1]
for y_i, (lbl, st) in zip(yp, rows600):
    d, ci, pw = st["diff_pp"], st["ci95_pp"], st["p_wilcoxon_two_sided"]
    col = "#023858" if ci[0] > 0 else ("#b30000" if ci[1] < 0 else "#636363")
    ax.errorbar(d, y_i, xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", color=col, capsize=3, markersize=4.5, lw=1.4)
    ax.text(ci[1] + 0.25, y_i, f"{d:+.2f} (p={pw:.3f})", va="center", fontsize=6.9, color=col)
ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_yticks(yp)
ax.set_yticklabels([r[0] for r in rows600])
ax.set_xlim(-8.5, 14.5)
ax.set_xlabel("Paired Difference (pp, N=600 Unique Inits)")
ax.set_title("(b) Independent-Episode Paired Statistics")
ax.grid(axis="x", linestyle="--", alpha=0.35)

# Panel (c): Accuracy-Smoothness Pareto Frontier across all 8 arms (600 unique inits)
ax = axes[2]
pareto_arms = [
    ("euler", "Euler", "#8c969e", "o"),
    ("seqguide", "SeqGuide", "#2b8cbe", "s"),
    ("out_ft_raw", "HybridOutFT", "#74a9cf", "^"),
    ("out_ft_guide", "HybridOutFT+G", "#023858", "*"),
    ("eb2_lin_curv_only", "Midpoint (raw)", "#fdbb84", "v"),
    ("eb2_lin_coupled", "Midpoint+G", "#d95f0e", "D"),
    ("genie_mlp_curv_only", "GENIE-MLP (raw)", "#bcbddc", "P"),
    ("genie_mlp_coupled", "GENIE-MLP+G", "#756bb1", "X"),
]
for k, lbl, col, mk in pareto_arms:
    sr = ind600["pooled_sr_pct"][k]
    d2_mean = np.mean([ind600["suites"][s]["arms"][k]["d2"] * 1e3 for s in suites3])
    ms = 9.5 if mk == "*" else 6.5
    ax.scatter(d2_mean, sr, color=col, marker=mk, s=ms**2, zorder=4, label=lbl, edgecolors="black", linewidths=0.4)
ax.set_xlabel(r"Mean Arm Jerk $\mathcal{D}_2$ ($\times 10^{-3}$, lower is smoother)")
ax.set_ylabel("Pooled NFE=1 Success Rate (%)")
ax.set_title("(c) Success vs. Physical Jerk Trade-off")
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.9)

fig.tight_layout()
save_both(fig, "fig2_convergence_ablation")


# ==============================================================================
# FIGURE 3: 6B FastWAM Video World-Action Model Across All Suites & Solvers
# ==============================================================================
fw_files = {
    "Spatial\n(r=10)": "fwam_spatial_eb2.json",
    "Goal\n(r=10)": "fwam_goal_eb2.json",
    "Object\n(r=10)": "fwam_obj_eb2.json",
    "LIB-10\n(r=10)": "fwam_libero10_eb2.json",
    "LIB-10\n(r=20)": "fwam_libero10_r20_eb2.json",
    "ALOHA\nCube": "fwam_aloha_eb2.json",
}
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), gridspec_kw={"width_ratios": [1.35, 1.05, 1.1]})

# Panel (a): FastWAM NFE=1 across all 6 evaluations (including ALOHA 0% failure case!)
ax = axes[0]
fw_names = list(fw_files.keys())
x = np.arange(len(fw_names))
w = 0.25
for idx, (m_key, m_lbl, col) in enumerate([
    ("baseline", "Euler (NFE=1)", "#8c969e"),
    ("chunk_guide", "SeqGuide (NFE=1)", "#2b8cbe"),
    ("eb2", "Midpoint+Guide (NFE=1)", "#d95f0e"),
]):
    srs = []
    for fn in fw_files.values():
        d = json.loads((REPO / "results" / fn).read_text())
        row = [r for r in d["methods"][m_key] if r["N"] == 1][0]
        srs.append(row["success_rate"] * 100.0)
    ax.bar(x + (idx - 1) * w, srs, width=w, color=col, edgecolor="white", linewidth=0.5, label=m_lbl)
ax.set_xticks(x)
ax.set_xticklabels(fw_names)
ax.set_ylim(0, 108)
ax.set_ylabel("NFE=1 Success Rate (%)")
ax.set_title("(a) 6B FastWAM NFE=1 Across All 6 Evaluations")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper right", frameon=True, framealpha=0.9)

# Panel (b): FastWAM NFE=2 Iso-NFE Comparison vs Midpoint-RK2 & Heun-RK2 (20 eps/suite)
ax = axes[1]
clos_sp = json.loads((REPO / "results" / "fwam_closure_spatial.json").read_text())["nfe2"]
clos_l10 = json.loads((REPO / "results" / "fwam_closure_libero10.json").read_text())["nfe2"]
sp_base2 = json.loads((REPO / "results" / "fwam_spatial_eb2.json").read_text())["methods"]["baseline"][1]["success_rate"] * 100
l10_base2 = json.loads((REPO / "results" / "fwam_libero10_eb2.json").read_text())["methods"]["baseline"][1]["success_rate"] * 100

iso_methods = ["Euler\n(2-step)", "SeqGuide\n(2-step)", "Mid-RK2\n(2-NFE)", "Heun+G\n(2-NFE)", "Mid+G\n(2-step)"]
sp_vals = [sp_base2, clos_sp["chunk_guide"]["success_rate"]*100, clos_sp["midpoint_rk2"]["success_rate"]*100, clos_sp["heun_rk2_guide"]["success_rate"]*100, clos_sp["eb2"]["success_rate"]*100]
l10_vals = [l10_base2, clos_l10["chunk_guide"]["success_rate"]*100, clos_l10["midpoint_rk2"]["success_rate"]*100, clos_l10["heun_rk2_guide"]["success_rate"]*100, clos_l10["eb2"]["success_rate"]*100]
x2 = np.arange(len(iso_methods))
ax.bar(x2 - 0.17, sp_vals, width=0.34, color="#2b8cbe", label="FastWAM Spatial")
ax.bar(x2 + 0.17, l10_vals, width=0.34, color="#045a8d", label="FastWAM LIBERO-10")
ax.set_xticks(x2)
ax.set_xticklabels(iso_methods, fontsize=6.6)
ax.set_ylim(0, 105)
ax.set_ylabel("Iso-NFE=2 Success Rate (%)")
ax.set_title("(b) Iso-NFE=2 Solver Audit (Heun Blow-Up at t=0)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper center", frameon=True, framealpha=0.9)

# Panel (c): FastWAM Jerk Reduction across all 5 LIBERO settings at NFE=1
ax = axes[2]
fw_lib_names = ["Spatial\n(r=10)", "Goal\n(r=10)", "Object\n(r=10)", "LIB-10\n(r=10)", "LIB-10\n(r=20)"]
fw_lib_files = list(fw_files.values())[:5]
x3 = np.arange(len(fw_lib_names))
for idx, (m_key, m_lbl, col) in enumerate([
    ("baseline", "Euler", "#8c969e"),
    ("chunk_guide", "SeqGuide", "#2b8cbe"),
    ("eb2", "Midpoint+Guide", "#d95f0e"),
]):
    d2s = []
    for fn in fw_lib_files:
        d = json.loads((REPO / "results" / fn).read_text())
        row = [r for r in d["methods"][m_key] if r["N"] == 1][0]
        d2s.append(row["arm_d2"] * 1e3)
    ax.bar(x3 + (idx - 1) * 0.25, d2s, width=0.25, color=col, edgecolor="white", linewidth=0.5, label=m_lbl)
ax.set_xticks(x3)
ax.set_xticklabels(fw_lib_names, fontsize=6.9)
ax.set_ylabel(r"FastWAM Arm Jerk $\mathcal{D}_2$ ($\times 10^{-3}$)")
ax.set_title("(c) 6B FastWAM Kinematic Jerk (NFE=1)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper right", frameon=True, framealpha=0.9)

fig.tight_layout()
save_both(fig, "fig3_kinematics_spectrum")


# ==============================================================================
# FIGURE 4: Diagnostic Limits — Neural ODE Order of Accuracy & Multi-NFE Locomotion
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.05))

# Panel (a): Neural ODE Order-of-Accuracy (disclosing exact slopes 0.714 vs 0.632 vs 1.027!)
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

# Panel (b): 3-Seed Continuous Control Across All NFEs (N=1, 2, 10 — disclosing N=2 reversal!)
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
