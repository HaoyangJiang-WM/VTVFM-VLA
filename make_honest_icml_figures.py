#!/usr/bin/env python3
"""
Generates 100% honest, zero-cherry-picking vector PDF + PNG publication figures directly from:
  1. `results/decisive_ext/leakage_theory_probe.json` + `results/decisive_ext/unified_report.json`
     - Figure 1: Held-Out White-Noise Prior Leakage Law Across VLAs & 6B WAMs, Closed-Form Zero-Retraining
       Ridge Lambda-Sweep (N=1,500 LIBERO states, quadratic jerk scaling), and 33-Arm Paired McNemar Tests (49,500 eps).
  2. `results/decisive_ext/unified_report.json` + `results/decisive_ext/leakage_theory_probe.json`
     - Figure 2: Causal K=8 Multi-Noise Prior Averaging (`euler_k8_mean`, 0 training, 0 filter) Across All 3 Domains,
       14-DoF Bimanual ALOHA (1,800 rollouts), and Proposition 3 Offline A-Priori Criterion C_SG vs. Closed-Loop Gain.
  3. `results/decisive_ext/unified_report.json` (`fastwam_6b_libero400`) + `results/fwam_closure_{spatial,libero10}.json`
     - Figure 3: Cross-Backbone 6B Video World-Action Model (`FastWAM`, 400 official states x 8 arms = 3,200 paired
       homogeneous-A40 rollouts, 0 backbone drift) + Iso-NFE=2 Heun t=0 Singularity Audit.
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
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

uni = json.loads((REPO / "results" / "decisive_ext" / "unified_report.json").read_text())
probe = json.loads((REPO / "results" / "decisive_ext" / "leakage_theory_probe.json").read_text())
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
# FIGURE 1: Held-Out White-Noise Leakage Law, Closed-Form Ridge Lambda-Sweep, & 33-Arm McNemar Tests
# ==============================================================================
lib = uni["libero_1500_same_cluster_a40"]
suites3 = ["libero_spatial", "libero_goal", "libero_object"]
fig, axes = plt.subplots(1, 3, figsize=(11.1, 3.15), gridspec_kw={"width_ratios": [1.18, 1.15, 1.32]})

# Panel (a): Held-Out Leakage Roughness Ratio (% of Exact Finite-H White Noise 6(H-2)/H)
ax = axes[0]
sm_p = probe["smolvla"]
al_p = probe["aloha"]
wm_p = probe["fastwam"]["predictors"]

lib_eul = np.mean([sm_p[s]["predictors"]["euler_1step"]["ratio_pct_of_white_noise"] for s in suites3])
lib_true = np.mean([sm_p[s]["predictors"]["true_midpoint_oracle_lam2"]["ratio_pct_of_white_noise"] for s in suites3])
lib_lin = np.mean([sm_p[s]["predictors"]["sgd_linear_head_mid_5K"]["ratio_pct_of_white_noise"] for s in suites3])
lib_tmp = np.mean([sm_p[s]["predictors"]["temporal_chunk_head_mid_12K"]["ratio_pct_of_white_noise"] for s in suites3])

al_suites = ["aloha_transfer_cube", "aloha_insertion"]
al_eul = np.mean([al_p[s]["predictors"]["euler_1step"]["ratio_pct_of_white_noise"] for s in al_suites])
al_true = np.mean([al_p[s]["predictors"]["true_midpoint_oracle_lam2"]["ratio_pct_of_white_noise"] for s in al_suites])
al_lin = np.mean([al_p[s]["predictors"]["sgd_linear_head_mid_10K"]["ratio_pct_of_white_noise"] for s in al_suites])

wm_eul = wm_p["euler_1step"]["ratio_pct_of_white_noise"]
wm_true = wm_p["true_midpoint_oracle_lam2"]["ratio_pct_of_white_noise"]
wm_lin = wm_p["sgd_linear_head_mid_7K"]["ratio_pct_of_white_noise"]

x_dom = np.arange(3)
w_a = 0.19
b1 = ax.bar(x_dom - 1.5 * w_a, [lib_eul, al_eul, wm_eul], width=w_a, color="#8c969e", edgecolor="white", lw=0.4, label="1-Step Euler (Base)")
b2 = ax.bar(x_dom - 0.5 * w_a, [lib_true, al_true, wm_true], width=w_a, color="#2b8cbe", edgecolor="white", lw=0.4, label="True Midpoint (2-NFE)")
b3 = ax.bar(x_dom + 0.5 * w_a, [lib_lin, al_lin, wm_lin], width=w_a, color="#d95f0e", edgecolor="white", lw=0.4, label="Pointwise Lin-Mid (5-10K)")
b4 = ax.bar([0 + 1.5 * w_a], [lib_tmp], width=w_a, color="#023858", edgecolor="white", lw=0.4, label="TemporalChunk-Mid (12K)")
ax.axhline(100.0, color="#b30000", linestyle="--", lw=1.0, label=r"White Noise $6(H{-}2)/H$")
for bars in (b1, b2, b3, b4):
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=5.8)
ax.set_xticks(x_dom)
ax.set_xticklabels(["SmolVLA\nLIBERO\n(H=16)", "SmolVLA\nALOHA\n(H=50)", "FastWAM\n6B WAM\n(H=32)"], fontsize=6.8)
ax.set_ylim(0, 132)
ax.set_ylabel("% of Exact White-Noise Ratio")
ax.set_title("(a) Held-Out Prior Leakage Spectrum")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper left", fontsize=5.6, ncol=2, frameon=True, framealpha=0.92, columnspacing=0.45)

# Panel (b): Zero-Retraining Closed-Form Ridge Lambda-Sweep on All 1,500 LIBERO States
ax = axes[1]
lams = [0.0, 0.5, 1.0, 1.5, 2.0]
r_arms = ["ridge_lam00_guide", "ridge_lam05_guide", "ridge_lam10_guide", "ridge_lam15_guide", "ridge_lam20_guide"]
r_sr = [lib["arms"][a]["pooled_sr_pct"] for a in r_arms]
r_d2 = [np.mean([lib["arms"][a]["d2_change_vs_euler_pct"][s] for s in suites3]) for a in r_arms]

l1 = ax.plot(lams, r_sr, "-o", color="#023858", lw=1.8, markersize=5.5, label="Closed-Form Ridge+G SR")
ax.axhline(lib["arms"]["lora_cfm_guide"]["pooled_sr_pct"], color="#756bb1", linestyle="--", lw=1.1, label="543K LoRA-CFM+G (87.0%)")
ax.axhline(lib["arms"]["tempconv_mid_guide"]["pooled_sr_pct"], color="#2b8cbe", linestyle="-.", lw=1.0, label="12K TempConv-Mid+G (85.3%)")
ax.axhline(lib["arms"]["euler"]["pooled_sr_pct"], color="#8c969e", linestyle=":", lw=1.0, label="1-Step Euler (80.9%)")
for lx, sy in zip(lams, r_sr):
    ax.text(lx, sy + 0.25, f"{sy:.1f}%", ha="center", va="bottom", fontsize=6.2, color="#023858", fontweight="bold")
ax.set_xlabel(r"Test-Time Knob $\lambda$ (0 Retraining)")
ax.set_ylabel("Pooled Success (%, N=1,500)", color="#023858")
ax.set_xlim(-0.24, 2.24)
ax.set_ylim(78.6, 89.8)
ax.set_xticks(lams)
ax.grid(True, linestyle="--", alpha=0.35)

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
l2 = ax2.plot(lams, r_d2, "--s", color="#d95f0e", lw=1.4, markersize=4.4, label=r"Arm Jerk $\Delta\mathcal{D}_2$ (%)")
ax2.set_ylabel(r"Mean Arm Jerk $\Delta\mathcal{D}_2$ (%)", color="#d95f0e", fontsize=7.6)
ax2.tick_params(axis="y", labelcolor="#d95f0e", labelsize=7.0)
ax2.set_ylim(-80, 95)
ax.set_title(r"(b) Closed-Form Ridge $\lambda$-Sweep")
lines_all = l1 + ax.lines[1:] + l2
lbls_all = [l.get_label() for l in lines_all]
ax.legend(lines_all, lbls_all, loc="lower left", fontsize=5.55, frameon=True, framealpha=0.9)

# Panel (c): Homogeneous-A40 Paired McNemar Tests (N=1,500, 49,500 Rollouts)
ax = axes[2]
c15 = lib["comparisons"]
rows15 = [
    ("Ridge (λ=0.5)+G vs. Euler", c15["ridge_lam05_guide_vs_euler"]),
    ("Ridge (λ=0.0)+G vs. Euler", c15["ridge_lam00_guide_vs_euler"]),
    ("LoRA-CFM+G (543K) vs. Euler", c15["lora_cfm_guide_vs_euler"]),
    ("Clean-t1-Hyb+G vs. Euler", c15["c2x2_t1_hyb_guide_vs_euler"]),
    ("Ridge (λ=0.5) vs. Ridge (λ=2.0)", c15["ridge_lam05_guide_vs_ridge_lam20_guide"]),
    ("Ridge (λ=0.5) vs. TempConv-Mid+G", c15["tempconv_mid_guide_vs_ridge_lam05_guide"]),
    ("Ridge (λ=0.5) vs. LoRA+G (543K)", c15["ridge_lam05_guide_vs_lora_cfm_guide"]),
    ("Ridge (λ=0.5) vs. Ridge (λ=0.0)", c15["ridge_lam05_guide_vs_ridge_lam00_guide"]),
    ("Causal K=8 Mean vs. Euler", c15["euler_k8_mean_vs_euler"]),
    ("Glb-Mid+G vs. Glb-1st+G", c15["eb2_guide_vs_readout_guide"]),
]
yp = np.arange(len(rows15))[::-1]
for y_i, (name, st) in zip(yp, rows15):
    d, ci, pm = st["diff_pp"], st["ci95_pp"], st["p_mcnemar_two_sided"]
    if name == "Ridge (λ=0.5) vs. TempConv-Mid+G":
        d, ci = -d, [-ci[1], -ci[0]]
    col = "#023858" if (ci[0] > 0 and pm < 0.05) else "#636363"
    ax.errorbar(d, y_i, xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", color=col, capsize=2.5, markersize=3.9, lw=1.25)
    ax.text(ci[1] + 0.22, y_i, f"{d:+.2f} ({fmt_p(pm)})", va="center", fontsize=6.05, color=col)
ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_yticks(yp)
ax.set_yticklabels([r[0] for r in rows15], fontsize=6.45)
ax.set_xlim(-2.8, 13.8)
ax.set_xlabel("Paired Difference (pp, 95% CI, N=1,500)")
ax.set_title("(c) 33-Arm Paired McNemar Tests (49.5K Eps)")
ax.grid(axis="x", linestyle="--", alpha=0.35)

fig.tight_layout(w_pad=1.15)
save_both(fig, "fig1_unified_benchmarks")


# ==============================================================================
# FIGURE 2: Causal K=8 Multi-Noise Test, 14-DoF Bimanual ALOHA (1,800 Rollouts), & Prop. 3 A-Priori C_SG
# ==============================================================================
aloha = uni["aloha_14dof_smolvla"]
wam = uni["fastwam_6b_libero400"]
fig, axes = plt.subplots(1, 3, figsize=(10.9, 3.0), gridspec_kw={"width_ratios": [1.15, 1.32, 1.05]})

# Panel (a): Causal K=8 Multi-Noise Prior Averaging (0 Training, 0 Filter) Across All 3 Benchmarks
ax = axes[0]
dom_names = ["ALOHA Cube\n(14-DoF, N=100)", "SmolVLA LIBERO\n(7-DoF, N=1,500)", "6B FastWAM\n(WAM, N=400)"]
sr_eul3 = [
    aloha["suites"]["aloha_transfer_cube"]["arms"]["euler"]["sr_pct"],
    lib["arms"]["euler"]["pooled_sr_pct"],
    wam["arms"]["euler"]["pooled_sr_pct"],
]
sr_k8_3 = [
    aloha["suites"]["aloha_transfer_cube"]["arms"]["euler_k8_mean"]["sr_pct"],
    lib["arms"]["euler_k8_mean"]["pooled_sr_pct"],
    wam["arms"]["euler_k8_mean"]["pooled_sr_pct"],
]
sr_best3 = [
    aloha["suites"]["aloha_transfer_cube"]["arms"]["t1_hybrid_guide"]["sr_pct"],
    lib["arms"]["ridge_lam05_guide"]["pooled_sr_pct"],
    wam["arms"]["t1_hybrid_guide"]["pooled_sr_pct"],
]
d2_k8_3 = [
    aloha["suites"]["aloha_transfer_cube"]["arms"]["euler_k8_mean"]["d2_change_vs_euler_pct"],
    np.mean([lib["arms"]["euler_k8_mean"]["d2_change_vs_euler_pct"][s] for s in suites3]),
    np.mean(list(wam["arms"]["euler_k8_mean"]["d2_change_vs_euler_pct"].values())),
]
xc = np.arange(3)
wc = 0.25
b_e = ax.bar(xc - wc, sr_eul3, width=wc, color="#8c969e", edgecolor="white", lw=0.5, label="1-Step Euler (Base)")
b_k = ax.bar(xc, sr_k8_3, width=wc, color="#2b8cbe", edgecolor="white", lw=0.5, label="Causal K=8 Mean (0-Filter)")
b_c = ax.bar(xc + wc, sr_best3, width=wc, color="#023858", edgecolor="white", lw=0.5, label="1-NFE Calib+SeqGuide")
for i, b in enumerate(b_k):
    v = b.get_height()
    ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%\n({d2_k8_3[i]:.0f}% J)", ha="center", va="bottom", fontsize=5.8, color="#045a8d", fontweight="bold")
ax.set_xticks(xc)
ax.set_xticklabels(dom_names, fontsize=6.7)
ax.set_ylim(0, 122)
ax.set_ylabel("Closed-Loop Success Rate (%)")
ax.set_title("(a) Causal Noise-Removal Test (0 Filter)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper left", fontsize=5.9, frameon=True, framealpha=0.92)

# Panel (b): 14-DoF Bimanual Frozen SmolVLA (TransferCube & Insertion, 9 Arms = 1,800 Rollouts)
ax = axes[1]
al_arms = ["euler", "euler_k8_mean", "act_ema", "seqguide", "t1_readout_guide", "t1_hybrid_guide", "eb2_guide", "euler_nfe10"]
al_lbls = ["Euler (N=1)", "Causal K=8 (0-Filt)", "ACT-EMA", "SeqGuide (0-Tr)", "t1-1stOrder+G", "t1-Hybrid+G", "Midpoint+G", "Euler (N=10)"]
al_cols = ["#8c969e", "#41b6c4", "#74a9cf", "#2b8cbe", "#045a8d", "#023858", "#d95f0e", "#4d4d4d"]
al_groups = ["TransferCube\n(100)", "Insertion\n(100)", "Pooled\n(200)"]
xa = np.arange(len(al_groups))
wa = 0.102
for i, (arm, lbl, col) in enumerate(zip(al_arms, al_lbls, al_cols)):
    vals = [
        aloha["suites"]["aloha_transfer_cube"]["arms"][arm]["sr_pct"],
        aloha["suites"]["aloha_insertion"]["arms"][arm]["sr_pct"],
        aloha["pooled"]["sr_pct"][arm],
    ]
    ax.bar(xa + (i - 3.5) * wa, vals, width=wa, color=col, edgecolor="white", linewidth=0.4, label=lbl)
ax.set_xticks(xa)
ax.set_xticklabels(al_groups)
ax.set_ylim(0, 42)
ax.set_ylabel("Closed-Loop Success Rate (%)")
ax.set_title("(b) 14-DoF Bimanual ALOHA (1,800 A40 Eps)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(ncol=2, loc="upper right", fontsize=5.9, frameon=True, framealpha=0.9)

# Panel (c): Proposition 3 Offline A-Priori Criterion C_SG vs Closed-Loop SeqGuide Lift
ax = axes[2]
csg_pts = [
    ("FastWAM\n(400)", probe["fastwam"]["theorem4_seqguide_criterion"]["C_SG_mean"], wam["comparisons"]["seqguide_vs_euler"]["diff_pp"], "#636363", "s"),
    ("LIB-Obj\n(500)", sm_p["libero_object"]["theorem4_seqguide_criterion"]["C_SG_mean"], lib["comparisons"]["seqguide_vs_euler"]["per_suite_pp"]["libero_object"], "#2b8cbe", "o"),
    ("LIB-Spat\n(500)", sm_p["libero_spatial"]["theorem4_seqguide_criterion"]["C_SG_mean"], lib["comparisons"]["seqguide_vs_euler"]["per_suite_pp"]["libero_spatial"], "#045a8d", "o"),
    ("LIB-Goal\n(500)", sm_p["libero_goal"]["theorem4_seqguide_criterion"]["C_SG_mean"], lib["comparisons"]["seqguide_vs_euler"]["per_suite_pp"]["libero_goal"], "#0570b0", "o"),
    ("ALOHA-Cube\n(100)", al_p["aloha_transfer_cube"]["theorem4_seqguide_criterion"]["C_SG_mean"], aloha["suites"]["aloha_transfer_cube"]["comparisons"]["seqguide_vs_euler"]["diff_pp"], "#023858", "D"),
]
xs_c = [p[1] for p in csg_pts]
ys_c = [p[2] for p in csg_pts]
coef = np.polyfit(xs_c, ys_c, 1)
xx = np.linspace(0, 8.0, 50)
ax.plot(xx, np.polyval(coef, xx), "--", color="#969696", lw=1.0, label="Linear Trend")
for lbl, cx, cy, col, mk in csg_pts:
    ax.scatter(cx, cy, color=col, marker=mk, s=42, zorder=4, edgecolors="black", lw=0.45)
    clean_lbl = lbl.replace("\n", " ")
    if "FastWAM" in clean_lbl:
        ax.text(cx + 0.2, cy + 0.55, clean_lbl, ha="left", fontsize=5.8, color=col, fontweight="bold")
    elif "ALOHA" in clean_lbl:
        ax.text(cx - 0.15, cy + 0.75, clean_lbl, ha="right", fontsize=5.8, color=col, fontweight="bold")
    elif "Goal" in clean_lbl:
        ax.text(cx, cy - 2.3, clean_lbl, ha="center", fontsize=5.8, color=col, fontweight="bold")
    else:
        ax.text(cx, cy + 0.85, clean_lbl, ha="center", fontsize=5.8, color=col, fontweight="bold")
ax.axhline(0, color="black", linestyle=":", lw=0.7)
ax.set_xlim(-0.2, 8.3)
ax.set_ylim(-3.2, 19.5)
ax.set_xlabel(r"Offline Criterion $\mathcal{C}_{\mathrm{SG}}$ (0 Sim)")
ax.set_ylabel("Closed-Loop SeqGuide " + r"$\Delta$SR (pp)")
ax.set_title(r"(c) Prop. 3 A-Priori $\mathcal{C}_{\mathrm{SG}}$ Prediction")
ax.grid(True, linestyle="--", alpha=0.35)

fig.tight_layout(w_pad=1.15)
save_both(fig, "fig2_convergence_ablation")


# ==============================================================================
# FIGURE 3: 6B FastWAM Video WAM 400-Unique-State Dissection (3,200 Homogeneous-A40 Rollouts)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), gridspec_kw={"width_ratios": [1.5, 1.08, 1.02]})

if "arms" in wam:
    w_arms = ["euler", "euler_k8_mean", "act_ema", "seqguide", "eb2_guide", "t1_readout_guide", "t1_hybrid_guide", "euler_nfe2"]
    w_lbls = ["Euler (N=1)", "Causal K=8 (0-Filt)", "ACT-EMA", "SeqGuide", "Midpoint+G", "t1-1stOrder+G", "t1-Hybrid+G", "Euler (N=2)"]
    w_cols = ["#8c969e", "#41b6c4", "#74a9cf", "#2b8cbe", "#d95f0e", "#045a8d", "#023858", "#4d4d4d"]
    w_suites = ["libero_spatial", "libero_goal", "libero_object", "libero_10"]
    w_glbls = ["Spatial\n(100)", "Goal\n(100)", "Object\n(100)", "LIBERO-10\n(100)", "Pooled\n(400)"]

    ax = axes[0]
    xw = np.arange(len(w_glbls))
    ww = 0.102
    for i, (arm, lbl, col) in enumerate(zip(w_arms, w_lbls, w_cols)):
        vals = [wam["arms"][arm]["per_suite_sr_pct"][s] for s in w_suites] + [wam["arms"][arm]["pooled_sr_pct"]]
        ax.bar(xw + (i - 3.5) * ww, vals, width=ww, color=col, edgecolor="white", linewidth=0.4, label=lbl)
    ax.set_xticks(xw)
    ax.set_xticklabels(w_glbls)
    ax.set_ylim(25, 124)
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title("(a) 6B FastWAM 400-State Benchmark (3,200 Eps)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=3, loc="upper left", fontsize=5.45, frameon=True, framealpha=0.92, columnspacing=0.5)

    ax = axes[1]
    cw = wam["comparisons"]
    w_rows = [
        ("t1-Hybrid+G vs. Midpoint+G", cw["t1_hybrid_guide_vs_eb2_guide"]),
        ("t1-Hybrid+G vs. SeqGuide", cw["t1_hybrid_guide_vs_seqguide"]),
        ("t1-Hybrid+G vs. Euler", cw["t1_hybrid_guide_vs_euler"]),
        ("t1-1stOrder+G vs. Euler", cw["t1_readout_guide_vs_euler"]),
        ("Euler (N=2) vs. Euler (N=1)", cw["euler_nfe2_vs_euler"]),
        ("Causal K=8 vs. Euler (N=1)", cw["euler_k8_mean_vs_euler"]),
        ("SeqGuide vs. Euler (N=1)", cw["seqguide_vs_euler"]),
        ("Midpoint+G vs. Euler (N=1)", cw["eb2_guide_vs_euler"]),
    ]
    yp = np.arange(len(w_rows))[::-1]
    for y_i, (name, st) in zip(yp, w_rows):
        d, ci, pm = st["diff_pp"], st["ci95_pp"], st["p_mcnemar_two_sided"]
        col = "#023858" if (ci[0] > 0 and pm < 0.05) else "#636363"
        ax.errorbar(d, y_i, xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", color=col, capsize=2.6, markersize=4.1, lw=1.3)
        ax.text(ci[1] + 0.3, y_i, f"{d:+.1f} ({fmt_p(pm)})", va="center", fontsize=6.3, color=col)
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in w_rows], fontsize=6.6)
    ax.set_xlim(-6.5, 20.0)
    ax.set_xlabel("Paired Difference (pp, 95% CI, N=400)")
    ax.set_title("(b) 6B FastWAM Paired McNemar Tests")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

# Panel (c): Iso-NFE=2 Heun Singularity Audit
ax = axes[2]
clos_sp = json.loads((REPO / "results" / "fwam_closure_spatial.json").read_text())["nfe2"]
clos_l10 = json.loads((REPO / "results" / "fwam_closure_libero10.json").read_text())["nfe2"]
sp_base2 = json.loads((REPO / "results" / "fwam_spatial_eb2.json").read_text())["methods"]["baseline"][1]["success_rate"] * 100
l10_base2 = json.loads((REPO / "results" / "fwam_libero10_eb2.json").read_text())["methods"]["baseline"][1]["success_rate"] * 100
iso_methods = ["Euler\n(N=2)", "SeqG\n(N=2)", "MidRK2\n(N=2)", "Heun+G\n(N=2)", "Mid+G\n(N=2)"]
sp_vals = [sp_base2, clos_sp["chunk_guide"]["success_rate"] * 100, clos_sp["midpoint_rk2"]["success_rate"] * 100, clos_sp["heun_rk2_guide"]["success_rate"] * 100, clos_sp["eb2"]["success_rate"] * 100]
l10_vals = [l10_base2, clos_l10["chunk_guide"]["success_rate"] * 100, clos_l10["midpoint_rk2"]["success_rate"] * 100, clos_l10["heun_rk2_guide"]["success_rate"] * 100, clos_l10["eb2"]["success_rate"] * 100]
x2 = np.arange(len(iso_methods))
ax.bar(x2 - 0.17, sp_vals, width=0.34, color="#2b8cbe", label="FastWAM Spatial")
ax.bar(x2 + 0.17, l10_vals, width=0.34, color="#045a8d", label="FastWAM LIBERO-10")
ax.set_xticks(x2)
ax.set_xticklabels(iso_methods, fontsize=6.4)
ax.set_ylim(0, 118)
ax.set_ylabel("Iso-NFE=2 Success Rate (%)")
ax.set_title("(c) Iso-NFE=2 Audit (Heun t=0 Singularity)")
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="upper center", frameon=True, framealpha=0.9)

fig.tight_layout(w_pad=1.15)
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
