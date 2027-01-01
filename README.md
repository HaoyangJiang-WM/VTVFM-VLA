# What Actually Matters in One-Step Flow-Matching Action Policies?

**A Frozen-Backbone Dissection Across VLAs and Video WAMs (`53,900` Closed-Loop Manipulation Rollouts: `41,900` Homogeneous Linux `EGL` A40 Primary Rollouts + `12,000` Single-Machine Nonlinear Capacity Rollouts)**

- **Full Double-Blind Two-Column Official ICML 2027 Manuscript (compiled via `tectonic`)**: [`paper/eb2fm_icml.tex`](paper/eb2fm_icml.tex) | [`EB2FM_ICML_Paper.pdf`](EB2FM_ICML_Paper.pdf)
- **Detailed Chinese Technical & Empirical Dissection Report**: [`VTVFM_VLA_Theory_CN.pdf`](VTVFM_VLA_Theory_CN.pdf)
- **Code-Locked 9,000-Episode Protocol & Raw Per-Episode JSONLs**: [`decisive/`](decisive/) | [`results/decisive/report.json`](results/decisive/report.json) (`protocol_hash = ef07d06ca09d22c0`)
- **Unified 53,900-Rollout Dissection (`37,500` Paired 25-Arm LIBERO + `1,600` 14-DoF ALOHA + `2,800` 6B FastWAM = `41,900` Homogeneous Linux `EGL` A40 Rollouts, plus `12,000` `N=600` Single-Machine MLP Study & `1,068` Archived/Locomotion Diagnostics)**: [`decisive_ext/`](decisive_ext/) | [`results/decisive_ext/unified_report.json`](results/decisive_ext/unified_report.json)

---

## Core Findings (`53,900` Zero-Drift Closed-Loop Manipulation Rollouts)

1. **Bit-Exact Backbone Invariance, Per-Table Hardware Homogeneity, & 1-NFE Algebraic Subspace Equivalence (Proposition 1)**:
   - Every linear-head evaluation asserts `0` drifted tensors across 100% of `489` frozen 450M SmolVLA tensors and 100% of frozen 6B FastWAM weights (`Wan2.2-TI2V-5B` video DiT + `ActionDiT` + `proprio_encoder` via `torch.equal`), executes with 100% per-table renderer/hardware homogeneity (`41,900` primary rollouts in Tables 1–3 on a single Linux `MUJOCO_GL=egl` NVIDIA A40 cluster; `12,000` MLP ablation rollouts in Table 4 on a single RTX 4090 `WGL` workstation), enforces `0` duplicate JSONL rows, and pairs exact SHA256 Gaussian noise across every `(suite, task, init_state, replan_step)`.
   - At `NFE = 1`, prior to norm clipping, any linear curvature update $u_\theta - \tfrac{1}{2}a_\phi(h_\theta) = h_\theta(W_u - \tfrac{1}{2}W_a)^\top + \mathbf{1}(b_u - \tfrac{1}{2}b_a)^\top$ spans the identical affine subspace over frozen features $h_\theta$ as recalibrating the existing `< 0.002%` linear readout `action_out_proj`.

2. **Training-Free Proximal Sequence Guidance (`SeqGuide`) vs. Post-Hoc `ACT-EMA` Lag Collapse**:
   - `SeqGuide` (`chunk_guide.py`, `< 0.05 ms` cached pentadiagonal projection with 4-step tapered boundary diagonal $M = \mathrm{diag}(1.0, 0.75, 0.50, 0.25, 0, \dots, 0)$ and discrete gripper exemption) reliably cuts physical arm jerk by **47%–65%** across every morphology, lifts 50Hz 14-DoF Bimanual ALOHA `TransferCube` `NFE = 1` success $2.6\times$ (**10.0% $\to$ 26.0%**, $p = 0.0004$), boosts unguided `OFP-LoRA` self-distillation by `+1.87 pp` ($p = 0.036$) with `-60%` jerk, and yields a modest standalone LIBERO lift (`+2.60 pp`, McNemar $p = 0.0097$, 30-task $p = 0.065$; driven by boundary-jump anchoring `Anchor-Only` **83.80%**, 30-task $p = 0.030$).
   - Conversely, post-hoc cross-cycle exponential averaging (`ACT-EMA`) suffers severe observation-lag collapse on 10-step-replan **6B FastWAM** (**80.00% $\to$ 53.50%**, `-26.50 pp`, $p = 9.5 \times 10^{-26}$).

3. **Disentangling $t=1$ Focusing vs. Midpoint Targets (Accuracy vs. Smoothness Trade-Off)**:
   - **Global-$t$ Verdict (`NOT SUPPORTED`)**: Under both the locked 9,000-episode protocol (`83.87%` vs. `83.80%` on homogeneous A40, $p = 1.000$; `83.67%` vs. `83.67%` in the archived snapshot) and a confounder-free 4,800-frame `Clean 2x2` control (`83.47%` vs. `84.00%`, $p = 0.66$), global-$t$ midpoint distillation provides zero accuracy advantage over matched 1st-order readout while inflating unguided arm jerk by **+116% to +188%**.
   - **$t=1$ Focusing Unlocks Accuracy, Pure Midpoint Trades Away Smoothness**: Under 50% $t=1$ focusing, pure midpoint (`t1-Midpoint + SeqGuide`) *does* boost VLA accuracy—reaching **85.73%** on LIBERO (tying `t1-Hybrid + SeqGuide`'s **85.87%**, $p = 0.95$) and **36.0%** on ALOHA `TransferCube` (`19.0%` vs. `16.0%` pooled, $p = 0.31$)—**but completely forfeits `SeqGuide`'s jerk suppression on LIBERO (`+6.4%` mean $\Delta\mathcal{D}_2$)**, drops `-30 pp` on LIBERO-Goal Task 0, and **significantly underperforms data-anchored $t=1$ calibration on frozen 6B FastWAM** (`78.50%` vs. `85.25%` `t1-1stOrder+G`, `-6.75 pp`, $p = 0.0016$, and `85.75%` `t1-Hybrid+G`, `-7.25 pp`, $p = 5.7 \times 10^{-5}$, 40-task $p = 0.0008$).
   - **Nonlinear `GENIE-MLP` (`338K` Params, `12,000` Rollouts on `N=600` States)**: Overfits (`79.39%`), trailing 5K linear hybrid calibration (`84.00%`, `-4.61 pp`, Wilcoxon $p = 0.0009$).

4. **5K Linear $t=1$ Hybrid Calibration Reconciles Accuracy & Smoothness — Statistically Indistinguishable from `108x` Larger `543K` LoRA & One-Step Self-Distillation**:
   - **450M SmolVLA LIBERO (`1,500` States, `37,500` Homogeneous A40 Rollouts)**: Pure 1st-order $t=1$ CFM calibration (`84.47%` 640-fr, `85.40%` 4,800-fr) captures most of the gain, while blending 50% midpoint (`t1-Hybrid + SeqGuide`, `5,047` params) adds a consistent non-negative edge: on the **exact same 640-frame pool**, `t1-Hybrid + SeqGuide` reaches **85.87%** (`+5.00 pp` vs. Euler, $p = 1.9 \times 10^{-6}$, 30-task $p = 0.0025$, $p_{\text{Holm}} = 0.0051$)—statistically indistinguishable from 640-frame `543,416`-parameter 16-layer `LoRA-CFM + SeqGuide` (**87.00%**, `-1.13 pp`, $p = 0.26$) and `OFP-LoRA + SeqGuide` (**86.53%**, `-0.67 pp`, $p = 0.52$)—while full-frame `Clean-t1-Hybrid + SeqGuide` (`5,047` params, 4,800 frames) reaches **86.93%** (`+6.07 pp` vs. Euler, $p = 2.4 \times 10^{-9}$, 30-task $p = 0.0013$, $p_{\text{Holm}} = 0.0053$, `-62%` jerk; `93W/94L`, $p = 1.000$ vs. `LoRA-CFM+G`).
   - **50Hz 14-DoF Bimanual ALOHA (`200` States)**: `t1-Hybrid + SeqGuide` reaches **30.0%** on `TransferCube` (`+20.0 pp` over 1-step Euler `10.0%`, $p = 8.8 \times 10^{-5}$, `-74.5%` jerk), openly reporting the `6.0%` frozen-base ceiling on `Insertion`.
   - **Frozen 6B FastWAM (`400` States, 40 Tasks)**: `t1-Hybrid + SeqGuide` (`7,175` params = `0.00012%`) reaches **85.75%** (`+5.75 pp` vs. Euler `80.00%`, $p = 0.0014$, 40-task $p = 0.0048$, positive across all 3 seeds `+5.15 / +5.30 / +6.82 pp`, `-75.7%` jerk).

---

## Reproducing All Audits, Figures, and Paper Builds

```bash
# 1. Verify immutable code-locked unit tests and protocol SHA256 hash (ef07d06ca09d22c0)
pytest decisive -q
python decisive/analyze.py

# 2. Verify all 54,900 zero-drift episodes (with strict zero-duplicate assertions & homogeneous A40 tables)
python analyze_independent_600.py
python decisive_ext/analyze_all.py

# 3. Regenerate all vector PDF/PNG figures and compile both Official ICML 2027 & Chinese PDFs
python make_honest_icml_figures.py
python generate_icml_pdf.py
```
