# What Actually Matters in One-Step Flow-Matching Action Policies?

**A Pre-Registered Frozen-Backbone Dissection of Curvature Heads, Output Calibration, and Proximal Sequence Smoothing across 41,900 Closed-Loop Rollouts**

- **Full Double-Blind Two-Column ICML LaTeX Manuscript (compiled via `tectonic`)**: [`paper/eb2fm_icml.tex`](paper/eb2fm_icml.tex) | [`EB2FM_ICML_Paper.pdf`](EB2FM_ICML_Paper.pdf)
- **Detailed Chinese Technical & Empirical Dissection Report**: [`VTVFM_VLA_Theory_CN.pdf`](VTVFM_VLA_Theory_CN.pdf)
- **Pre-Registered 9,000-Episode Protocol & Raw Per-Episode JSONLs**: [`decisive/`](decisive/) | [`results/decisive/report.json`](results/decisive/report.json) (`protocol_hash = ef07d06ca09d22c0`)
- **Unified 41,900-Rollout Orthogonal Extension (25,500 Paired LIBERO + 12,000 `N=600` MLP Study + 1,600 14-DoF ALOHA + 2,800 6B FastWAM)**: [`decisive_ext/`](decisive_ext/) | [`results/decisive_ext/unified_report.json`](results/decisive_ext/unified_report.json)

---

## Core Findings (41,900 Strictly Zero-Drift Closed-Loop Rollouts)

1. **Bit-Exact Backbone Invariance & Algebraic Subspace Equivalence (`NFE = 1`, Proposition 1)**:
   - Every evaluation verifies `0` drifted tensors across all `489` frozen 450M SmolVLA backbone tensors and all frozen 6B FastWAM weights (`torch.equal` + SHA256 lock), enforces `0` duplicate JSONL rows via hard `ValueError` assertions, and pairs exact Gaussian prior noise across every `(suite, task, init_state, replan_step)`.
   - At `NFE = 1`, prior to norm clipping, any linear curvature update $u_\theta - \tfrac{1}{2}a_\phi(h_\theta) = h_\theta(W_u - \tfrac{1}{2}W_a)^\top + \mathbf{1}(b_u - \tfrac{1}{2}b_a)^\top$ lies in the exact same affine hypothesis class as recalibrating the existing tiny (`< 0.002%`) output projection layer `action_out_proj`.

2. **Falsification of Pure Second-Order Midpoint Curvature & Nonlinear `GENIE-MLP` Heads**:
   - **Pre-Registered 9,000-Episode LIBERO Protocol (`ef07d06ca09d22c0`, 1,500 Official States)**: Pure midpoint curvature `Midpoint/EB2 + SeqGuide` (**83.67%**) ties parameter-matched global 1st-order residual `Global-1st + SeqGuide` (**83.67%**) to the exact single episode (`0.00 pp`, `146` wins vs. `146` losses, $p = 1.000$; pre-registered verdict: **`NOT SUPPORTED`**), while unguided midpoint extrapolation inflates arm jerk by **+117.5% to +187.3%**.
   - **Exact $2 \times 2$ `[Global-t vs. t=1-Focused] × [1st-Order CFM vs. Midpoint]` Closure (`25,500` Paired LIBERO Episodes)**: Shifting pure unanchored midpoint distillation to 50% $t=1$ (`t1-Midpoint + SeqGuide`, `85.73%` pooled, 30-task cluster $p = 0.099$ vs. Euler) triggers **modal collapse on multi-modal `LIBERO-Goal` (`79.60%`, `-4.60 pp` below Euler `84.20%`)** and **completely wipes out `SeqGuide`'s jerk reduction (`+9.3% / -1.1% / +11.3%`)**, directly confirming Proposition 1(2).
   - **Frozen 6B FastWAM Video World-Action Model (`2,800` Episodes across `400` Official States, 40 Tasks)**: Even when trained with 50% $t=1$ focus, pure midpoint `Midpoint + SeqGuide` (`78.50%`) **significantly underperforms** data-anchored `t1-1stOrder + SeqGuide` (**85.00%**, `-6.50 pp`, $p = 0.0025$, 40-task $p = 0.0407$) and `t1-Hybrid + SeqGuide` (**85.25%**, `-6.75 pp`, $p = 0.00036$, 40-task $p = 0.0023$).
   - **Nonlinear `GENIE-MLP` (`338K` Params, `12,000` Rollouts on `N=600` States)**: Overfits (`79.39%`), trailing 5K linear hybrid calibration (`84.00%`, `-4.61 pp`, Wilcoxon $p = 0.0009$).

3. **Training-Free Proximal Sequence Guidance (`SeqGuide`) vs. Post-Hoc `ACT-EMA` Lag Collapse**:
   - `SeqGuide` (`chunk_guide.py`, `< 0.05 ms` cached matrix solve with tapered 4-step boundary diagonal $M = \mathrm{diag}(1.0, 0.75, 0.50, 0.25, 0, \dots, 0)$ and gripper exemption) cuts physical arm jerk by **57%–65%** across all morphologies, lifts SmolVLA LIBERO `NFE = 1` from **81.13% $\to$ 83.33%** (`+2.20 pp`, $p = 0.0288$; driven primarily by boundary-jump suppression `Anchor-Only` **83.80%**, $p = 0.0081$), and more than doubles 50Hz 14-DoF Bimanual ALOHA `TransferCube` `NFE = 1` success (**12.0% $\to$ 26.0%**, $p = 0.0013$).
   - By contrast, post-hoc cross-cycle exponential averaging (`ACT-EMA`) suffers severe observation-lag collapse on multi-object `LIBERO-Object` (`75.0%`) and 10-step-replan **6B FastWAM** (**81.00% $\to$ 52.75%**, `-28.25 pp`, $p = 4.2 \times 10^{-29}$, 40-task $p = 1.7 \times 10^{-7}$).

4. **What Actually Drives `NFE = 1` Gains — $t=1$-Focused Tiny (`< 0.002%`) Data-Anchored Linear Output Calibration + `SeqGuide`**:
   - **450M SmolVLA LIBERO (`1,500` States)**: Pure 1st-order `t1-1stOrder + SeqGuide` reaches **84.47%** (`+3.33 pp` vs. Euler, $p = 0.0023$, 30-task $p = 0.0498$, jerk `-63%` to `-66%`), and `t1-Hybrid + SeqGuide` reaches **85.87%** (`+4.73 pp` vs. Euler, $p = 8.02 \times 10^{-6}$, 30-task $p = 0.0038$, positive across all 3 head seeds `+8.58 / +3.99 / +1.61 pp`; `+15.60 pp` above degraded 10-step Euler `70.27%`).
   - **50Hz 14-DoF Bimanual ALOHA (`200` States)**: `t1-Hybrid + SeqGuide` (`10,094` params) reaches **32.0%** on `TransferCube` (`+20.0 pp` over 1-step Euler `12.0%`, $p = 8.8 \times 10^{-5}$, recovering 94% of 10-step Euler `34.0%` at `1 NFE` with `-74.2%` jerk), while openly reporting the `6.0%` frozen-base ceiling on `Insertion`.
   - **Frozen 6B FastWAM (`400` States, 40 Tasks)**: `t1-Hybrid + SeqGuide` (`7,175` params, `0.00012%`) reaches **85.25%** (`+4.25 pp` over Euler `81.00%`, $p = 0.0213$, 40-task $p = 0.0303$, positive on all 3 seeds `+2.94 / +3.03 / +6.82 pp`, jerk `-74.5%`).

---

## Reproducing All Audits, Figures, and Paper Builds

```bash
# 1. Verify immutable pre-registered unit tests and protocol SHA256 hash (ef07d06ca09d22c0)
pytest decisive -q
python decisive/analyze.py

# 2. Verify all 41,900 zero-drift episodes (with strict zero-duplicate assertions & cluster stats)
python analyze_independent_600.py
python decisive_ext/analyze_all.py

# 3. Regenerate all vector PDF/PNG figures and compile both English ICML & Chinese PDFs
python make_honest_icml_figures.py
python generate_icml_pdf.py
```
