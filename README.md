# What Actually Matters in One-Step Flow-Matching Action Policies?

**A Pre-Registered Frozen-Backbone Dissection of Curvature Heads, Output Calibration, and Proximal Sequence Smoothing**

- **Full Double-Blind Two-Column LaTeX Manuscript (compiled via `tectonic`)**: [`paper/eb2fm_icml.tex`](paper/eb2fm_icml.tex) | [`EB2FM_ICML_Paper.pdf`](EB2FM_ICML_Paper.pdf)
- **Detailed Chinese Technical & Empirical Dissection Report**: [`VTVFM_VLA_Theory_CN.pdf`](VTVFM_VLA_Theory_CN.pdf)
- **Pre-Registered 9,000-Episode Protocol & Raw Per-Episode JSONLs**: [`decisive/`](decisive/) | [`results/decisive/report.json`](results/decisive/report.json) (`protocol_hash = ef07d06ca09d22c0`)
- **Independent-Episode 600-State × 20-Arm Architecture & Target Ablation (12,000 Rollouts)**: [`analyze_independent_600.py`](analyze_independent_600.py) | [`results/decisive_frozen_audit_independent600.json`](results/decisive_frozen_audit_independent600.json)

---

## Core Findings (21,000+ Strictly Frozen-Backbone Closed-Loop VLA Rollouts)

1. **Bit-Exact Backbone Invariance & Algebraic Subspace Equivalence (`NFE = 1`)**:
   - Every evaluation verifies `0` drifted tensors across all `489` frozen 450M SmolVLA backbone tensors (`torch.equal` + SHA256 lock) and pairs exact Gaussian prior noise across every `(suite, task, init_state, replan_step)`.
   - At `NFE = 1`, prior to norm clipping, any linear curvature update $u_\theta - \tfrac{1}{2}a_\phi(h_\theta) = h_\theta(W_u - \tfrac{1}{2}W_a)^\top + \mathbf{1}(b_u - \tfrac{1}{2}b_a)^\top$ lies in the exact same affine hypothesis space as recalibrating the existing 5,047-parameter output layer `action_out_proj`.

2. **Pre-Registered 9,000-Episode Decisive Protocol (`ef07d06ca09d22c0`, 1,500 Unique Official LIBERO Init States × 6 Arms)**:
   - **Training-Free `SeqGuide` (`chunk_guide.py`)**: Cuts physical arm jerk $\mathcal{D}_2$ by **60.1%–63.2%** and chunk-boundary jerk $\mathcal{BD}_2$ by **55.6%–60.1%** in `< 0.2 ms` with zero training while lifting `NFE = 1` success from **81.13% $\to$ 83.33%** (`+2.20 pp`, two-sided McNemar $p = 0.0288$).
   - **Pure Midpoint Curvature (`eb2_guide`) vs. Pure 1st-Order CFM Residual (`readout_guide`)**: Under identical 5,047-parameter architecture, batches, $\rho=0.15$ clipping, and sampler, both reach **83.67%** pooled success (`0.00 pp` difference, `146` wins vs. `146` losses, $p = 1.000$; `+2.53 pp` over Euler, $p = 0.026$). Pre-registered verdict for second-order superiority: **`NOT SUPPORTED`**. Moreover, unguided midpoint extrapolation inflates arm jerk by **+117.5% to +187.3%**, whereas `readout_guide` preserves **61.3%–64.6%** jerk reduction.

3. **600-Unique-Episode × 20-Arm Head & Target Dissection (12,000 Rollouts, 3 Training Seeds Averaged per Unique Init State)**:
   - **GENIE-Style Nonlinear Time/Step-Conditioned MLP (`338K` params)**: Overfits on 4,800 demonstration frames (`79.39%`, `-4.61 pp` vs. linear hybrid calibration, $p = 0.0009$).
   - **5,047-Parameter Hybrid Data-Anchored Output Calibration (`HybridOutFT + SeqGuide`)**: Recalibrating only the existing 5,047-parameter `action_out_proj` (zero added inference parameters, 50% samples at $t=1$, 50% ground-truth CFM + 50% two-step self-consistent midpoint velocity) paired with `SeqGuide` achieves **84.00%** pooled `NFE = 1` success (`+6.67 pp` over Euler `77.33%`, Wilcoxon $p = 0.0002$, 30-task cluster $t$-test $p = 0.0012$; `+4.67 pp` over `SeqGuide`, $p = 0.010$) while cutting arm jerk by **49.6%–62.0%** across all three suites.

4. **6B FastWAM Video World-Action Model & Diagnostic Boundary Conditions**:
   - Across 5 LIBERO evaluation settings (`100` paired episodes), `SeqGuide` cuts 6B FastWAM `NFE = 1` jerk by **61%–73%** and linear residual calibration + `SeqGuide` lifts `NFE = 1` mean success from `76.0%` to `85.0%`, while `NFE = 2` Euler is already saturated (`91.0%`) and classical Heun-RK2 collapses (`0.0%`) due to the $t \to 0$ velocity singularity. All negative results (including zero-shot ALOHA `0.0%`, synthetic ODE asymptotic slope `0.632` vs. `0.714`, and MuJoCo `NFE = 2` reversal) are openly reported.

---

## Reproducing the Pre-Registered Analysis & Paper Compilation

```bash
# 1. Verify pre-registered unit tests and protocol SHA256 hash (ef07d06ca09d22c0)
pytest decisive -q
python decisive/analyze.py

# 2. Recompute strictly independent-episode N=600 statistics (zero baseline replication)
python analyze_independent_600.py

# 3. Regenerate all vector PDF/PNG figures and compile the LaTeX paper via tectonic
python make_honest_icml_figures.py
python generate_icml_pdf.py
```
