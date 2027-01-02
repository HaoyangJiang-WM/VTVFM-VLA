# White-Noise Prior Leakage Governs One-Step Flow-Matching Action Policies

**Theory, Causal Tests, and Closed-Form Calibration Across VLAs and Video WAMs (`66,500` Zero-Drift Closed-Loop Manipulation Rollouts: `54,500` Single-Cluster Homogeneous Linux `EGL` NVIDIA A40 Primary Rollouts + `12,000` Single-Machine Nonlinear Capacity Rollouts)**

- **Full Double-Blind Two-Column Official ICML 2027 Manuscript (compiled via `tectonic`)**: [`paper/eb2fm_icml.tex`](paper/eb2fm_icml.tex) | [`EB2FM_ICML_Paper.pdf`](EB2FM_ICML_Paper.pdf)
- **Detailed Chinese Technical & Empirical Dissection Report**: [`VTVFM_VLA_Theory_CN.pdf`](VTVFM_VLA_Theory_CN.pdf)
- **Held-Out Universality Probe Dataset (`SmolVLA LIBERO`, `14-DoF ALOHA`, `6B FastWAM`)**: [`decisive_ext/probe_leakage_universality.py`](decisive_ext/probe_leakage_universality.py) | [`results/decisive_ext/leakage_theory_probe.json`](results/decisive_ext/leakage_theory_probe.json)
- **Code-Locked 9,000-Episode Protocol & Raw Per-Episode JSONLs**: [`decisive/`](decisive/) | [`results/decisive/report.json`](results/decisive/report.json) (`protocol_hash = ef07d06ca09d22c0`)
- **Unified 66,500-Rollout Dissection (`49,500` Paired 33-Arm LIBERO + `1,800` 9-Arm 14-DoF ALOHA + `3,200` 8-Arm 6B FastWAM = `54,500` Homogeneous Linux `EGL` A40 Rollouts, plus `12,000` `N=600` Single-Machine MLP Study)**: [`decisive_ext/`](decisive_ext/) | [`results/decisive_ext/unified_report.json`](results/decisive_ext/unified_report.json)

---

## Core Theoretical & Empirical Findings (`66,500` Zero-Drift Rollouts)

1. **Universal White-Noise Prior Leakage Law (Lemma 1 & Strictly Held-Out Universality Probes)**:
   - Under an exact CFM velocity field, 1-step Euler at $t=1$ outputs the conditional mean $\mu(o) = \mathbb{E}[a \mid o]$ *independent of initial noise $x_1$*. Thus all $x_1$-sensitivity in a 1-step policy is **prior-noise leakage** $e(x_1, o)$ alongside deterministic mean bias $b(o)$.
   - Across strictly held-out observations on 450M SmolVLA (`LIBERO` $H=16$, `ALOHA` $H=50$) and frozen **6B FastWAM** ($H=32$), leakage accounts for **93.3%–99.8%** of total 1-NFE chunk roughness with roughness-to-variance ratio at **80%–96.2%** of exact finite-$H$ temporal white noise $\rho_{\mathrm{WN}}(H) = 6(H-2)/H$ (**96.2%** on 6B FastWAM: `5.409` vs. `5.625`).

2. **Causal Multi-Noise Intervention (`Euler K=8 Mean`, Zero Training, Zero Filter)**:
   - Averaging $K=8$ independent $t=1$ noise draws at fixed observation $o$ (*zero temporal filter, zero ODE steps beyond $t=1$*, explicitly collapsing cross-noise diversity) cuts closed-loop arm jerk by **43.8%–78.7%**, preserves LIBERO (`81.67%` vs. `80.87%`) and 6B FastWAM (`80.50%` vs. `80.00%`) success, and lifts 14-DoF Bimanual ALOHA `TransferCube` **3.4× from `10.0% -> 34.0%`** ($p = 3.03 \times 10^{-6}$, `-78.7%` jerk, matching 10-step Euler's `35.0%` / `-78.9%`).

3. **Closed-Form Zero-Retraining Cholesky Ridge $\lambda$-Knob & Sequence-Aware Capacity (Propositions 1 & 2)**:
   - Solving float64 Cholesky Ridge (*zero SGD iterations*, relative additivity error `4.3e-8` vs. `32%–36%` under clipped AdamW) turns $\lambda \in [0, 2]$ into a zero-retraining test-time knob across 1,500 LIBERO states: pure conditional-mean calibration `Ridge (λ=0.0) + SeqGuide` (**87.53%**, `-69.0%` jerk) and `Ridge (λ=0.5) + SeqGuide` (**88.00%**, `+7.13 pp` vs. Euler, $p = 1.95 \times 10^{-11}$, 30-task $p = 0.0017$) match `108x` larger `543K`-parameter 16-layer `LoRA-CFM + SeqGuide` (`87.00%`, $p = 0.31$) and `OFP-LoRA + SeqGuide` (`86.53%`), while closed-loop jerk grows quadratically with $\lambda$ (`4.31x` from $\lambda=1\to 2$ vs. `4.00x` theory).
   - While a 12K sequence-aware `TemporalChunkHead` recovers SmolVLA's smooth midpoint structure on held-out frames (`ratio 1.49–1.81` vs. `4.41–4.63` for pointwise linear heads) and reaches `85.27%` with `SeqGuide`, closed-form 5K mean/hybrid calibration + `SeqGuide` (`87.53%–88.00%`, $p = 0.0062$) outperforms second-order midpoint distillation without touching backbone weights (`338K GENIE-MLP` overfits by `-4.61 pp`, $p = 0.0009$).

4. **A-Priori Offline `SeqGuide` Criterion $\mathcal{C}_{\mathrm{SG}}$ (Proposition 3) & Scaling to Frozen 6B FastWAM**:
   - Without running simulation, offline $\mathcal{C}_{\mathrm{SG}} = \mathbb{E}\langle \hat{a}-a, D_2^\top D_2\hat{a}\rangle$ predicts closed-loop `SeqGuide` accuracy gains across all benchmarks (`ALOHA +7.31/+8.97 -> +16.0 pp`; `LIBERO +1.79..+5.12 -> +2.60 pp`; `6B FastWAM +0.464 -> -0.75 pp`). Pairing 7,175-parameter (`0.00012%`) $t=1$ calibration with `<0.05 ms` `SeqGuide` on frozen 6B FastWAM lifts success to **85.75%** (`+5.75 pp` vs. Euler, 40-task $p = 0.0048$, `-75.7%` jerk; all primary Holm–Bonferroni $p_{\text{Holm}} \le 0.0076$) while avoiding `ACT-EMA`'s `-26.50 pp` replanning-lag collapse.

---

## Reproducing All Probes, Statistical Audits, Figures, and Paper Builds

```bash
# 1. Verify immutable code-locked unit tests and protocol SHA256 hash (ef07d06ca09d22c0)
pytest decisive -q
python decisive/analyze.py

# 2. Run held-out universality probes & aggregate all 66,500 zero-drift closed-loop episodes
python -m decisive_ext.probe_leakage_universality --mode merge
python analyze_independent_600.py
python decisive_ext/analyze_all.py

# 3. Regenerate all vector PDF/PNG figures and compile both Official ICML 2027 & Chinese PDFs
python make_honest_icml_figures.py
python generate_icml_pdf.py
```
