# Theoretical Foundations: Stochastic Bolza Variational Flow Matching for VLA Action Chunking

This document details the mathematical formulation of **VTV-FM (Scheme B)** for Vision-Language-Action (VLA) models (`SmolVLA`), addressing the domain-specific challenges of 2nd-order flow matching on robotic action chunks $x \in \mathbb{R}^{H \times D}$.

---

## 1. Dual-Time-Axis Phase Space & Product-Manifold Decoupling

Unlike image generation (which has only flow time $t \in [0, 1]$), a VLA action chunk $x_t(h)$ carries a **physical execution horizon** $h \in \{1, \dots, H\}$ and lies on a **mixed manifold**:
- Continuous joint/end-effector trajectories $x_{\text{arm}} \in \mathbb{R}^{H \times D_{\text{arm}}}$, where $C^1/C^2$ smoothness is physically desirable;
- Discrete / switching gripper commands $x_{\text{grip}} \in \mathbb{R}^{H \times D_{\text{grip}}}$ (e.g., dims `(6, 13)` in bimanual ALOHA), where inertial smoothing causes overshoot or grasp delay.

We decouple the product manifold:
- $x_{\text{grip}}$ follows 1st-order straight-line flow matching: $x_t^{\text{grip}} = (1-t)x_0^{\text{grip}} + t x_1^{\text{grip}}$, $v_t^{\text{grip}} \equiv 0$;
- $x_{\text{arm}}$ evolves in the 2nd-order phase space $(x_t, v_t)$ governed by the **Spatio-Temporal Bolza-Sobolev Variational Principle**.

---

## 2. Bolza-Sobolev Variational Bridge (Breaking $a(1)=0$)

In vanilla VTV-FM, minimizing $\frac{1}{2}\int_0^1 \|\ddot{x}_t\|_2^2 dt$ with fixed $(x_0, v_0, x_1)$ and free $v_1$ yields the natural boundary condition $a(1) = \ddot{x}_1 = 0$. In robotic manipulation, $a(1)=0$ removes terminal corrective acceleration during the critical final stage of grasping/transfer.

We introduce the **Bolza-Sobolev Action Functional** (implemented in `lerobot/src/lerobot/policies/smolvla/vtv_fm_bridge.py`):
$$\mathcal{J}[x] = \frac{1}{2}\int_0^1 \left( \|\ddot{x}_t\|_2^2 + \alpha \|\dot{x}_t\|_2^2 + \gamma \|D_h^2 x_t\|_2^2 \right) dt + \frac{\lambda}{2}\|\dot{x}_1\|_2^2$$
where $D_h^2$ is the 2nd-order finite-difference operator along physical horizon $h$, $\alpha \ge 0$ is kinetic damping, $\gamma \ge 0$ couples spatial modes along $h$, and $\lambda > 0$ penalizes terminal velocity.

Diagonalizing $S = (D_h^2)^\top D_h^2 = Q \operatorname{diag}(\mu_m) Q^\top$ gives decoupled modal frequencies $\omega_m = \sqrt{\alpha + \gamma \mu_m}$. For each mode $m$, first-order optimality $\delta \mathcal{J} = 0$ yields:
1. **Euler-Lagrange ODE**:
   $$\ddot{v}_t^{(m)} = \omega_m^2 v_t^{(m)}$$
2. **Generalized Transversality Condition**:
   $$a_m(1) = \ddot{x}_m(1) = -\lambda \, \dot{x}_m(1) = -\lambda \, v_m(1) \neq 0$$

For $\omega_m = 0$ ($\alpha=\gamma=0$), the closed-form optimal trajectory is cubic with non-zero terminal acceleration:
$$a_0 = \frac{6(2+\lambda)\Delta + 2\lambda v_0}{4+\lambda}, \qquad a_1 = \frac{-6\lambda\Delta - 4\lambda v_0}{4+\lambda}, \qquad \Delta = x_1 - x_0 - v_0$$
$$x_t = x_0 + v_0 t + a_0\left(\frac{t^2}{2} - \frac{t^3}{6}\right) + a_1\frac{t^3}{6}, \qquad v_t = v_0 + a_0\left(t - \frac{t^2}{2}\right) + a_1\frac{t^2}{2}$$
Setting $\lambda=0$ recovers $a_1 = 0$ (`a(1)=0`), whereas $\lambda > 0$ restores terminal braking/corrective control (`20.0%` $\to$ `40.0%` ALOHA success rate).

### GP-Smooth Initial Velocity Prior
Sampling i.i.d. $v_0(h)$ along horizon $h$ injects white-noise acceleration into physical time. We instead draw $v_0 = \sigma_v L_{\text{GP}} \varepsilon$, $\varepsilon \sim \mathcal{N}(0, I)$, where $L_{\text{GP}} L_{\text{GP}}^\top = K_{\text{GP}}$ is the Cholesky factor of an RBF kernel $K_{ij} = \exp(-(i-j)^2 / 2\ell^2) + 10^{-4}\delta_{ij}$ along $h$.

---

## 3. Theorem 1: Velocity Shortcut Leakage & Stochastic Bridge Resolution (Scheme B)

**Proposition (Deterministic Shortcut Identifiability).**
Under a deterministic 2nd-order bridge ($\sigma_{\text{stoch}} = 0$), $(x_t, v_t)$ is a linear system in $(x_0, x_1)$ given $v_0$:
$$\begin{pmatrix} x_t \\ v_t \end{pmatrix} = M(t)\begin{pmatrix} x_0 \\ x_1 \end{pmatrix} + N(t) v_0$$
For $t \in (0, 1)$, $M(t)$ has full rank. When $\sigma_v$ is small, $x_1$ can be inverted directly from $(x_t, v_t)$ without using the VLM visual/language conditioning $c$:
$$\mathbb{E}[x_1 \mid x_t, v_t, c] \approx \mathbb{E}[x_1 \mid x_t, v_t]$$
This causes training loss to collapse near zero while closed-loop rollout ignores vision ("blind policy").

**Scheme B Resolution (Interior Brownian-Bridge Velocity Diffusion).**
Rather than using ad-hoc `v_t-Dropout` (which distorts feature norms), we keep $x_t$ on the exact deterministic variational bridge and inject an **interior GP-correlated Brownian bridge** solely into the velocity channel:
$$\tilde{v}_t = v_t^{\text{VTV}} + \sigma_{\text{stoch}}\sqrt{t(1-t)}\,\varepsilon_{\text{GP}}, \qquad \varepsilon_{\text{GP}} \sim \mathcal{N}(0, K_{\text{GP}})$$
This satisfies three properties:
1. **Boundary Exactness**: $\sqrt{t(1-t)} = 0$ at $t \in \{0, 1\}$, preserving $v_0$ and the Bolza transversality condition;
2. **Shortcut Elimination**: $\varepsilon_{\text{GP}}$ adds an independent latent degree of freedom orthogonal to $(x_0, x_1)$, making $(x_t, \tilde{v}_t) \mapsto x_1$ non-invertible and forcing the network to maximize $I(x_1; c \mid x_t, \tilde{v}_t)$;
3. **Unbiased Variational Drift**: $\mathbb{E}[\tilde{v}_t \mid x_0, v_0, x_1] = v_t^{\text{VTV}}$, so deterministic ODE inference remains aligned with the optimal variational drift.

---

## 4. Theorem 2: $x_1$-Reparameterization & Scale-Invariant Receding-Horizon Re-Anchoring

Because acceleration errors integrate twice ($\iint \epsilon_a dt^2$), predicting $a_t$ directly amplifies $t \approx 0$ errors. Instead, the network predicts $\hat{x}_1(x_t, \tilde{v}_t, t, c)$ (`vtv_pred_type="x1"`), and at inference step $t$ with remaining interval $\tau = 1 - t$, we re-solve the Bolza variational problem on $[t, 1]$ using rescaled time $u = (s-t)/\tau \in [0, 1]$:
$$\frac{1}{2}\int_t^1 \|\ddot{x}_s\|^2 ds + \frac{\lambda}{2}\|\dot{x}_1\|^2 = \frac{1}{\tau^3}\left(\frac{1}{2}\int_0^1 \|x''_u\|^2 du + \frac{\lambda \tau}{2}\|x'_1\|^2\right)$$
Thus the effective terminal weight scales as $\lambda_{\text{eff}}(\tau) = \lambda \tau$, yielding a closed-form analytic step update (`modeling_smolvla.py` L960–992) with **zero RK2/Heun double-forward overhead** (+4.7% latency over 1st-order SmolVLA at $N=5$).
