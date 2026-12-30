# Proof and Quantitative Results (PC-2231)

## Setup and conventions

Following Kaminishi, Mori, Ikeda, and Ueda (`arXiv:1410.5576`, *Nature Physics* 11, 1050–1056, 2015) and Mori et al. (`arXiv:1712.08790`, *J. Phys. B* 51, 112001, 2018, Sec. 5.9.4), we set $2m = \hbar = 1$ on a ring $[0, L]$ with periodic boundary conditions and unit density $n = N/L = 1$. The symmetric/antisymmetric Bose fields are $\hat\psi_{s/a}(x) = (\hat\psi_L(x) \pm \hat\psi_R(x))/\sqrt{2}$. A pre-split state $|\Psi_0\rangle$ annihilated by $\hat\psi_a(x)$ evolves after splitting under $\hat H_{\mathrm{fin}} = \hat H_L(c') + \hat H_R(c')$, where:

$$\hat H_\alpha(c') = \int_0^L dx \left(\partial_x\hat\psi_\alpha^\dagger \partial_x\hat\psi_\alpha + c'\hat\psi_\alpha^\dagger\hat\psi_\alpha^\dagger\hat\psi_\alpha\hat\psi_\alpha\right), \qquad \alpha \in \{L, R\}.$$

We test **both** post-split coupling conventions flagged in our literature audit (`AUD-04`): $c' = c/2$ (`arXiv:1410.5576` Eq. (4)) and $c' = c$ (`arXiv:1712.08790` Sec. 5.9.3–5.9.4). The two target observables are the within-gas one-body correlation $C_L(x) = \langle \hat\psi_L^\dagger(x)\hat\psi_L(0)\rangle$ and the between-gas interference correlation $C_{LR}(x) = \langle \hat\psi_L^\dagger(x)\hat\psi_R^\dagger(0)\hat\psi_L(0)\hat\psi_R(x)\rangle$.

The exact infinite-time average is $\bar\rho = \sum_E P_E \rho_0 P_E$, where $P_E$ projects onto the full eigenspace of $\hat H_{\mathrm{fin}}$ at total energy $E$.

---

## Theorem 1 — Symmetry algebra, exact $N=2$ continuum overlaps, Tan-contact UV divergence, and TG selection rule

Verified symbolically (`SymPy 1.14.0`) and numerically at 80 decimal digits (`python-flint 0.9.0` Arb + `mpmath 1.4.1`) in `scripts/prove_theorem_1.py` (`data/results_t1.json`).

### 1A. Splitting sum rules and $\mathbb{Z}_2 \times \mathbb{Z}_2$ nonlocal projector algebra

1. **Binomial sector distribution:** For any initial state with $\hat\psi_a(x)|\Psi_0\rangle = 0$, the particle number $\hat N_L$ is binomial $B(N, 1/2)$ with $p_M = 2^{-N}\binom{N}{M}$, $\langle \hat N_L\rangle = N/2$, and $\mathrm{Var}(\hat N_L) = N/4$.
2. **Hellmann–Feynman energy-drop sum rule:** Writing $\hat\psi_L = (\hat\psi_s + \hat\psi_a)/\sqrt{2}$, $\hat\psi_R = (\hat\psi_s - \hat\psi_a)/\sqrt{2}$ and projecting onto $\hat N_a = 0$, the kinetic weight is $(1/\sqrt{2})^2 + (1/\sqrt{2})^2 = 1$ while the contact weight is $(1/\sqrt{2})^4 + (1/\sqrt{2})^4 = 1/2$. Thus for $I_2 = \int_0^L \langle \hat\psi_s^{\dagger 2}\hat\psi_s^2\rangle dx = \partial_c E_{\mathrm{GS}}(N,c)$:

$$\langle \hat H_{\mathrm{fin}}(c')\rangle = E_{\mathrm{GS}}(N, c) - \left(c - \frac{c'}{2}\right) I_2,$$

which gives energy drops $\frac{3}{4} c I_2$ for $c' = c/2$ and $\frac{1}{2} c I_2$ for $c' = c$.
3. **Nonlocal symmetry group:** On the conserved sector $N_L + N_R = N, P_{\mathrm{tot}} = 0$:
   - For $M \neq N-M$, total spatial inversion $\hat{\mathcal{I}}: \hat\psi_{L/R}(x) \mapsto \hat\psi_{L/R}(-x)$ generates $\mathbb{Z}_2$ orbits $\{|\mathbf{k}_L, \mathbf{k}_R\rangle, |-\mathbf{k}_L, -\mathbf{k}_R\rangle\}$ (size 1 or 2).
   - For $M = N-M$ (even $N$), $\hat{\mathcal{I}}$ and left-right exchange $\hat S_{LR}: \hat\psi_L \leftrightarrow \hat\psi_R$ commute and generate $\mathbb{Z}_2 \times \mathbb{Z}_2$ orbits (size 1, 2, or 4). The projectors $\hat\Pi_{\mathcal{I}}^+ = \frac{1+\hat{\mathcal{I}}}{2}$, $\hat\Pi_S^+ = \frac{1+\hat S_{LR}}{2}$, and $\hat\Pi_+ = \hat\Pi_{\mathcal{I}}^+\hat\Pi_S^+$ are idempotent and rank-1 on a generic 4-state orbit.
   - For variable inversion coherence $\langle \hat{\mathcal{I}}\rangle = \chi_{\mathrm{pair}} \in (-1,1)$ on a 2-state orbit, $\rho(\eta) = Z^{-1} e^{\eta\hat{\mathcal{I}}}$ yields $\chi_{\mathrm{pair}} = \tanh\eta$ and off-diagonal coherence $\rho_{01} = \chi_{\mathrm{pair}}/2$, reducing smoothly to the projector $\hat\Pi_{\mathcal{I}}^+$ as $\eta \to +\infty$.

### 1B. Exact $N=2$ continuum overlaps and Tan-contact UV divergence theorem

For the $N=2$ ground state with Bethe roots $\pm k_0$ solving $\tan(k_0 L/2) = c/(2k_0)$, the coordinate wavefunction is $\Psi_{\mathrm{GS}}(x_1, x_2) = (L\,\nu_0)^{-1/2} \cos(k_0(|x_1 - x_2| - L/2))$ with $\nu_0 = \frac{L}{2} + \frac{\sin(k_0 L)}{2k_0}$. Its $(1,1)$-sector Fourier amplitudes at $q_m = 2\pi m/L$ are exact:

$$c_m(k_0, L) = \frac{(-1)^m}{\sqrt{L\,\nu_0}} \frac{2k_0 \sin(k_0 L/2)}{k_0^2 - q_m^2}, \qquad w_m = |c_m|^2 = \frac{c^2 \cos^2(k_0 L/2)}{L\,\nu_0\,(q_m^2 - k_0^2)^2}.$$

Certified in 80-dps Arb/mpmath at $L=2$ for $c = 1, 10, 50$: exact Parseval $\sum_{m\in\mathbb{Z}} w_m = 1$ and the Hellmann–Feynman $(1,1)$ energy sum rule $\sum_m 2q_m^2 w_m = E_{\mathrm{GS}} - c\,\partial_c E_{\mathrm{GS}}$ hold to relative error `1.55e-76` (at $c=50$: $k_0$, $E_{\mathrm{GS}}$, $E_{11}$, $w_0$ stored to 25 digits in `data/results_t1.json`). In the Tonks–Girardeau (TG) limit $k_0 \to \pi/L$:

$$w_m^{\mathrm{TG}} = \frac{8}{\pi^2 (4m^2 - 1)^2}, \qquad w_0^{\mathrm{TG}} = \frac{8}{\pi^2} \approx 0.81056947, \qquad C_{LR}^{\mathcal{I},\mathrm{TG}}(x)\Big|_{L=2} = \frac{1 - 8/\pi^2}{8} \approx 0.02367882.$$

**Corollary (UV divergence of higher Lieb–Liniger charges):** Because $w_m \sim \mathcal{P}/m^4$ with $\mathcal{P} = c^2\cos^2(k_0 L/2)/(L\nu_0) > 0$ for every $c > 0$, the quadratic conserved operators $\hat H_{\mathrm{fin}}$ and $\hat P_L^2$ converge ($\sum m^{-2} < \infty$), whereas all higher even local charges $\hat Q_{2r}$ ($r \ge 2$) and $\hat H_L \hat H_R$ diverge as $\Lambda^{2r-3}$ (for $r=2$, $\sum_{|m|\le M} 2q_m^4 w_m \sim 4\mathcal{P} M$ as $M \to \infty$). In contrast, the geometric-scale logarithmic operator $\hat L = \ln(\mathbb{I} + \hat H_{\mathrm{fin}}/E_1)$ ($E_1 = (2\pi/L)^2$) and $\hat\Pi_{P_L=0}$ are strictly UV-finite and generate normalizable power-law ensembles $\propto (\mathbb{I} + \hat H_{\mathrm{fin}}/E_1)^{-\gamma}$ for all $\gamma > 1/2$ (finite energy for $\gamma > 3/2$).

### 1C. Exact $M=2$ TG selection rule

For any non-self-inverted $M=2$ TG state on $[0, L]$ with half-integer Bethe quantum numbers $I_1 < I_2$ ($I_1 + I_2 \neq 0$), the integrand $\Psi_{\mathbf{k}}^*(0, y)\Psi_{-\mathbf{k}}(0, y)$ expands purely into Fourier exponents $-(I_1+I_2)$, $-2I_1$, and $-2I_2$ (in units of $2\pi/L$). Since $2I_1, 2I_2$ are odd integers and $I_1+I_2 \neq 0$, none can vanish; hence $f_{\mathbf{k},-\mathbf{k}}(0) \equiv 0$ identically (verified for all 40/40 non-self-inverted pairs in $[-4.5, 4.5]$ and by symbolic integration). Because $N=3$ couples only $(1,2)$ and $(2,1)$, this forces $C_{LR}^{\mathcal{I}}(0) \equiv 0$ for $N=3$ TG, explaining the vanishing green dashed curve at $x=0$ in `arXiv:1410.5576` Fig. 3 (leaving only a small $1/c$ residual `0.002274` at $c=50$).

### 1D. Literature identity checks

SymPy and 80-dps mpmath certify `arXiv:1712.08790` Eq. (292) ($\beta_{\mathrm{eff}} = \lim_{k\to 0}\lambda_k^s/\omega_k = 2/(\rho_0 g) = 4.0$ at Fig. 5–6 parameters $\rho_0=1, g=0.5$) and `arXiv:1611.02900` Eqs. (9), (14), (25) at $r = 0.1, 0.3, 1.0$ to $< 10^{-58}$.

---

## Theorem 2 — Local-charge zero-coherence theorem, sharp KKT $L^2$ lower bound, and full-continuum $N=2$ benchmark

Implemented in `scripts/prove_theorem_2.py` (`data/results_t2.json`).

1. **Local-charge zero-coherence theorem and corrected $L^2$ lower bounds (Revision 1):**
   Consider any statistical ensemble $\rho_{\mathrm{local}} \propto \exp(-\sum_r \lambda_r^L \hat Q_r^{(L)} - \sum_r \lambda_r^R \hat Q_r^{(R)})$ generated by local/subsystem-factorized conserved charges. For any non-self-inverted pair $\{|\mathbf{k}\rangle, |-\mathbf{k}\rangle\}$, even charges agree while odd charges flip sign; on an inversion-even state $\langle \hat Q_{\mathrm{odd}}\rangle = -q_o \tanh(\lambda_o q_o) = 0 \implies \lambda_o = 0$. Therefore $\langle \mathbf{k} | \rho_{\mathrm{local}} | -\mathbf{k}\rangle = 0$ identically.
   - **Scope correction (withdrawing prior overstatement):** In the initial version we erroneously claimed that $\|C_{LR}^{\mathrm{off}}\|_{L^2} = (p_1 - w_0)/L^2$ (`0.02367882` for $N=2$ TG at $L=2$) is a sharp $L^2$ lower bound over all local ensembles. That equality holds **only** when the diagonal momentum weights are held fixed at the exact diagonal part $\rho_{\mathrm{diag}}$ (equivalently, for $N=2$, when $C_L(x)$ is matched exactly on the $(1,1)$ sector, since its Fourier modes $\frac{1}{L}\tilde w_m e^{-2\pi i m x/L}$ uniquely fix every $\tilde w_m = w_m$). A general local/incoherent ensemble can redistribute $\tilde w_m \ge 0$ away from $w_m$ to reduce $\mathrm{RMSE}_{C_{LR}}$ below $\|C_{LR}^{\mathrm{off}}\|_{L^2}$.
   - **Exact Parseval + KKT water-filling $L^2$ lower bound on $C_{LR}$ alone (fixed $p_1 = 1/2$):** For $N=2$, writing $C_{LR}^{\mathrm{local}}(x) = L^{-2}\sum_{m\in\mathbb{Z}}\tilde w_m e^{-4\pi i m x/L}$ with arbitrary nonnegative $\tilde w_m \ge 0$, $\sum_m \tilde w_m = p_1 = 1/2$ (including all local GGEs of any order), Parseval's identity gives

     $$L^4\,\mathrm{RMSE}_{C_{LR}}^2 = (\tilde w_0 - p_1)^2 + \sum_{m\neq 0}(\tilde w_m - w_m)^2 = S^2 + \sum_{m\neq 0}(\tilde w_m - w_m)^2, \qquad S = \sum_{m\neq 0}\tilde w_m.$$

     The KKT conditions yield the unique global minimum $\tilde w_m^* = \max(0, w_m - S^*)$ ($m \neq 0$), $\tilde w_0^* = p_1 - S^*$, where $S^* \in (0, p_1 - w_0)$ uniquely solves $S^* = \sum_{m\neq 0}\max(0, w_m - S^*)$. At $N=2$ TG, $L=2$ ($w_0 = 4/\pi^2$, $w_m = 4/[\pi^2(4m^2-1)^2]$), only $m = \pm 1$ are active: $S^* = \frac{2}{3}w_1 = \frac{8}{27\pi^2} \approx 0.03002109$, $\tilde w_0^* \approx 0.46997891$, $\tilde w_{\pm 1}^* = \frac{4}{27\pi^2} \approx 0.01501055$, $\tilde w_m^* = 0$ ($|m| \ge 2$, since $w_2 \approx 0.001801 < S^*$), giving the **sharp lower bound**

     $$\inf_{\tilde{\mathbf{w}} \ge 0,\,\sum\tilde w_m = 1/2} \mathrm{RMSE}_{C_{LR}} = \frac{1}{L^2}\sqrt{3(S^*)^2 + \sum_{|m|\ge 2} w_m^2} \approx 0.0130156906437.$$

     This agrees with the reviewer's counterexample: the Gibbs state $\exp(-0.174(\hat H_L + \hat H_R))$ in $(1,1)$ with $p_1 = 1/2$ achieves `RMSE_CLR = 0.0130160800494` (`+3.89e-7` above the KKT bound; optimal Gibbs $\beta = 0.1744774517$ gives `0.0130158231502`, `+1.33e-7` above the bound), both strictly below the exact-diagonal error `0.02367882`.
   - **Exact joint $(C_L^{(11)}, C_{LR})$ lower bound (fixed $p_1 = 1/2$):** Achieving the $C_{LR}$-optimal KKT weights incurs a large $(1,1)$ one-body error `RMSE_CL(11) = 0.03871241` (`0.03855061` for Gibbs $\beta = 0.174$). Setting $S_0 = p_1 - w_0 = \sum_{m\neq 0} w_m$, completing the square yields $L^4\,\mathrm{RMSE}_{C_{LR}}^2 + L^2\,\mathrm{RMSE}_{C_L^{(11)}}^2 = S^2 + (S - S_0)^2 + 2\sum_{m\neq 0}(\tilde w_m - w_m)^2 \ge S_0^2/2$, i.e. $\sqrt{L^4\,\mathrm{RMSE}_{C_{LR}}^2 + L^2\,\mathrm{RMSE}_{C_L^{(11)}}^2} \ge S_0/\sqrt{2} \approx 0.06697381$ at $N=2$ TG, $L=2$.
   - **Unconstrained-$p_1$ note:** If $p_1$ is not held at its conserved binomial value $1/2$, choosing $\tilde w_0 = 1/2$ and $\tilde w_m = w_m$ ($m \neq 0$, giving $p_1 = 1 - 4/\pi^2 \approx 0.59471527$) matches $C_{LR}$ identically at the cost of violating the conserved binomial sector weight $p_1 = 1/2$.
2. **Full-continuum $N=2$ results ($M_{\mathrm{cut}} = 40$, $n_{\mathrm{modes}} = 40$, no 2- or 3-mode restriction):**
   - `E2_SP_CE_bin` ($K=1$, $\beta$ + nonlocal $\hat\Pi_+$) reduces $\max|\Delta C_{LR}|$ over `E1_can_bin_local` by `22.4x` at $c=0.5$ (`2.51e-4` → `1.12e-5`), `22.5x` at $c=1.0$ (`8.87e-4` → `3.95e-5`), `12.0x` at $c=50$ (`2.67e-2` → `2.22e-3`), and `11.0x` at TG (`3.09e-2` → `2.80e-3`).
   - `E8_SP_Log_PL2_Pi0` ($K=3$, geometric-scale $\hat L = \ln(\mathbb{I} + \hat H_{\mathrm{fin}}/E_1)$, $\hat P_L^2$, $\hat\Pi_{P_L=0}$, nonlocal $\hat\Pi_+$) is strictly normalizable in the continuum with smooth Lagrange multipliers ($\gamma \in [3.87, 7.11]$) and achieves `max|dCL| = 4.47e-3`, `max|dCLR| = 1.15e-3` at $c=50, c'=25$ (`23.2x` reduction on $C_{LR}$).
   - `E9_SP_Log_E_PL2_Pi0` ($K=4$, adding $\hat H_{\mathrm{fin}}$ with $\beta \ge 0$, solved via globally convergent `L-BFGS-B`) reaches `1.21e-5` / `6.04e-6` at $c=1, c'=1$ and `1.55e-3` / `2.68e-4` at $c=50, c'=25$ (`99.7x` reduction on $C_{LR}$). **Important note:** at $N=2$, $E_{11} \equiv 2P_L^2$ identically inside the $(1,1)$ sector, so $(\hat H_{\mathrm{fin}}, \hat P_L^2)$ effectively decouples $\beta_{20}$ from $\beta_{11}$ (causing large $\beta_{20}$ when $c'=c$). For $N \ge 3$, $\hat H_{\mathrm{fin}}$ and $2\hat P_L^2$ are genuinely non-collinear within every split sector.
   - **Cutoff convergence ($c=50, c'=25$, $M_{\mathrm{cut}} = 10, 20, 40, 80$):** completeness rises `0.999974` → `0.99999994` in $(1,1)$ and `0.999992` → `0.99999999` in $(2,0)$; `E8` stays rock-steady ($\gamma = 4.124 \to 3.931$, `max|dCLR| = 1.02e-3 -> 1.16e-3`).
   - **Variable inversion coherence & preparations:** at $\chi_{\mathrm{pair}} = 0$, using the exact MaxEnt multiplicity $1/(1 + \chi_{\mathrm{pair}})$ makes `E2` coincide identically with `E1` (`1.99e-2` / `6.72e-3`); at thermal pre-split $\beta_0 = 0.1$, `E9` achieves `9.94e-4` / `3.71e-4` (`107x` reduction on $C_{LR}$); on the first excited state $I_{\mathrm{pair}} = 3/2$, `E9` cuts `max|dCLR|` from `1.15e-1` to `4.36e-3` (`26.4x`), while `max|dCL|` stays large (`1.94e-1`), establishing a concrete failure mode of monotone-in-energy ensembles on peaked excited states.

---

## Theorem 3 — Interacting pre-split ground state benchmarks for $N = 2, 3, 4, 5, 6$

Computed by two independent zero-warning ISO C++17 engines (`-std=c++17 -O2 -Wall -Wextra -Werror`) on Perlmutter CPU nodes (initial Slurm jobs `64171997` and `64173565`, both `RC=0`, followed by Revision 1 Slurm verification after renaming `nogo_local_*` → `diag_part_*` and applying the `beta_fit_CL` and projected-Newton patch):
- `src/split_ll_bethe.cpp` → `data/results_cpp.json`: 20 cases ($N=2,3,4$; $c=1,5,10,50,\infty$; 80-bit `long double` coordinate Bethe ansatz with exact simplex exponential integrals).
- `src/split_ll_ed.cpp` → `data/results_ed.json`: 19 cases ($N=3,4,5,6$; $c=1,2$; exact momentum-space Fock diagonalization with inversion-parity blocking).

### Cross-check & symmetry invariants (`data/cross_check.json`)

- **Exact symmetry residuals of overlaps:** Bethe (`max_inv = 1.69e-16`, `max_swap = 1.09e-19`); ED (`max_inv = 6.94e-18`, `max_swap = 3.33e-16`).
- **Independent Bethe vs ED cross-check at $c=1, c'=0.5$:**
  - $N=3$ ($I_{\max}=4$ vs $M_{\mathrm{cut}}=4$): Rayleigh–Ritz $E_{\mathrm{pre}}^{\mathrm{ED}} = 1.658600 > E_{\mathrm{pre}}^{\mathrm{Bethe}} = 1.612994$ (`+2.83%`), $|\Delta C_L(L/2)| = 4.93\times 10^{-4}$, $|\Delta C_{LR}(L/2)| = 1.00\times 10^{-4}$.
  - $N=4$ ($I_{\max}=3$ vs $M_{\mathrm{cut}}=3$): $E_{\mathrm{pre}}^{\mathrm{ED}} = 2.436351 > E_{\mathrm{pre}}^{\mathrm{Bethe}} = 2.322753$ (`+4.89%`), $|\Delta C_{LR}(L/2)| = 5.36\times 10^{-4}$.
- **$N=3$ TG selection rule:** `CLR_I(0) = -7.49e-5` (residual from truncating the $M-1=1$ intermediate basis at $I_{\max}=4$, vs exact continuum `0` in Theorem 1C).
- **Relation to `arXiv:1410.5576` ($N=3, c=50, c'=25, L=3$):** At $I_{\max}=4$ (`norm_sq = 0.99821`), `beta_eq = 0.15363` and `beta_fit_CL = 0.16000` (ratio `1.041`, vs published `0.134` / `0.145`, ratio `1.082`; dynamically flagged at `14.6%` by `AUD-03`, reflecting finite-$I_{\max}$ energy truncation). At $x = L/2$, $C_{LR}^{\mathrm{diag}} = 0.08231$, $C_{LR}^{\mathcal{I}} = 0.02923$, $C_{LR} = 0.11155$; at $x = 0$, $C_{LR}^{\mathrm{diag}} = 0.16648$, $C_{LR}^{\mathcal{I}} = 0.00227$ (small finite-$1/c$ residual).

### Distinct $\mathbb{Z}_2 \times \mathbb{Z}_2$ swap and swap-inversion coherences at $N=4$

For $N=4, L=4, c=50, c'=25$ (`I_max=3`, `norm_sq=0.98176`), the exact decomposition of $C_{LR}(L/2)$ isolates four distinct symmetry channels (zero accidental-degeneracy contribution at finite $c$):

| Case | $C_{LR}^{\mathrm{diag}}(L/2)$ | $C_{LR}^{\mathcal{I}}(L/2)$ | $C_{LR}^{S}(L/2)$ | $C_{LR}^{S\mathcal{I}}(L/2)$ | $C_{LR}^{\mathrm{acc}}(L/2)$ |
|---|---:|---:|---:|---:|---:|
| $N=4, c=50, c'=25$ | `0.06457` | `0.02757` | `0.00091` | `0.00410` | `0.00000` |
| $N=4, c=\infty$ (TG) | `0.05420` | `0.02906` | `0.00132` | `0.00511` | `-0.00044` |
| $N=4, c=50, \chi_S=0$ | `0.06457` | `0.02757` | `0.00000` | `0.00000` | `0.00000` |
| $N=4, c=50, \chi_{\mathcal{I}}=0.5$ | `0.06457` | `0.01379` | `0.00091` | `0.00205` | `0.00000` |

Notice the combined swap-inversion channel $C_{LR}^{S\mathcal{I}}(L/2) = 0.00410$ is **4.5x larger** than pure swap $C_{LR}^{S}(L/2) = 0.00091$ and vanishes identically when $\hat S_{LR}$ is dephased ($\chi_S = 0$) while $C_{LR}^{\mathcal{I}}$ stays untouched, confirming $\hat S_{LR}$ and $\hat{\mathcal{I}}$ are genuinely independent nonlocal symmetries at $N \ge 4$.

### Summary of ensemble performance across $N=2$–$6$

Comparing `E1` (local canonical, `arXiv:1410.5576` Eq. (12)) against `E2` (SP-CE, $K=1+\hat\Pi_+$), `E7` (SP-CE+`Nvar`+`Ktau`+`PL2`+`Pi0`), and `E8` (SP-Log+`PL2`+`Pi0`, $K=3+\hat\Pi_+$, zero state-dependent scales):
- **`E8`** consistently achieves the lowest interference error across almost every interacting ground-state benchmark (`0.0000`–`0.0099` across all 19 ED and 20 Bethe ground-state cases), outperforming `E1` by `3.8x` to `25x` in $\max|\Delta C_{LR}|$.
- For `E2b` (purely operator-constrained without binomial prior), replacing fixed $p_M$ with $\langle (\hat N_L - N/2)^2\rangle$ agrees with `E2` to $\sim 3\times 10^{-5}$ at $N=3, c=50$ (`0.00187` / `0.01454` vs `0.00184` / `0.01450` in `64171997`).
- Cutoff convergence between $(I_{\max}=3,4)$ at $N=3, c=50$, $(I_{\max}=2,3)$ at $N=4, c=50$ (where `I_max=2` has `norm_sq=0.9089` and triggers `AUD-10`, rising to `0.9818` at `I_max=3`), and $(M_{\mathrm{cut}}=2,3)$ at $N=5,6, c=1$ (`norm_sq = 0.99735` at $N=6, M_{\mathrm{cut}}=3$) is recorded in `data/cross_check.json`.

---

## Dynamic primary-source audit (`data/audit_report.json`)

Generated dynamically by `scripts/audit_literature.py` with zero hardcoded booleans: 10 `checked_by_calculation` entries (`4` flagged: `AUD-03` finite-$I_{\max}$ shift `14.6%` vs `arXiv:1410.5576` `0.134/0.145`; `AUD-04` coupling-ratio convention `c'/c = 0.5` in `1410.5576` vs `1.0` in `1712.08790`; `AUD-09` `N=3` $c=50$ finite-$1/c$ residual `0.002274` at $x=0$ vs exact `0` TG selection rule; `AUD-10` `N=4, c=50, I_max=2` binomial truncation `0.0332`) and 8 `manual_reading_only` entries.
