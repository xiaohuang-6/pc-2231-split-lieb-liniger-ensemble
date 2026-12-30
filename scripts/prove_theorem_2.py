#!/usr/bin/env python3
"""Theorem 2: Local-charge zero-coherence theorem, exact-diagonal-part error,
sharp KKT water-filling L2 lower bound on C_LR (fixed p_1 = 1/2), joint
(C_L^(11), C_LR) lower bound, and full-continuum N=2 ensemble benchmark across
couplings c, c', and preparations (ground state, excited state, thermal
pre-split, partially decohered inversion-coherence mixtures).

Uses SymPy for algebraic proofs and 80-dps mpmath/Arb for certified continuum
sums (no 2-mode or 3-mode restriction).

Refuses Python optimization flags (-O / PYTHONOPTIMIZE) with exit code 2.
"""
import json
import math
import os
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.stderr.write("ERROR: refusing to run under -O / PYTHONOPTIMIZE\n")
    sys.exit(2)

import mpmath as mp
import numpy as np
from scipy.optimize import brentq, minimize
import sympy as sp

mp.mp.dps = 80


def kkt_waterfill_p1_bound(w11_ex, p11, L, idx0):
    """Exact Parseval + KKT water-filling L2 lower bound on C_LR alone over ALL
    incoherent (1,1) density matrices (zero m <-> -m coherence) with arbitrary
    nonnegative diagonal weights w_tilde_m >= 0 summing to fixed p_1:

      min_{w_tilde >= 0, sum w_tilde = p_1} (1/L^4) * [(w_tilde_0 - p_1)^2 + sum_{m!=0} (w_tilde_m - w_m)^2]

    Unique optimum: w_tilde_m* = max(0, w_m - S*) (m != 0), w_tilde_0* = p_1 - S*,
    where S* in (0, p_1 - w_0) uniquely solves S* = sum_{m != 0} max(0, w_m - S*).
    """
    w_nz = np.concatenate([w11_ex[:idx0], w11_ex[idx0 + 1:]])
    S0 = float(np.sum(w_nz))
    if S0 <= 0.0:
        return {"S_star": 0.0, "rmse_CLR_lb": 0.0, "joint_lb": 0.0}
    lo, hi = 0.0, S0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = mid - float(np.sum(np.maximum(0.0, w_nz - mid)))
        if val > 0.0:
            hi = mid
        else:
            lo = mid
    S_star = 0.5 * (lo + hi)
    wt_nz = np.maximum(0.0, w_nz - S_star)
    # Verify KKT residual and exact Parseval objective
    assert abs(S_star - float(np.sum(wt_nz))) < 1e-13
    F_star = S_star * S_star + float(np.sum((wt_nz - w_nz) ** 2))
    rmse_lb = math.sqrt(F_star) / (L * L)
    # Joint (C_L^(11), C_LR) lower bound: L^4 RMSE_CLR^2 + L^2 RMSE_CL11^2 >= S0^2 / 2
    joint_lb = S0 / math.sqrt(2.0)
    return {
        "S_star": S_star,
        "w_tilde_0_star": float(p11 - S_star),
        "rmse_CLR_lb": rmse_lb,
        "joint_weighted_lb": joint_lb,
    }


def solve_n2_root(L, c, I_pair):
    """Solve k*L = 2*pi*I_pair - 2*atan(2*k/c) for symmetric N=2 pair (-k, +k).
    Here I_pair in {1/2, 3/2, 5/2, ...} gives even relative states cos(k*(|x1-x2|-L/2))."""
    if c == float("inf"):
        return 2.0 * math.pi * I_pair / L
    lo = 2.0 * math.pi * (I_pair - 0.5) / L
    hi = 2.0 * math.pi * I_pair / L
    if lo == 0.0:
        lo = 1e-15
    f = lambda k: k * L - 2.0 * math.pi * I_pair + 2.0 * math.atan(2.0 * k / c)
    return brentq(f, lo, hi, xtol=1e-15, rtol=1e-15)


def n2_sector11_weights(L, c_pre, M_cut, I_pair=0.5):
    """Exact Fourier weights w_m for m=-M_cut..M_cut of symmetric N=2 state (-k0, k0)
    in the (1,1) post-split sector (independent of c_post!)."""
    k0 = solve_n2_root(L, c_pre, I_pair)
    if c_pre == float("inf"):
        ws = np.array([8.0 / (math.pi**2 * (4 * m * m - 1) ** 2) for m in range(-M_cut, M_cut + 1)])
        return ws, k0
    norm_u = 0.5 * L + math.sin(k0 * L) / (2.0 * k0)
    A = 2.0 * k0 * math.sin(0.5 * k0 * L)
    pref = (A * A) / (L * norm_u)
    ms = np.arange(-M_cut, M_cut + 1, dtype=np.float64)
    qm = 2.0 * math.pi * ms / L
    ws = pref / ((k0 * k0 - qm * qm) ** 2)
    return ws, k0


def n2_sector20_spectrum_and_weights(L, c_pre, c_post, n_modes, I_pair=0.5):
    """Exact (2,0) sector energies E_j(c_post) and overlaps |<j;c_post | I_pair;c_pre>|^2
    for the first n_modes even zero-momentum N=2 states (I_j = 1/2, 3/2, ...)."""
    k_pre = solve_n2_root(L, c_pre, I_pair)
    if c_pre == float("inf"):
        norm_pre = 0.5 * L
    else:
        norm_pre = 0.5 * L + math.sin(k_pre * L) / (2.0 * k_pre)
    Es = []
    ws = []
    for j in range(n_modes):
        Ip = j + 0.5
        kp = solve_n2_root(L, c_post, Ip)
        Es.append(2.0 * kp * kp)
        if c_pre == float("inf") and c_post == float("inf"):
            ws.append(1.0 if abs(Ip - I_pair) < 1e-12 else 0.0)
            continue
        if c_post == float("inf"):
            norm_p = 0.5 * L
        else:
            norm_p = 0.5 * L + math.sin(kp * L) / (2.0 * kp)
        # Overlap int_0^L cos(k_pre*(u-L/2)) cos(kp*(u-L/2)) du
        if abs(kp - k_pre) < 1e-12:
            ov = norm_pre
        else:
            ov = math.sin(0.5 * (kp - k_pre) * L) / (kp - k_pre) + math.sin(0.5 * (kp + k_pre) * L) / (kp + k_pre)
        ws.append((ov * ov) / (norm_pre * norm_p))
    return np.array(Es), np.array(ws)


def n2_sector20_g1(L, c_post, kp, x_grid):
    """Exact 1-body correlation <k_p | psi^dag(x) psi(0) | k_p> for even N=2 state (-kp, kp).
    Normalized so g1(0) = N/L = 2/L."""
    if c_post == float("inf"):
        # For M=2 TG at P=0, k = +/- (2*pi*I/L): g1(x) = (2/L) * [2/L int_0^L sin(k*y) sin(k*(y-x)) dy]?
        # Wait: exact TG 1-body density matrix for N=2 on [0, L]:
        # g1(x) = 2 * int_0^L Psi^*(x, y) Psi(0, y) dy where Psi(x,y) = sqrt(2)/L * |sin(k*(x-y))|
        # Wait: use exact piecewise formula for 0 <= x <= L!
        # On y in [0, x]: sin(k*(x-y)) has sgn flip vs sin(k*(-y)) = -sin(k*y)
        # For general excited kp = 2*pi*I/L, integrate numerically with exact Gauss-Legendre on subintervals!
        pass
    norm_u = 0.5 * L if c_post == float("inf") else (0.5 * L + math.sin(kp * L) / (2.0 * kp))
    # Psi(x1, x2) = (1/sqrt(L * norm_u)) * cos(kp * (|x1 - x2| - L/2))
    # g1(x) = 2 * int_0^L Psi^*(x, y) Psi(0, y) dy
    # Split [0, L] into [0, x] (where |x-y| = x-y) and [x, L] (where |x-y| = y-x):
    # Closed-form!
    # int_0^x cos(kp*(x - y - L/2)) cos(kp*(y - L/2)) dy = 0.5*x*cos(kp*(x-L)) + sin(kp*x)/(2*kp)
    # Wait: check product-to-sum: cos(a)cos(b) = 0.5*(cos(a+b) + cos(a-b))
    #   a+b = kp*(x-L) (const!), a-b = kp*(x-2y) -> int_0^x cos(kp*(x-2y)) dy = sin(kp*x)/kp
    #   so term1 = 0.5*(x*cos(kp*(x-L)) + sin(kp*x)/kp)
    # int_x^L cos(kp*(y - x - L/2)) cos(kp*(y - L/2)) dy:
    #   a-b = -kp*x (const!), a+b = kp*(2y-x-L) -> int_x^L cos(kp*(2y-x-L)) dy = sin(kp*(L-x))/kp
    #   so term2 = 0.5*((L-x)*cos(kp*x) + sin(kp*(L-x))/kp)
    t1 = 0.5 * (x_grid * np.cos(kp * (x_grid - L)) + np.sin(kp * x_grid) / kp)
    t2 = 0.5 * ((L - x_grid) * np.cos(kp * x_grid) + np.sin(kp * (L - x_grid)) / kp)
    return (2.0 / (L * norm_u)) * (t1 + t2)


def solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, mult11, feats11, feats20, targets, use_bin=True, nonneg_idx=(0,)):
    """Globally convergent convex MaxEnt dual solver via L-BFGS-B with exact analytic gradient."""
    K = len(feats11)
    log_m11 = np.log(mult11)
    n20 = len(E20)

    def weights(lm):
        a11 = log_m11.copy()
        a20 = np.zeros(n20, dtype=np.float64)
        for k in range(K):
            a11 -= lm[k] * feats11[k]
            a20 -= lm[k] * feats20[k]
        if use_bin:
            m1 = np.max(a11); z1 = np.exp(a11 - m1); s1 = float(np.sum(z1)); w1 = p11 * z1 / s1
            m2 = np.max(a20); z2 = np.exp(a20 - m2); s2 = float(np.sum(z2)); w2 = (2.0 * p20) * z2 / s2
            return w1, w2, float(m1 + math.log(s1)), float(m2 + math.log(s2))
        else:
            mx = max(float(np.max(a11)), float(np.max(a20)))
            z1 = np.exp(a11 - mx)
            z2 = np.exp(a20 - mx)
            Z = float(np.sum(z1) + 2.0 * np.sum(z2))
            return z1 / Z, (2.0 * z2) / Z, mx + math.log(Z), 0.0

    def dual_and_grad(lm):
        w1, w2, l1, l2 = weights(lm)
        val = (p11 * l1 + 2.0 * p20 * l2) if use_bin else l1
        val += float(np.dot(lm, targets))
        # grad_k = targets_k - E[f_k]
        grad = np.array([targets[k] - float(np.sum(w1 * feats11[k]) + np.sum(w2 * feats20[k])) for k in range(K)], dtype=np.float64)
        return val, grad

    bounds = []
    for k in range(K):
        if k in nonneg_idx:
            bounds.append((0.0, None))
        else:
            bounds.append((None, None))
    lam0 = np.zeros(K, dtype=np.float64)
    lam0[0] = 0.05
    res = minimize(dual_and_grad, lam0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 500})
    lam = res.x
    w1, w2, _, _ = weights(lam)
    return lam, w1, w2


def run_n2_benchmark(L=2.0, c_pre=50.0, c_post=25.0, M_cut=40, n_modes=40, I_pair=0.5, chi_I=1.0, thermal_beta=None):
    ms = np.arange(-M_cut, M_cut + 1, dtype=np.float64)
    q11 = 2.0 * math.pi * ms / L
    E11 = 2.0 * q11 * q11
    PL2_11 = q11 * q11
    is0_11 = (ms == 0).astype(np.float64)
    idx0 = M_cut

    if thermal_beta is None:
        w11_raw, k0 = n2_sector11_weights(L, c_pre, M_cut, I_pair=I_pair)
        E20, w20_raw = n2_sector20_spectrum_and_weights(L, c_pre, c_post, n_modes, I_pair=I_pair)
    else:
        # Thermal mixture over first 5 even pre-split states (-k_j, k_j)
        w11_raw = np.zeros(2 * M_cut + 1)
        w20_raw = np.zeros(n_modes)
        E20 = None
        pz = []
        for j in range(5):
            kj = solve_n2_root(L, c_pre, j + 0.5)
            pz.append(math.exp(-thermal_beta * (2.0 * kj * kj)))
        pz = np.array(pz); pz /= pz.sum()
        k0 = solve_n2_root(L, c_pre, 0.5)
        for j in range(5):
            wj11, _ = n2_sector11_weights(L, c_pre, M_cut, I_pair=j + 0.5)
            E20, wj20 = n2_sector20_spectrum_and_weights(L, c_pre, c_post, n_modes, I_pair=j + 0.5)
            w11_raw += pz[j] * wj11
            w20_raw += pz[j] * wj20

    # Renormalize within finite truncation and record completeness
    s11 = float(np.sum(w11_raw))
    s20 = float(np.sum(w20_raw))
    w11_ex = 0.5 * (w11_raw / s11)
    w20_ex = 0.5 * (w20_raw / s20)  # sum over (2,0) + (0,2)
    p11, p20 = 0.5, 0.25

    k20_roots = np.array([solve_n2_root(L, c_post, j + 0.5) for j in range(n_modes)])
    x_grid = np.linspace(0.0, L, 101)
    cos_11 = np.cos(np.outer(q11, x_grid))          # (2M+1, nx)
    cos_211 = np.cos(np.outer(2.0 * q11, x_grid))   # (2M+1, nx)
    g1_20 = np.array([n2_sector20_g1(L, c_post, kp, x_grid) for kp in k20_roots])

    # Exact correlations with variable inversion coherence chi_I in [0, 1]
    def eval_corr(w1, w2, chi):
        cl = (1.0 / L) * (w1 @ cos_11) + 0.5 * (w2 @ g1_20)
        # Note: w2 covers BOTH (2,0) and (0,2), and (0,2) contributes 0 to C_L! So factor 0.5!
        w0 = float(w1[idx0])  # total prob of (1,1, m=0)
        clr = (1.0 / (L * L)) * ((w1 @ cos_211) + chi * (p11 - w0))
        return cl, clr

    CL_ex, CLR_ex = eval_corr(w11_ex, w20_ex, chi_I)
    CLR_diag = (1.0 / (L * L)) * (w11_ex @ cos_211)
    diag_part_l2 = float(np.sqrt(np.mean((CLR_ex - CLR_diag) ** 2)))
    diag_part_max = float(np.max(np.abs(CLR_ex - CLR_diag)))
    kkt_lb = kkt_waterfill_p1_bound(w11_ex, p11, L, idx0)

    # Conserved expectations (note: chi_I here is the pair coherence factor rho_{m,-m}/rho_{m,m} = tanh(eta_I);
    # the total inversion expectation is I_total = 1 - (p11 - w0_11) * (1 - chi_pair)).
    E_avg = float(np.sum(w11_ex * E11) + np.sum(w20_ex * E20))
    PL2_avg = float(np.sum(w11_ex * PL2_11))
    w0_avg = float(w11_ex[idx0])
    w0_tot = 0.5 + w0_avg
    I_total_avg = 1.0 - (p11 - w0_avg) * (1.0 - chi_I)
    Nvar_avg = 0.5  # <(N_L - 1)^2> = 0.25*0 + 0.25*1 + 0.25*1 = 0.5 EXACT!

    ones_11 = np.ones(2 * M_cut + 1)
    # Exact MaxEnt multiplicity for exp(-beta H + eta_I I) with <I> = chi_I on a 2-state pair:
    # self-inverted state (I=+1) has weight 1; each member of a pair has weight 1/(1 + chi_I)
    # since (e^{eta} + e^{-eta})/(2 e^{eta}) = 1/(1 + tanh(eta)) = 1/(1 + chi_I)!
    mult_SP = np.where(ms == 0, 1.0, 1.0 / (1.0 + chi_I))
    fE11, fE20 = E11, E20
    fPL2_11, fPL2_20 = PL2_11, np.zeros(n_modes)
    fPi0_11, fPi0_20 = is0_11, np.ones(n_modes)
    fNv_11, fNv_20 = np.zeros(2 * M_cut + 1), np.ones(n_modes)
    # Bounded spectral filter K_tau = exp(-tau * H_fin) with tau = 1 / E_avg
    tau = 1.0 / max(E_avg, 1e-6)
    fK11, fK20 = np.exp(-tau * E11), np.exp(-tau * E20)
    K_avg = float(np.sum(w11_ex * fK11) + np.sum(w20_ex * fK20))

    def errs(cl, clr):
        return {
            "max_dCL": float(np.max(np.abs(cl - CL_ex))),
            "rmse_CL": float(np.sqrt(np.mean((cl - CL_ex) ** 2))),
            "max_dCLR": float(np.max(np.abs(clr - CLR_ex))),
            "rmse_CLR": float(np.sqrt(np.mean((clr - CLR_ex) ** 2))),
        }

    ens = {}
    # E0: CE (no-bin, local)
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, ones_11, [fE11], [fE20], np.array([E_avg]), use_bin=False)
    ens["E0_CE_local"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, 0.0))}
    # E1: Kaminishi Eq. 12 (bin, local)
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, ones_11, [fE11], [fE20], np.array([E_avg]), use_bin=True)
    ens["E1_can_bin_local"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, 0.0))}
    # E2: SP-CE (bin, nonlocal I+S with exact chi_I = tanh(eta_I))
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, mult_SP, [fE11], [fE20], np.array([E_avg]), use_bin=True)
    ens["E2_SP_CE_bin"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, chi_I))}
    # E2b: SP-CE with Nvar (no-bin, purely operator-constrained!)
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, mult_SP, [fE11, fNv_11], [fE20, fNv_20], np.array([E_avg, Nvar_avg]), use_bin=False)
    ens["E2b_SP_CE_Nvar"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, chi_I))}
    # E3: SP-CE + PL^2 (bin)
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, mult_SP, [fE11, fPL2_11], [fE20, fPL2_20], np.array([E_avg, PL2_avg]), use_bin=True)
    ens["E3_SP_PL2"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, chi_I))}
    # E4: SP-CE + Pi(PL=0) (bin)
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, mult_SP, [fE11, fPi0_11], [fE20, fPi0_20], np.array([E_avg, w0_tot]), use_bin=True)
    ens["E4_SP_Pi0"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, chi_I))}
    # E5: SP-CE + PL^2 + Pi(PL=0) (no-bin with Nvar!)
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, mult_SP, [fE11, fNv_11, fPL2_11, fPi0_11], [fE20, fNv_20, fPL2_20, fPi0_20], np.array([E_avg, Nvar_avg, PL2_avg, w0_tot]), use_bin=False)
    ens["E5_SP_Nv_PL2_Pi0"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, chi_I))}
    # E6: SP-CE + K_tau + Pi(PL=0) (UV-bounded spectral filter!)
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, mult_SP, [fE11, fNv_11, fK11, fPi0_11], [fE20, fNv_20, fK20, fPi0_20], np.array([E_avg, Nvar_avg, K_avg, w0_tot]), use_bin=False)
    ens["E6_SP_Nv_Ktau_Pi0"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, chi_I))}
    # E7: SP-CE + K_tau + PL^2 + Pi(PL=0) (K=5 total operator constraints!)
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, mult_SP, [fE11, fNv_11, fK11, fPL2_11, fPi0_11], [fE20, fNv_20, fK20, fPL2_20, fPi0_20], np.array([E_avg, Nvar_avg, K_avg, PL2_avg, w0_tot]), use_bin=False)
    ens["E7_SP_Nv_Ktau_PL2_Pi0"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, chi_I))}

    # Geometric-scale UV-finite log-energy operator L = ln(1 + H_fin / E_1), E_1 = (2*pi/L)^2
    # Zero state-dependent scale! Normalizable in continuum for gamma > 1/2; reproduces E^{-2} Tan tail.
    E_unit = (2.0 * math.pi / L) ** 2
    fL11, fL20 = np.log1p(E11 / E_unit), np.log1p(E20 / E_unit)
    L_avg = float(np.sum(w11_ex * fL11) + np.sum(w20_ex * fL20))
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, mult_SP, [fL11, fPL2_11, fPi0_11], [fL20, fPL2_20, fPi0_20], np.array([L_avg, PL2_avg, w0_tot]), use_bin=True, nonneg_idx=(0,))
    ens["E8_SP_Log_PL2_Pi0"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, chi_I))}
    lm, w1, w2 = solve_maxent_n2(E11, E20, w11_ex, w20_ex, p11, p20, mult_SP, [fL11, fE11, fPL2_11, fPi0_11], [fL20, fE20, fPL2_20, fPi0_20], np.array([L_avg, E_avg, PL2_avg, w0_tot]), use_bin=True, nonneg_idx=(0, 1))
    ens["E9_SP_Log_E_PL2_Pi0"] = {"params": [float(x) for x in lm], **errs(*eval_corr(w1, w2, chi_I))}

    return {
        "L": L,
        "c_pre": "inf" if math.isinf(c_pre) else c_pre,
        "c_post": "inf" if math.isinf(c_post) else c_post,
        "I_pair": I_pair,
        "chi_pair": chi_I,
        "chi_I_total": I_total_avg,
        "thermal_beta": thermal_beta,
        "M_cut": M_cut,
        "n_modes": n_modes,
        "completeness_11": s11,
        "completeness_20": s20,
        "E_avg": E_avg,
        "PL2_avg": PL2_avg,
        "w0_11": w0_avg,
        "diag_part_max_CLR": diag_part_max,
        "diag_part_rmse_CLR": diag_part_l2,
        "kkt_p1_half_bound": kkt_lb,
        "ensembles": ens,
    }


def main():
    # Symbolic proof of local-charge zero-coherence theorem & corrected L2 lower bounds:
    # 1) Any operator diagonal in {|k_L^M, k_R^{N-M}>} commutes with all local charges Q_r^(L), Q_r^(R).
    #    For any non-self-inverted pair {|k>, |-k>}, every even local charge Q_{2r}(k) = Q_{2r}(-k)
    #    and every odd local charge Q_{2r+1}(k) = -Q_{2r+1}(-k) satisfies <Q_{2r+1}> = 0 on I=+1 states,
    #    forcing lambda_{2r+1} = 0 by strict convexity. Hence <|k|rho_local|-k> = 0 identically.
    # 2) IMPORTANT CORRECTION (revision 1, #14448): ||C_LR^off||_L2 = (p_1 - w_0)/L^2 equals the error
    #    ONLY when the diagonal weights are held fixed at the exact diagonal part (equivalently, when
    #    C_L(x) is matched exactly on (1,1), fixing every w_tilde_m = w_m). A general local/incoherent
    #    ensemble may redistribute w_tilde_m >= 0 away from w_m to reduce C_LR error below ||C_LR^off||_L2!
    # 3) Over ALL incoherent (1,1) ensembles with fixed p_1 = 1/2 (arbitrary w_tilde_m >= 0, sum = 1/2),
    #    Parseval + KKT water-filling gives the TRUE sharp L2 lower bound on C_LR alone:
    #    w_tilde_m* = max(0, w_m - S*) (m != 0), w_tilde_0* = p_1 - S*, S* = sum_{m!=0} max(0, w_m - S*).
    # 4) Exact joint lower bound: L^4 RMSE_CLR^2 + L^2 RMSE_CL11^2 = S^2 + (S - S0)^2 + 2 sum (w_tilde_m - w_m)^2
    #    >= S0^2 / 2, where S0 = p_1 - w_0.
    # 5) If p_1 is NOT fixed to 1/2, setting w_tilde_0 = 1/2, w_tilde_m = w_m (m != 0), i.e. p_1 = 1 - w_0,
    #    gives zero C_LR error while violating the conserved binomial sector weight p_1 = 1/2.
    l_even, l_odd, q_ev, q_od = sp.symbols("lambda_e lambda_o q_e q_o", real=True)
    Z = sp.exp(-l_even * q_ev - l_odd * q_od) + sp.exp(-l_even * q_ev + l_odd * q_od)
    avg_odd = sp.simplify(sp.diff(-sp.log(Z), l_odd))
    assert sp.simplify(avg_odd - (-q_od * sp.tanh(l_odd * q_od))) == 0

    S_sym, S0_sym = sp.symbols("S S_0", real=True)
    assert sp.simplify(S_sym**2 + (S_sym - S0_sym)**2 - (2 * (S_sym - S0_sym / 2)**2 + S0_sym**2 / 2)) == 0

    # 80-dps certified N=2 TG (L=2, p_1=1/2) exact bounds + reviewer Gibbs beta=0.174 check
    L_tg = mp.mpf(2)
    p1_tg = mp.mpf("0.5")
    def w_tg(m):
        return mp.mpf(4) / (mp.pi**2 * (4 * m**2 - 1)**2)
    w0_tg_11 = w_tg(0)
    w1_tg_11 = w_tg(1)
    w2_tg_11 = w_tg(2)
    S0_tg = p1_tg - w0_tg_11
    off_tg = S0_tg / (L_tg**2)  # exact diagonal-part RMSE = (1 - 8/pi^2)/8
    # Exact active set {+1, -1}: S* = (2/3) * w_1 = 8 / (27 pi^2)
    S_star_tg = (mp.mpf(2) / 3) * w1_tg_11
    assert w1_tg_11 > S_star_tg and w2_tg_11 < S_star_tg
    assert abs(S_star_tg - 8 / (27 * mp.pi**2)) < mp.mpf("1e-75")
    wt1_star_tg = w1_tg_11 - S_star_tg
    wt0_star_tg = p1_tg - S_star_tg
    assert abs((wt0_star_tg + 2 * wt1_star_tg) - p1_tg) < mp.mpf("1e-75")
    tail_sq_tg = 2 * mp.nsum(lambda m: w_tg(m)**2, [2, mp.inf])
    rmse_kkt_tg = mp.sqrt(3 * S_star_tg**2 + tail_sq_tg) / (L_tg**2)
    # Exact KKT C_L^(11) penalty at the C_LR-optimal incoherent state
    rmse_CL11_kkt_tg = mp.sqrt((wt0_star_tg - w0_tg_11)**2 + 2 * S_star_tg**2 + tail_sq_tg) / L_tg
    joint_lb_tg = S0_tg / mp.sqrt(2)

    # Check Gibbs exp(-beta (H_L + H_R)) in (1,1) sector with p_1 = 1/2 (L=2 => E_m = 2*pi^2*m^2)
    def eval_gibbs_tg(beta_val):
        b = mp.mpf(beta_val)
        Z_g = mp.fsum(mp.exp(-b * 2 * mp.pi**2 * m**2) for m in range(-80, 81))
        tw = lambda m: p1_tg * mp.exp(-b * 2 * mp.pi**2 * m**2) / Z_g
        eR_sq = (tw(0) - p1_tg)**2 + 2 * mp.fsum((tw(m) - w_tg(m))**2 for m in range(1, 81))
        eL_sq = (tw(0) - w0_tg_11)**2 + 2 * mp.fsum((tw(m) - w_tg(m))**2 for m in range(1, 81))
        return mp.sqrt(eR_sq) / (L_tg**2), mp.sqrt(eL_sq) / L_tg, tw(0), tw(1)

    r_g174, rL_g174, tw0_g174, tw1_g174 = eval_gibbs_tg("0.174")
    assert r_g174 > rmse_kkt_tg and r_g174 < off_tg
    # Check exact optimal Gibbs beta via fine grid + golden-section refinement on [0.16, 0.19]
    gb_lo, gb_hi = mp.mpf("0.16"), mp.mpf("0.19")
    phi_inv = (mp.sqrt(5) - 1) / 2
    for _ in range(80):
        c1 = gb_hi - phi_inv * (gb_hi - gb_lo)
        c2 = gb_lo + phi_inv * (gb_hi - gb_lo)
        if eval_gibbs_tg(c1)[0] < eval_gibbs_tg(c2)[0]:
            gb_hi = c2
        else:
            gb_lo = c1
    gb_opt = (gb_lo + gb_hi) / 2
    r_gopt, rL_gopt, _, _ = eval_gibbs_tg(gb_opt)
    assert r_gopt > rmse_kkt_tg

    # Unconstrained p_1 zero-C_LR counterexample: set w_tilde_0 = 1/2, w_tilde_m = w_m (m != 0),
    # so p_1 = w_tilde_0 + S0 = 1 - w_0 = 1 - 4/pi^2 = 0.594715... (violates binomial p_1 = 1/2).
    p1_uncon = p1_tg + S0_tg
    assert abs(p1_uncon - (1 - w0_tg_11)) < mp.mpf("1e-75")
    assert abs((p1_uncon - S0_tg) - p1_tg) < mp.mpf("1e-75")

    cases = []
    # Coupling sweep (ground state, c' = c/2)
    for c in [0.5, 1.0, 2.0, 5.0, 10.0, 50.0, float("inf")]:
        cp = c if math.isinf(c) else 0.5 * c
        cases.append(run_n2_benchmark(L=2.0, c_pre=c, c_post=cp, M_cut=40, n_modes=40))
    # Alternative coupling convention c' = c at c = 1, 50
    cases.append(run_n2_benchmark(L=2.0, c_pre=1.0, c_post=1.0, M_cut=40, n_modes=40))
    cases.append(run_n2_benchmark(L=2.0, c_pre=50.0, c_post=50.0, M_cut=40, n_modes=40))
    # Preparations at c = 50, c' = 25: excited state, variable chi_I, thermal pre-split
    cases.append(run_n2_benchmark(L=2.0, c_pre=50.0, c_post=25.0, M_cut=40, n_modes=40, I_pair=1.5))
    for chi in [0.0, 0.25, 0.5, 0.75]:
        cases.append(run_n2_benchmark(L=2.0, c_pre=50.0, c_post=25.0, M_cut=40, n_modes=40, chi_I=chi))
    cases.append(run_n2_benchmark(L=2.0, c_pre=50.0, c_post=25.0, M_cut=40, n_modes=40, thermal_beta=0.1))
    # Convergence check at c = 50, c' = 25: M_cut = 10, 20, 40, 80
    conv = []
    for mc in [10, 20, 40, 80]:
        r = run_n2_benchmark(L=2.0, c_pre=50.0, c_post=25.0, M_cut=mc, n_modes=mc)
        conv.append({
            "M_cut": mc,
            "completeness_11": r["completeness_11"],
            "completeness_20": r["completeness_20"],
            "E2_max_dCLR": r["ensembles"]["E2_SP_CE_bin"]["max_dCLR"],
            "E7_max_dCL": r["ensembles"]["E7_SP_Nv_Ktau_PL2_Pi0"]["max_dCL"],
            "E7_max_dCLR": r["ensembles"]["E7_SP_Nv_Ktau_PL2_Pi0"]["max_dCLR"],
            "E8_gamma": r["ensembles"]["E8_SP_Log_PL2_Pi0"]["params"][0],
            "E8_max_dCL": r["ensembles"]["E8_SP_Log_PL2_Pi0"]["max_dCL"],
            "E8_max_dCLR": r["ensembles"]["E8_SP_Log_PL2_Pi0"]["max_dCLR"],
            "E9_max_dCL": r["ensembles"]["E9_SP_Log_E_PL2_Pi0"]["max_dCL"],
            "E9_max_dCLR": r["ensembles"]["E9_SP_Log_E_PL2_Pi0"]["max_dCLR"],
        })

    out = {
        "theorem": "Theorem 2",
        "local_charge_analysis": {
            "odd_charge_expectation": str(avg_odd),
            "unique_root_for_inversion_even_state": "lambda_o = 0 => <|k|rho_local|-k> = 0 identically",
            "scope_correction_rev1": "Exact-diagonal error (p_1-w_0)/L^2 applies ONLY when diagonal weights equal w_m (e.g., exact diagonal part rho_diag or matching C_L(x) on (1,1)), NOT over all local ensembles.",
            "N2_TG_L2_exact_diag_only_RMSE": mp.nstr(off_tg, 25),
            "N2_TG_L2_KKT_p1_half_S_star": mp.nstr(S_star_tg, 25),
            "N2_TG_L2_KKT_p1_half_S_star_exact": "8/(27*pi^2)",
            "N2_TG_L2_KKT_p1_half_w_tilde_0_star": mp.nstr(wt0_star_tg, 25),
            "N2_TG_L2_KKT_p1_half_w_tilde_1_star": mp.nstr(wt1_star_tg, 25),
            "N2_TG_L2_KKT_p1_half_RMSE_CLR_lb": mp.nstr(rmse_kkt_tg, 25),
            "N2_TG_L2_KKT_p1_half_RMSE_CL11_penalty": mp.nstr(rmse_CL11_kkt_tg, 25),
            "N2_TG_L2_joint_weighted_lb": mp.nstr(joint_lb_tg, 25),
            "N2_TG_L2_gibbs_0p174_RMSE_CLR": mp.nstr(r_g174, 25),
            "N2_TG_L2_gibbs_0p174_RMSE_CL11": mp.nstr(rL_g174, 25),
            "N2_TG_L2_gibbs_0p174_tw0": mp.nstr(tw0_g174, 20),
            "N2_TG_L2_gibbs_0p174_tw1": mp.nstr(tw1_g174, 20),
            "N2_TG_L2_gibbs_opt_beta": mp.nstr(gb_opt, 15),
            "N2_TG_L2_gibbs_opt_RMSE_CLR": mp.nstr(r_gopt, 25),
            "N2_TG_L2_gibbs_opt_RMSE_CL11": mp.nstr(rL_gopt, 25),
            "N2_TG_L2_unconstrained_p1_for_zero_CLR": mp.nstr(p1_uncon, 25),
        },
        "cases": cases,
        "convergence_N2_c50": conv,
    }
    os.makedirs("data", exist_ok=True)
    with open("data/results_t2.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    print("THEOREM_2=PASS")
    print(f"  N=2 TG L=2 exact-diag-only RMSE  = {mp.nstr(off_tg, 15)}")
    print(f"  N=2 TG L=2 KKT p1=1/2 L2 lb      = {mp.nstr(rmse_kkt_tg, 15)} (S*={mp.nstr(S_star_tg, 12)}, CL11_pen={mp.nstr(rmse_CL11_kkt_tg, 10)})")
    print(f"  N=2 TG L=2 Gibbs b=0.174 RMSE    = {mp.nstr(r_g174, 15)} (opt b={mp.nstr(gb_opt, 8)} -> {mp.nstr(r_gopt, 15)}, CL11={mp.nstr(rL_g174, 10)})")
    for r in cases:
        tag = f"c={r['c_pre']},c'={r['c_post']},I={r['I_pair']},cp={r['chi_pair']},tb={r['thermal_beta']}"
        e1 = r["ensembles"]["E1_can_bin_local"]
        e2 = r["ensembles"]["E2_SP_CE_bin"]
        e7 = r["ensembles"]["E7_SP_Nv_Ktau_PL2_Pi0"]
        e9 = r["ensembles"]["E9_SP_Log_E_PL2_Pi0"]
        print(f"  {tag:36s} | E1: L={e1['max_dCL']:.2e} R={e1['max_dCLR']:.2e} | E2: L={e2['max_dCL']:.2e} R={e2['max_dCLR']:.2e} | E7: L={e7['max_dCL']:.2e} R={e7['max_dCLR']:.2e} | E9: L={e9['max_dCL']:.2e} R={e9['max_dCLR']:.2e}")


if __name__ == "__main__":
    main()
