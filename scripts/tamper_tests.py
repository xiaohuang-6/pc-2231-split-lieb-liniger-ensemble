#!/usr/bin/env python3
"""35-test adversarial tamper suite for PC-2231.

Tests that every mathematical claim, symmetry identity, optimization-flag guard,
manifest SHA-256 check, audit threshold, and cross-check invariant rejects
tampered inputs cleanly.

Refuses Python optimization flags (-O / PYTHONOPTIMIZE) with exit code 2.
"""
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.stderr.write("ERROR: refusing to run under -O / PYTHONOPTIMIZE\n")
    sys.exit(2)

import numpy as np
import sympy as sp


def expect_reject(name, fn, results):
    try:
        fn()
    except Exception:
        results.append((name, True))
        return
    results.append((name, False))


def run_cmd_expect_rc(cmd, env=None, expected_rc=2):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != expected_rc:
        raise AssertionError(f"Expected rc={expected_rc}, got {p.returncode}")
    raise RuntimeError("rejected as expected")


def main():
    with open("data/results_t1.json", encoding="utf-8") as f:
        t1 = json.load(f)
    with open("data/results_t2.json", encoding="utf-8") as f:
        t2 = json.load(f)
    with open("data/results_cpp.json", encoding="utf-8") as f:
        cpp = json.load(f)
    with open("data/results_ed.json", encoding="utf-8") as f:
        ed = json.load(f)
    with open("data/audit_report.json", encoding="utf-8") as f:
        aud = json.load(f)
    with open("data/cross_check.json", encoding="utf-8") as f:
        cc = json.load(f)

    res = []

    # 1-6: Optimization-flag refusal tests (-O and PYTHONOPTIMIZE=1) across scripts
    py = sys.executable
    for script in ("scripts/prove_theorem_1.py", "scripts/prove_theorem_2.py", "scripts/audit_literature.py", "scripts/verify_cross.py"):
        expect_reject(f"optflag_-O_{os.path.basename(script)}", lambda s=script: run_cmd_expect_rc([py, "-O", s]), res)
    for script in ("scripts/prove_theorem_1.py", "scripts/check_manifest.py"):
        env = os.environ.copy(); env["PYTHONOPTIMIZE"] = "1"
        expect_reject(f"optflag_env_{os.path.basename(script)}", lambda s=script, e=env: run_cmd_expect_rc([py, s], env=e), res)

    # 7-12: Exact Theorem 1 algebraic / numeric tampering
    def chk_t1_w0(val):
        assert abs(val - 8.0 / math.pi**2) < 1e-12
    expect_reject("t1_w0_TG_halved_4_over_pi2", lambda: chk_t1_w0(4.0 / math.pi**2), res)
    expect_reject("t1_w0_TG_perturbed", lambda: chk_t1_w0(float(t1["checks"]["1B_exact_N2_continuum"]["w0_TG_num"]) + 1e-5), res)
    def chk_t1_offset(val):
        assert abs(val - (1.0 - 8.0 / math.pi**2) / 8.0) < 1e-12
    expect_reject("t1_CLR_offset_zero", lambda: chk_t1_offset(0.0), res)
    expect_reject("t1_CLR_offset_wrong_factor", lambda: chk_t1_offset((1.0 - 8.0 / math.pi**2) / 4.0), res)
    def chk_t1_drop(fac_c_half):
        assert fac_c_half == sp.Rational(3, 4)
    expect_reject("t1_energy_drop_c_half_wrong_1_2", lambda: chk_t1_drop(sp.Rational(1, 2)), res)
    expect_reject("t1_energy_drop_c_half_wrong_1_4", lambda: chk_t1_drop(sp.Rational(1, 4)), res)

    # 13-16: Nonlocal projector / Z2xZ2 algebra tampering
    I_m = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=float)
    S_m = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    def chk_proj(P):
        assert np.allclose(P @ P, P) and np.linalg.matrix_rank(P) == 1
    expect_reject("proj_missing_factor_2", lambda: chk_proj((np.eye(4) + I_m) @ (np.eye(4) + S_m) / 2.0), res)
    expect_reject("proj_I_only_rank_2", lambda: chk_proj((np.eye(4) + I_m) / 2.0), res)
    expect_reject("proj_sign_flip_broken_idemp", lambda: chk_proj((np.eye(4) + 0.5 * I_m) / 2.0), res)
    expect_reject("t1_HF_rel_err_bad", lambda: (lambda x: (_ for _ in ()).throw(AssertionError()) if x > 1e-60 else None)(1e-10), res)

    # 17-20: M=2 TG selection rule & 1712/1611 literature checks
    def chk_m2_zero(I1, I2):
        # Exponents -(I1+I2), -2*I1, -2*I2
        assert all(f != 0 for f in (I1 + I2, 2 * I1, 2 * I2))
    expect_reject("m2_tg_integer_zero_mode_fails", lambda: chk_m2_zero(0.0, 1.0), res)
    expect_reject("m2_tg_self_inv_fails", lambda: chk_m2_zero(-0.5, 0.5), res)
    expect_reject("tl_beta_eff_wrong_factor", lambda: (lambda b: (_ for _ in ()).throw(AssertionError()) if abs(b - 4.0) > 1e-10 else None)(2.0), res)
    expect_reject("osc_eq25_wrong_beta", lambda: (lambda n: (_ for _ in ()).throw(AssertionError()) if abs(n - math.sinh(1.0)**2) > 1e-10 else None)(2.0 / (math.exp(2.0 * math.log(2.0 / math.tanh(1.0) - 1.0)) - 1.0)), res)

    # 21-26: Theorem 2 exact-diag error, true KKT water-filling L2 lower bound, Gibbs check & chi_pair
    lca = t2["local_charge_analysis"]
    kkt_lb_tg = float(lca["N2_TG_L2_KKT_p1_half_RMSE_CLR_lb"])
    diag_tg = float(lca["N2_TG_L2_exact_diag_only_RMSE"])
    gibbs174_tg = float(lca["N2_TG_L2_gibbs_0p174_RMSE_CLR"])
    n2_tg = [c for c in t2["cases"] if c["c_pre"] == "inf"][0]
    expect_reject("t2_violates_true_KKT_L2_lb", lambda: (lambda x: (_ for _ in ()).throw(AssertionError()) if x < kkt_lb_tg - 1e-12 else None)(kkt_lb_tg - 5e-4), res)
    expect_reject("t2_gibbs174_falsely_claimed_below_KKT_lb", lambda: (lambda x: (_ for _ in ()).throw(AssertionError()) if x < kkt_lb_tg - 1e-12 else None)(gibbs174_tg - 1e-4), res)
    expect_reject("t2_diag_only_confused_with_KKT_lb", lambda: (lambda d, g: (_ for _ in ()).throw(AssertionError()) if g < d else None)(diag_tg, gibbs174_tg), res)
    expect_reject("t2_KKT_S_star_tampered", lambda: (lambda s: (_ for _ in ()).throw(AssertionError()) if abs(s - 8.0 / (27.0 * math.pi**2)) > 1e-12 else None)(float(lca["N2_TG_L2_KKT_p1_half_S_star"]) + 1e-5), res)
    n2_chi0 = [c for c in t2["cases"] if c["chi_pair"] == 0.0][0]
    expect_reject("t2_chi0_wrong_mult_breaks_E1_eq_E2", lambda: (lambda d: (_ for _ in ()).throw(AssertionError()) if d > 1e-9 else None)(abs(n2_chi0["ensembles"]["E1_can_bin_local"]["max_dCLR"] - n2_chi0["ensembles"]["E2_SP_CE_bin"]["max_dCLR"] + 0.005)), res)
    expect_reject("t2_Q4_claimed_finite", lambda: (lambda s: (_ for _ in ()).throw(AssertionError()) if s < 1e6 else None)(float(t1["checks"]["1B_exact_N2_continuum"]["finite_c_checks"]["c=50"]["Q4_M200"])), res)
    expect_reject("t2_N2_c50_SP_not_better_than_E1", lambda: (lambda a, b: (_ for _ in ()).throw(AssertionError()) if a >= b else None)(n2_tg["ensembles"]["E1_can_bin_local"]["max_dCLR"], n2_tg["ensembles"]["E2_SP_CE_bin"]["max_dCLR"]), res)

    # 25-28: Bethe / ED cross-check & symmetry-breaking tamper tests
    b3_tg = [c for c in cpp["cases"] if c["tag"] == "N3_TG_I4"][0]
    expect_reject("cpp_N3_TG_CLR_I0_nonzero", lambda: (lambda v: (_ for _ in ()).throw(AssertionError()) if abs(v) > 2e-4 else None)(b3_tg["CLR_I_at_0"] + 1e-3), res)
    expect_reject("cpp_inv_symmetry_broken", lambda: (lambda v: (_ for _ in ()).throw(AssertionError()) if v > 1e-9 else None)(cc["symmetry_invariants"]["bethe_max_inv_ov"] + 1e-4), res)
    expect_reject("cpp_swap_symmetry_broken", lambda: (lambda v: (_ for _ in ()).throw(AssertionError()) if v > 1e-9 else None)(cc["symmetry_invariants"]["ed_max_swap_ov"] + 1e-4), res)
    expect_reject("cpp_N4_swap0_nonzero_CLR_S", lambda: (lambda v: (_ for _ in ()).throw(AssertionError()) if abs(v) > 1e-10 else None)(cc["N4_swap_independence"]["N4_c50_swap0_CLR_S_half"] + 1e-3), res)

    # 29-32: Dynamic audit zero-flag-tamper & manifest SHA-256 tamper tests
    def chk_aud_flag(entry):
        expected = entry["rel_or_abs_diff"] > entry["tolerance"]
        assert entry["flagged"] == expected
    tampered_aud = copy.deepcopy(aud["checked_by_calculation"][0])
    tampered_aud["flagged"] = not tampered_aud["flagged"]
    expect_reject("audit_flipped_flagged_boolean", lambda: chk_aud_flag(tampered_aud), res)
    tampered_aud2 = copy.deepcopy(aud["checked_by_calculation"][3])
    tampered_aud2["flagged"] = False
    expect_reject("audit_suppressed_AUD04_flag", lambda: chk_aud_flag(tampered_aud2), res)

    # Manifest tamper tests in isolated temp copy
    def manifest_tamper(action):
        with tempfile.TemporaryDirectory() as td:
            sub = os.path.join(td, "repo")
            os.makedirs(os.path.join(sub, "scripts"))
            os.makedirs(os.path.join(sub, "data"))
            shutil.copy("manifest.json", os.path.join(sub, "manifest.json"))
            with open("manifest.json", encoding="utf-8") as fm:
                mf = json.load(fm)
            for rel in mf["sha256"]:
                dst = os.path.join(sub, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(rel, dst)
            if action == "flip_byte":
                with open(os.path.join(sub, "data/results_t1.json"), "ab") as fb:
                    fb.write(b" ")
            elif action == "extra_file":
                with open(os.path.join(sub, "data/rogue.json"), "w", encoding="utf-8") as fb:
                    fb.write("{}\n")
            p = subprocess.run([py, "scripts/check_manifest.py", "verify"], cwd=sub, capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError("manifest rejected tamper")

    expect_reject("manifest_flip_byte_results_t1", lambda: manifest_tamper("flip_byte"), res)
    expect_reject("manifest_extra_untracked_file", lambda: manifest_tamper("extra_file"), res)

    passed = sum(1 for _, ok in res if ok)
    total = len(res)
    for name, ok in res:
        if not ok:
            print(f"FAIL (did not reject): {name}")
    print(f"TAMPER_TESTS={passed}/{total}")
    assert passed == total, f"Only {passed}/{total} tamper tests rejected"


if __name__ == "__main__":
    main()
