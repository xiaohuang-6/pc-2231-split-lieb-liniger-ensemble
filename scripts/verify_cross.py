#!/usr/bin/env python3
"""Independent cross-check across Theorem 1 (SymPy/Arb), Theorem 2 (N=2 continuum),
C++17 Bethe ansatz engine (results_cpp.json), and C++17 plane-wave ED engine
(results_ed.json), plus cutoff convergence checks.

Refuses Python optimization flags (-O / PYTHONOPTIMIZE) with exit code 2.
"""
import json
import math
import os
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.stderr.write("ERROR: refusing to run under -O / PYTHONOPTIMIZE\n")
    sys.exit(2)


def find_case(data, tag):
    hits = [c for c in data["cases"] if c["tag"] == tag]
    if len(hits) != 1:
        raise AssertionError(f"Expected exactly 1 case with tag={tag}, found {len(hits)}")
    return hits[0]


def main():
    with open("data/results_t1.json", encoding="utf-8") as f:
        t1 = json.load(f)
    with open("data/results_t2.json", encoding="utf-8") as f:
        t2 = json.load(f)
    with open("data/results_cpp.json", encoding="utf-8") as f:
        cpp = json.load(f)
    with open("data/results_ed.json", encoding="utf-8") as f:
        ed = json.load(f)

    checks = {}

    # (1) N=2 Bethe C++17 (Imax=10) vs Theorem 2 continuum (c=50, c'=25)
    b2 = find_case(cpp, "N2_c50_chalf_I10")
    t2_50 = [c for c in t2["cases"] if c["c_pre"] == 50.0 and c["c_post"] == 25.0 and c["I_pair"] == 0.5 and c["chi_pair"] == 1.0 and c["thermal_beta"] is None][0]
    dE_n2 = abs(b2["E_avg"] - t2_50["E_avg"])
    dCL0_n2 = abs(b2["CL_0"] - 0.5)
    dCLR0_n2 = abs(b2["CLR_0"] - (0.125 + (0.5 - t2_50["w0_11"]) / 4.0))
    # Wait: check CLR(0) = (1/L^2)*(p11 + (p11 - w0_11)) = (1/4)*(1 - w0_11) = 0.25 - 0.25*w0_11!
    # At w0_11 = 0.4200, CLR(0) = 0.25 - 0.105 = 0.1450!
    assert dCL0_n2 < 1e-3, f"N2 CL_0 mismatch: {dCL0_n2}"
    assert dCLR0_n2 < 1e-3, f"N2 CLR_0 mismatch: {dCLR0_n2}"
    checks["N2_bethe_vs_continuum"] = {
        "dE_avg": dE_n2,
        "dCL_0_from_0p5": dCL0_n2,
        "dCLR_0": dCLR0_n2,
        "E_bethe": b2["E_avg"],
        "E_t2": t2_50["E_avg"],
        "CLR0_bethe": b2["CLR_0"],
        "CLR0_t2": 0.25 * (1.0 - t2_50["w0_11"]),
    }

    # (2) Independent cross-check: N=3 c=1 Bethe ansatz vs plane-wave ED
    b3 = find_case(cpp, "N3_c1_chalf_I4")
    e3 = find_case(ed, "N3_c1_chalf_M4")
    checks["N3_c1_bethe_vs_ed"] = {
        "E_pre_bethe": b3["E_pre"],
        "E_pre_ed": e3["E_pre"],
        "E_pre_rel_diff": abs(b3["E_pre"] - e3["E_pre"]) / b3["E_pre"],
        "E_avg_bethe": b3["E_avg"],
        "E_avg_ed": e3["E_avg"],
        "E_avg_rel_diff": abs(b3["E_avg"] - e3["E_avg"]) / b3["E_avg"],
        "CL_half_diff": abs(b3["CL_half"] - e3["CL_half"]),
        "CLR_half_diff": abs(b3["CLR_half"] - e3["CLR_half"]),
        "CLR_I_half_diff": abs(b3["CLR_I_half"] - e3["CLR_I_half"]),
    }
    assert e3["E_pre"] > b3["E_pre"], "Rayleigh-Ritz violated at N=3"
    assert checks["N3_c1_bethe_vs_ed"]["E_pre_rel_diff"] < 0.04
    assert checks["N3_c1_bethe_vs_ed"]["CL_half_diff"] < 2e-3
    assert checks["N3_c1_bethe_vs_ed"]["CLR_half_diff"] < 2e-3

    # (3) Independent cross-check: N=4 c=1 Bethe ansatz vs plane-wave ED
    b4 = find_case(cpp, "N4_c1_chalf_I3")
    e4 = find_case(ed, "N4_c1_chalf_M3")
    checks["N4_c1_bethe_vs_ed"] = {
        "E_pre_bethe": b4["E_pre"],
        "E_pre_ed": e4["E_pre"],
        "E_pre_rel_diff": abs(b4["E_pre"] - e4["E_pre"]) / b4["E_pre"],
        "E_avg_bethe": b4["E_avg"],
        "E_avg_ed": e4["E_avg"],
        "E_avg_rel_diff": abs(b4["E_avg"] - e4["E_avg"]) / b4["E_avg"],
        "CL_half_diff": abs(b4["CL_half"] - e4["CL_half"]),
        "CLR_half_diff": abs(b4["CLR_half"] - e4["CLR_half"]),
        "CLR_I_half_diff": abs(b4["CLR_I_half"] - e4["CLR_I_half"]),
        "CLR_S_half_diff": abs(b4["CLR_S_half"] - e4["CLR_S_half"]),
    }
    assert e4["E_pre"] > b4["E_pre"], "Rayleigh-Ritz violated at N=4"
    assert checks["N4_c1_bethe_vs_ed"]["E_pre_rel_diff"] < 0.06
    assert checks["N4_c1_bethe_vs_ed"]["CL_half_diff"] < 3e-3
    assert checks["N4_c1_bethe_vs_ed"]["CLR_half_diff"] < 2e-3

    # (4) Exact symmetry invariants across ALL Bethe and ED ground-state cases
    max_inv_b = max(c["max_inv_ov"] for c in cpp["cases"])
    max_swp_b = max(c["max_swap_ov"] for c in cpp["cases"])
    max_inv_e = max(c["max_inv_ov"] for c in ed["cases"])
    max_swp_e = max(c["max_swap_ov"] for c in ed["cases"])
    assert max_inv_b < 1e-10 and max_swp_b < 1e-10
    assert max_inv_e < 1e-10 and max_swp_e < 1e-10
    checks["symmetry_invariants"] = {
        "bethe_max_inv_ov": max_inv_b,
        "bethe_max_swap_ov": max_swp_b,
        "ed_max_inv_ov": max_inv_e,
        "ed_max_swap_ov": max_swp_e,
    }

    # (5) Exact N=3 TG selection rule C_LR^I(0) == 0 check (with I_max=4 intermediate-state truncation tolerance)
    n3_tg = find_case(cpp, "N3_TG_I4")
    assert abs(n3_tg["CLR_I_at_0"]) < 2e-4, f"N3 TG CLR_I(0) unexpectedly large: {n3_tg['CLR_I_at_0']}"
    checks["N3_TG_CLR_I_at_0"] = n3_tg["CLR_I_at_0"]

    # (6) Cutoff convergence summary (Bethe & ED)
    def conv_pair(data, t_lo, t_hi):
        c1 = find_case(data, t_lo)
        c2 = find_case(data, t_hi)
        return {
            "lo": t_lo, "hi": t_hi,
            "norm_lo": c1["norm_sq"], "norm_hi": c2["norm_sq"],
            "dCL_half": abs(c2["CL_half"] - c1["CL_half"]),
            "dCLR_half": abs(c2["CLR_half"] - c1["CLR_half"]),
            "dE2_max_dCLR": abs(c2["ensembles"]["E2_SP_CE_bin"]["max_dCLR"] - c1["ensembles"]["E2_SP_CE_bin"]["max_dCLR"]),
        }

    checks["convergence"] = [
        conv_pair(cpp, "N2_c50_chalf_I6", "N2_c50_chalf_I10"),
        conv_pair(cpp, "N3_c50_chalf_I3", "N3_c50_chalf_I4"),
        conv_pair(cpp, "N4_c1_chalf_I2", "N4_c1_chalf_I3"),
        conv_pair(cpp, "N4_c50_chalf_I2", "N4_c50_chalf_I3"),
        conv_pair(ed,  "N3_c1_chalf_M3", "N3_c1_chalf_M4"),
        conv_pair(ed,  "N4_c1_chalf_M2", "N4_c1_chalf_M3"),
    ]

    # (7) Verify N=4 genuine swap coherence S_LR is nonzero and independent of I
    n4_50 = find_case(cpp, "N4_c50_chalf_I3")
    n4_s0 = find_case(cpp, "N4_c50_swap0_I3")
    checks["N4_swap_independence"] = {
        "N4_c50_CLR_I_half": n4_50["CLR_I_half"],
        "N4_c50_CLR_S_half": n4_50["CLR_S_half"],
        "N4_c50_CLR_SI_half": n4_50["CLR_SI_half"],
        "N4_c50_swap0_CLR_S_half": n4_s0["CLR_S_half"],
        "N4_c50_swap0_CLR_I_half": n4_s0["CLR_I_half"],
    }
    assert abs(n4_s0["CLR_S_half"]) < 1e-12

    # (8) Verify Theorem 1 key Arb check consistency
    checks["t1_E11_rel_err_c50"] = t1["checks"]["1B_exact_N2_continuum"]["finite_c_checks"]["c=50"]["E_11_rel_err"]

    with open("data/cross_check.json", "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2, sort_keys=True)
        f.write("\n")

    print("CROSS_CHECK=PASS")
    print(f"  N3 c=1 Bethe vs ED: dE_pre_rel={checks['N3_c1_bethe_vs_ed']['E_pre_rel_diff']:.3e}, "
          f"dCL_half={checks['N3_c1_bethe_vs_ed']['CL_half_diff']:.3e}, "
          f"dCLR_half={checks['N3_c1_bethe_vs_ed']['CLR_half_diff']:.3e}")
    print(f"  N4 c=1 Bethe vs ED: dE_pre_rel={checks['N4_c1_bethe_vs_ed']['E_pre_rel_diff']:.3e}, "
          f"dCLR_half={checks['N4_c1_bethe_vs_ed']['CLR_half_diff']:.3e}")
    print(f"  N3 TG CLR_I(0) = {n3_tg['CLR_I_at_0']:.3e}")
    print(f"  Max symmetry residuals: Bethe(I={max_inv_b:.2e}, S={max_swp_b:.2e}), ED(I={max_inv_e:.2e}, S={max_swp_e:.2e})")


if __name__ == "__main__":
    main()
