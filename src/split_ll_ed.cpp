// Production ISO C++17 Exact Plane-Wave Fock-Space ED engine for the coherently split
// 1D Lieb-Liniger Bose gas (PC-2231) — independent cross-check of Bethe ansatz AND
// extension to N = 5, 6 at moderate interaction (including arXiv:1712.08790 Fig. 7:
// N = 6, rho_0 = 1, c = 1, L = 6).
//
// Zero external dependencies; compiles cleanly with -std=c++17 -O2 -Wall -Wextra -Werror.
// Implements:
//   - Exact momentum-space bosonic Fock basis with mode cutoff |m| <= M_cut
//   - Exact Jacobi/Householder symmetric eigensolver (no LAPACK dependency!)
//   - Exact coherent split map psi_s = (psi_L + psi_R)/sqrt(2) on Fock states
//   - Exact energy-block infinite-time average rho_bar = sum_E P_E rho_0 P_E
//   - Exact decomposition of C_LR(x) into diag, I, S, S*I, and accidental coherences
//   - Nested few-parameter nonlocal statistical ensembles (E0..E7)
//   - Multiple preparations: GS, first even excited state, thermal pre-split,
//     partially decohered I-coherence (chi_I), and (for even N) swap-broken (chi_S).
#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

static constexpr double PI = 3.141592653589793238462643383279502884;

// ---------- Symmetric dense eigensolver (Householder tridiagonal + implicit QL) ----------
// Returns eigenvalues ascending in `evals`, eigenvectors as columns of `evecs` (row-major n x n: evecs[r*n + c]).
static void symeig_jacobi_or_trid(const std::vector<double>& A_in, int n,
                                  std::vector<double>& evals, std::vector<double>& evecs) {
    evecs.assign(n * n, 0.0);
    for (int i = 0; i < n; ++i) evecs[i * n + i] = 1.0;
    if (n == 0) { evals.clear(); return; }
    if (n == 1) { evals = {A_in[0]}; return; }

    std::vector<double> A = A_in;
    std::vector<double> d(n, 0.0), e(n, 0.0);
    // Householder reduction to tridiagonal form (tred2)
    for (int i = n - 1; i >= 1; --i) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += std::fabs(A[i * n + k]);
            if (scale == 0.0) {
                e[i] = A[i * n + l];
            } else {
                for (int k = 0; k <= l; ++k) {
                    A[i * n + k] /= scale;
                    h += A[i * n + k] * A[i * n + k];
                }
                double f = A[i * n + l];
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                A[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; ++j) {
                    A[j * n + i] = A[i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; ++k) g += A[j * n + k] * A[i * n + k];
                    for (int k = j + 1; k <= l; ++k) g += A[k * n + j] * A[i * n + k];
                    e[j] = g / h;
                    f += e[j] * A[i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) {
                    f = A[i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; ++k)
                        A[j * n + k] -= (f * e[k] + g * A[i * n + k]);
                }
            }
        } else {
            e[i] = A[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        int l = i - 1;
        if (d[i] != 0.0) {
            for (int j = 0; j <= l; ++j) {
                double g = 0.0;
                for (int k = 0; k <= l; ++k) g += A[i * n + k] * A[k * n + j];
                for (int k = 0; k <= l; ++k) A[k * n + j] -= g * A[k * n + i];
            }
        }
        d[i] = A[i * n + i];
        A[i * n + i] = 1.0;
        for (int j = 0; j <= l; ++j) A[j * n + i] = A[i * n + j] = 0.0;
    }
    // Note: A now holds eigenvectors Q (columns). Copy to evecs.
    evecs = A;
    // Implicit QL algorithm with shifts (tql2)
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; ++m) {
                double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (iter++ >= 100) break;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; --i) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = std::hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    for (int k = 0; k < n; ++k) {
                        double tv = evecs[k * n + (i + 1)];
                        evecs[k * n + (i + 1)] = s * evecs[k * n + i] + c * tv;
                        evecs[k * n + i] = c * evecs[k * n + i] - s * tv;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }
    // Sort eigenvalues ascending
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return d[a] < d[b]; });
    evals.resize(n);
    std::vector<double> ev_sorted(n * n);
    for (int col = 0; col < n; ++col) {
        evals[col] = d[perm[col]];
        for (int row = 0; row < n; ++row)
            ev_sorted[row * n + col] = evecs[row * n + perm[col]];
    }
    evecs.swap(ev_sorted);
}

static bool solve_linear(std::vector<double> A, std::vector<double> b, std::vector<double>& x, int n) {
    x.assign(n, 0.0);
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::fabs(A[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::fabs(A[r * n + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-20) return false;
        if (piv != col) {
            for (int j = col; j < n; ++j) std::swap(A[col * n + j], A[piv * n + j]);
            std::swap(b[col], b[piv]);
        }
        double diag = A[col * n + col];
        for (int r = col + 1; r < n; ++r) {
            double f = A[r * n + col] / diag;
            A[r * n + col] = 0.0;
            for (int j = col + 1; j < n; ++j) A[r * n + j] -= f * A[col * n + j];
            b[r] -= f * b[col];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double s = b[r];
        for (int j = r + 1; j < n; ++j) s -= A[r * n + j] * x[j];
        x[r] = s / A[r * n + r];
    }
    return true;
}

// ---------- Fock state representation ----------
// Store sorted tuple of mode indices m_1 <= m_2 <= ... <= m_M (in [-Mcut, Mcut]).
struct FockBasis {
    int M;
    int P_int;
    int Mcut;
    int n_modes; // 2*Mcut + 1
    std::vector<std::vector<int>> occ; // occ[s][idx] for idx = m + Mcut
    std::map<std::vector<int>, int> occ_map;
    std::vector<int> inv_idx; // index of inverted Fock state
};

static FockBasis build_fock_sector(int M, int P_int, int Mcut) {
    FockBasis fb;
    fb.M = M; fb.P_int = P_int; fb.Mcut = Mcut; fb.n_modes = 2 * Mcut + 1;
    std::vector<int> cur(fb.n_modes, 0);
    auto dfs = [&](auto&& self, int idx, int rem, int psum) -> void {
        if (idx == fb.n_modes - 1) {
            int m = idx - Mcut;
            if (rem >= 0 && psum + rem * m == P_int) {
                cur[idx] = rem;
                fb.occ_map[cur] = static_cast<int>(fb.occ.size());
                fb.occ.push_back(cur);
            }
            return;
        }
        int m = idx - Mcut;
        // Pruning bounds on achievable momentum with remaining particles in [m+1, Mcut]
        int max_m = Mcut;
        int min_m = m + 1;
        for (int n_here = 0; n_here <= rem; ++n_here) {
            int r2 = rem - n_here;
            int p2 = psum + n_here * m;
            if (p2 + r2 * min_m <= P_int && p2 + r2 * max_m >= P_int) {
                cur[idx] = n_here;
                self(self, idx + 1, r2, p2);
            }
        }
    };
    if (M == 0) {
        if (P_int == 0) {
            fb.occ_map[cur] = 0;
            fb.occ.push_back(cur);
        }
    } else {
        dfs(dfs, 0, M, 0);
    }
    int ns = static_cast<int>(fb.occ.size());
    fb.inv_idx.assign(ns, -1);
    if (P_int == 0) {
        for (int i = 0; i < ns; ++i) {
            std::vector<int> inv(fb.n_modes);
            for (int idx = 0; idx < fb.n_modes; ++idx) inv[idx] = fb.occ[i][fb.n_modes - 1 - idx];
            fb.inv_idx[i] = fb.occ_map.at(inv);
        }
    }
    return fb;
}

// Build real symmetric Lieb-Liniger Hamiltonian in momentum Fock basis:
// H = sum_m (2*pi*m/L)^2 n_m + (c/L) * sum_{m1+m2 = m3+m4} a_{m1}^dag a_{m2}^dag a_{m3} a_{m4}
static std::vector<double> build_H(const FockBasis& fb, double L, double c) {
    int ns = static_cast<int>(fb.occ.size());
    std::vector<double> H(ns * ns, 0.0);
    double k_unit = 2.0 * PI / L;
    double g_L = c / L;
    int nm = fb.n_modes;
    std::vector<int> tmp(nm);
    for (int j = 0; j < ns; ++j) {
        const auto& o = fb.occ[j];
        double kin = 0.0;
        for (int idx = 0; idx < nm; ++idx) {
            if (o[idx]) {
                double m = double(idx - fb.Mcut);
                kin += (k_unit * m) * (k_unit * m) * double(o[idx]);
            }
        }
        H[j * ns + j] += kin;
        if (fb.M < 2 || c == 0.0) continue;
        // Apply a_{i4}, a_{i3}, then a_{i2}^dag, a_{i1}^dag with i1 + i2 == i3 + i4
        for (int i3 = 0; i3 < nm; ++i3) {
            if (o[i3] == 0) continue;
            for (int i4 = 0; i4 < nm; ++i4) {
                if (o[i4] == 0) continue;
                int f_ann = (i3 == i4) ? (o[i3] * (o[i3] - 1)) : (o[i3] * o[i4]);
                if (f_ann == 0) continue;
                tmp = o;
                tmp[i3]--; tmp[i4]--;
                int s = i3 + i4;
                for (int i1 = 0; i1 < nm; ++i1) {
                    int i2 = s - i1;
                    if (i2 < 0 || i2 >= nm) continue;
                    int c1 = tmp[i1] + 1;
                    int c2 = (i1 == i2) ? (tmp[i1] + 2) : (tmp[i2] + 1);
                    tmp[i1]++; tmp[i2]++;
                    auto it = fb.occ_map.find(tmp);
                    if (it != fb.occ_map.end()) {
                        H[it->second * ns + j] += g_L * std::sqrt(double(f_ann * c1 * c2));
                    }
                    tmp[i1]--; tmp[i2]--;
                }
            }
        }
    }
    return H;
}

// ---------- Sector eigen-system with exact inversion-parity diagonalization ----------
struct EigSector {
    int M;
    int P_int;
    FockBasis fb;
    int dim;
    std::vector<double> evals;
    std::vector<double> evecs; // columns = eigenstates in Fock basis (real!)
    std::vector<double> inv_sign; // only meaningful for P_int == 0 (+1 or -1)
    std::vector<int> inv_partner; // for P_int != 0, index in opposite-P sector (or same)
};

// Diagonalize H in (M, P_int); for P_int == 0 block-diagonalize by inversion parity (+1 / -1)
// so that EVERY eigenstate has exact definite parity and ZERO accidental mixing!
static EigSector diag_sector(int M, int P_int, int Mcut, double L, double c) {
    EigSector es;
    es.M = M; es.P_int = P_int;
    es.fb = build_fock_sector(M, P_int, Mcut);
    int n = static_cast<int>(es.fb.occ.size());
    es.dim = n;
    if (n == 0) return es;
    auto H = build_H(es.fb, L, c);
    if (P_int != 0) {
        symeig_jacobi_or_trid(H, n, es.evals, es.evecs);
        es.inv_sign.assign(n, 0.0);
        return es;
    }
    // Build orthonormal I = +1 and I = -1 basis vectors for P_int == 0
    std::vector<std::vector<std::pair<int, double>>> basis_p, basis_m;
    for (int i = 0; i < n; ++i) {
        int j = es.fb.inv_idx[i];
        if (i == j) {
            basis_p.push_back({{i, 1.0}});
        } else if (i < j) {
            double s = 1.0 / std::sqrt(2.0);
            basis_p.push_back({{i, s}, {j, s}});
            basis_m.push_back({{i, s}, {j, -s}});
        }
    }
    es.evals.clear();
    es.inv_sign.clear();
    es.evecs.assign(n * n, 0.0);
    int col_out = 0;
    auto solve_par = [&](const std::vector<std::vector<std::pair<int, double>>>& bvec, double sgn) {
        int d = static_cast<int>(bvec.size());
        if (d == 0) return;
        std::vector<double> Hp(d * d, 0.0);
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b) {
                double val = 0.0;
                for (const auto& pa : bvec[a])
                    for (const auto& pb : bvec[b])
                        val += pa.second * pb.second * H[pa.first * n + pb.first];
                Hp[a * d + b] = val;
            }
        std::vector<double> ev, ec;
        symeig_jacobi_or_trid(Hp, d, ev, ec);
        for (int c_i = 0; c_i < d; ++c_i) {
            es.evals.push_back(ev[c_i]);
            es.inv_sign.push_back(sgn);
            for (int a = 0; a < d; ++a) {
                double coef = ec[a * d + c_i];
                for (const auto& pa : bvec[a])
                    es.evecs[pa.first * n + col_out] += coef * pa.second;
            }
            ++col_out;
        }
    };
    solve_par(basis_p, +1.0);
    solve_par(basis_m, -1.0);
    // Sort combined eigenstates by energy
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return es.evals[a] < es.evals[b]; });
    std::vector<double> e2(n), s2(n), v2(n * n);
    for (int col = 0; col < n; ++col) {
        e2[col] = es.evals[perm[col]];
        s2[col] = es.inv_sign[perm[col]];
        for (int r = 0; r < n; ++r) v2[r * n + col] = es.evecs[r * n + perm[col]];
    }
    es.evals.swap(e2); es.inv_sign.swap(s2); es.evecs.swap(v2);
    return es;
}

// Compute exact split amplitudes C(sL, sR) for a given pre-split state vector psi0 (in (N, 0) Fock basis)
// For a Fock basis state |n_L> |n_R> with n_L + n_R = n_tot,
// <n_L, n_R | split(n_tot)> = 2^{-N/2} * prod_m sqrt(C(n_tot[m], n_L[m]))!
static void compute_log_fact(std::vector<double>& lf, int maxn) {
    lf.assign(maxn + 1, 0.0);
    for (int i = 1; i <= maxn; ++i) lf[i] = lf[i - 1] + std::log(double(i));
}

// ---------- Case runner ----------
struct PairEntry {
    int M;
    int P_int;   // P_L integer
    int aL;      // eigenstate index in sector (M, P_int)
    int aR;      // eigenstate index in sector (N-M, -P_int)
    double E;
    double PL;
    bool self_inv;
    int inv_idx = -1;
    int swap_idx = -1;
    int si_idx = -1;
    double amp = 0.0;
};

struct EnsResult {
    std::vector<double> params;
    double max_dCL;
    double rmse_CL;
    double max_dCLR;
    double rmse_CLR;
};

static void run_ed_case(const std::string& tag, int N, double L, double c_pre, double c_post, int Mcut,
                        int pre_state_idx, double thermal_beta, double chi_I, double chi_S,
                        int Pmax, std::ostream& out, bool& first_case) {
    std::vector<double> lf;
    compute_log_fact(lf, N + 4);
    int nm = 2 * Mcut + 1;
    double k_unit = 2.0 * PI / L;

    // Pre-split (N, 0) diagonalization
    EigSector pre = diag_sector(N, 0, Mcut, L, c_pre);
    // Find even-parity pre-split eigenstates (inv_sign > 0)
    std::vector<int> even_idx;
    for (int i = 0; i < pre.dim; ++i)
        if (pre.inv_sign[i] > 0.0) even_idx.push_back(i);

    std::vector<std::pair<double, std::vector<double>>> pre_states;
    double E_pre = 0.0;
    if (thermal_beta > 0.0) {
        int nuse = std::min(5, static_cast<int>(even_idx.size()));
        double Z = 0.0;
        double e0 = pre.evals[even_idx[0]];
        for (int k = 0; k < nuse; ++k) Z += std::exp(-thermal_beta * (pre.evals[even_idx[k]] - e0));
        for (int k = 0; k < nuse; ++k) {
            int col = even_idx[k];
            double w = std::exp(-thermal_beta * (pre.evals[col] - e0)) / Z;
            std::vector<double> v(pre.dim);
            for (int r = 0; r < pre.dim; ++r) v[r] = pre.evecs[r * pre.dim + col];
            pre_states.push_back({w, std::move(v)});
            E_pre += w * pre.evals[col];
        }
    } else {
        int col = even_idx.at(pre_state_idx);
        std::vector<double> v(pre.dim);
        for (int r = 0; r < pre.dim; ++r) v[r] = pre.evecs[r * pre.dim + col];
        pre_states.push_back({1.0, std::move(v)});
        E_pre = pre.evals[col];
    }

    // Post-split sectors (M, P) for M=0..N and P in [-Pmax, Pmax]
    std::map<std::pair<int, int>, EigSector> secs;
    for (int M = 0; M <= N; ++M) {
        for (int P = -Pmax; P <= Pmax; ++P) {
            // Canonicalize: compute P >= 0, mirror for P < 0 using exact inversion of Fock basis!
            if (P < 0) continue;
            EigSector es = diag_sector(M, P, Mcut, L, c_post);
            secs[{M, P}] = es;
            if (P > 0) {
                EigSector em;
                em.M = M; em.P_int = -P; em.dim = es.dim;
                em.fb = build_fock_sector(M, -P, Mcut);
                em.evals = es.evals;
                em.inv_sign.assign(es.dim, 0.0);
                em.evecs.assign(es.dim * es.dim, 0.0);
                // Map each Fock state in +P to its exact inverted Fock state in -P!
                for (int r = 0; r < es.dim; ++r) {
                    std::vector<int> inv(nm);
                    for (int idx = 0; idx < nm; ++idx) inv[idx] = es.fb.occ[r][nm - 1 - idx];
                    int r_neg = em.fb.occ_map.at(inv);
                    for (int col = 0; col < es.dim; ++col)
                        em.evecs[r_neg * es.dim + col] = es.evecs[r * es.dim + col];
                }
                secs[{M, -P}] = std::move(em);
            }
        }
    }

    // Enumerate (M, P, aL, aR) states and compute overlap matrix <sL, sR | pre_k>
    // Also build exact rho_0 matrix in blocks of energy!
    std::vector<PairEntry> st;
    std::map<std::tuple<int, int, int, int>, int> pmap;
    // Actually compute for each pre_state_k the amplitude vector c_k[i]
    std::vector<std::vector<double>> c_pre_list(pre_states.size());
    double pref_split = std::pow(2.0, -0.5 * double(N));

    // Precompute Fock split coefficients: for each (M, P), transform psi0 into |aL, aR> via two matrix multiplies!
    // Step 1: for fixed pre state v, build matrix F[fL, fR] = <fL, fR | split(v)>
    // Step 2: C = U_L^T * F * U_R !
    for (int M = 0; M <= N; ++M) {
        int R = N - M;
        for (int P = -Pmax; P <= Pmax; ++P) {
            const auto& sL = secs.at({M, P});
            const auto& sR = secs.at({R, -P});
            if (sL.dim == 0 || sR.dim == 0) continue;
            // Register states
            int base = static_cast<int>(st.size());
            for (int aL = 0; aL < sL.dim; ++aL)
                for (int aR = 0; aR < sR.dim; ++aR) {
                    PairEntry pe;
                    pe.M = M; pe.P_int = P; pe.aL = aL; pe.aR = aR;
                    pe.E = sL.evals[aL] + sR.evals[aR];
                    pe.PL = k_unit * double(P);
                    pe.self_inv = (P == 0 && sL.inv_sign[aL] == sR.inv_sign[aR]) ? false : false;
                    // For P == 0, every eigenstate is self-inverted (with sign inv_sign[aL]*inv_sign[aR]!)
                    pe.self_inv = (P == 0);
                    pmap[{M, P, aL, aR}] = static_cast<int>(st.size());
                    st.push_back(pe);
                }
            for (size_t pk = 0; pk < pre_states.size(); ++pk) {
                c_pre_list[pk].resize(base + sL.dim * sR.dim, 0.0);
                // Sparse Fock split matrix F[fL, fR]
                std::vector<double> F(sL.dim * sR.dim, 0.0);
                std::vector<int> sum_occ(nm);
                for (int fL = 0; fL < sL.dim; ++fL) {
                    const auto& oL = sL.fb.occ[fL];
                    for (int fR = 0; fR < sR.dim; ++fR) {
                        const auto& oR = sR.fb.occ[fR];
                        for (int idx = 0; idx < nm; ++idx) sum_occ[idx] = oL[idx] + oR[idx];
                        auto it = pre.fb.occ_map.find(sum_occ);
                        if (it == pre.fb.occ_map.end()) continue;
                        double amp_pre = pre_states[pk].second[it->second];
                        if (amp_pre == 0.0) continue;
                        double lprod = 0.0;
                        for (int idx = 0; idx < nm; ++idx)
                            if (sum_occ[idx] > 0)
                                lprod += 0.5 * (lf[sum_occ[idx]] - lf[oL[idx]] - lf[oR[idx]]);
                        F[fL * sR.dim + fR] = pref_split * std::exp(lprod) * amp_pre;
                    }
                }
                // T = F * U_R (sL.dim x sR.dim)
                std::vector<double> T(sL.dim * sR.dim, 0.0);
                for (int fL = 0; fL < sL.dim; ++fL)
                    for (int fR = 0; fR < sR.dim; ++fR) {
                        double fv = F[fL * sR.dim + fR];
                        if (fv == 0.0) continue;
                        for (int aR = 0; aR < sR.dim; ++aR)
                            T[fL * sR.dim + aR] += fv * sR.evecs[fR * sR.dim + aR];
                    }
                // C = U_L^T * T
                for (int fL = 0; fL < sL.dim; ++fL)
                    for (int aL = 0; aL < sL.dim; ++aL) {
                        double uv = sL.evecs[fL * sL.dim + aL];
                        if (uv == 0.0) continue;
                        for (int aR = 0; aR < sR.dim; ++aR)
                            c_pre_list[pk][base + aL * sR.dim + aR] += uv * T[fL * sR.dim + aR];
                    }
            }
        }
    }
    int ns = static_cast<int>(st.size());
    for (int i = 0; i < ns; ++i) {
        int M = st[i].M, R = N - M, P = st[i].P_int;
        st[i].inv_idx = pmap.at({M, -P, st[i].aL, st[i].aR});
        st[i].swap_idx = pmap.at({R, -P, st[i].aR, st[i].aL});
        st[i].si_idx = pmap.at({R, P, st[i].aR, st[i].aL});
    }

    // Build exact energy clusters (tolerance 1e-10)
    std::vector<int> order(ns);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return st[a].E < st[b].E; });
    std::vector<std::vector<int>> eblocks;
    for (int idx : order) {
        if (eblocks.empty() || std::fabs(st[idx].E - st[eblocks.back()[0]].E) > 1e-10 * std::max(1.0, st[idx].E))
            eblocks.push_back({idx});
        else
            eblocks.back().push_back(idx);
    }

    // Compute exact rho0_diag and exact block density matrix entries rho_ij (including optional chi_I, chi_S dephasing!)
    std::vector<double> w_ex(ns, 0.0);
    double norm_sq = 0.0;
    for (size_t pk = 0; pk < pre_states.size(); ++pk) {
        double wp = pre_states[pk].first;
        for (int i = 0; i < ns; ++i) {
            double v = wp * c_pre_list[pk][i] * c_pre_list[pk][i];
            w_ex[i] += v;
            norm_sq += v;
        }
    }
    for (int i = 0; i < ns; ++i) w_ex[i] /= norm_sq;

    auto rho_elem = [&](int i, int j) -> double {
        double val = 0.0;
        for (size_t pk = 0; pk < pre_states.size(); ++pk)
            val += pre_states[pk].first * c_pre_list[pk][i] * c_pre_list[pk][j];
        val /= norm_sq;
        if (i == j) return val;
        if (j == st[i].inv_idx) return chi_I * val;
        if (j == st[i].swap_idx) return chi_S * val;
        if (j == st[i].si_idx) return chi_I * chi_S * val;
        return val;
    };

    // Check exact inversion/swap symmetry of ground-state amplitude (pk=0)
    double max_inv_ov = 0.0, max_swap_ov = 0.0;
    for (int i = 0; i < ns; ++i) {
        double sgn_i = (st[i].P_int == 0)
            ? (secs.at({st[i].M, 0}).inv_sign[st[i].aL] * secs.at({N - st[i].M, 0}).inv_sign[st[i].aR])
            : 1.0;
        max_inv_ov = std::max(max_inv_ov, std::fabs(c_pre_list[0][i] - sgn_i * c_pre_list[0][st[i].inv_idx]));
        max_swap_ov = std::max(max_swap_ov, std::fabs(c_pre_list[0][i] - c_pre_list[0][st[i].swap_idx]));
    }

    // Build exact expectation values of conserved operators
    double E_avg = 0.0, PL2_avg = 0.0, w0_avg = 0.0, Nvar_avg = 0.0, I_avg = 0.0, S_avg = 0.0;
    std::vector<double> pM(N + 1, 0.0);
    for (int i = 0; i < ns; ++i) {
        double w = w_ex[i];
        pM[st[i].M] += w;
        E_avg += w * st[i].E;
        PL2_avg += w * st[i].PL * st[i].PL;
        if (st[i].P_int == 0) w0_avg += w;
        double dN = double(st[i].M) - 0.5 * double(N);
        Nvar_avg += w * dN * dN;
        if (st[i].P_int == 0) {
            double sgn_i = secs.at({st[i].M, 0}).inv_sign[st[i].aL] * secs.at({N - st[i].M, 0}).inv_sign[st[i].aR];
            I_avg += w * sgn_i;
        } else {
            I_avg += rho_elem(i, st[i].inv_idx);
        }
        if (st[i].swap_idx == i) S_avg += w;
        else S_avg += rho_elem(i, st[i].swap_idx);
    }
    double max_pM_err = 0.0;
    auto binom_p = [&](int M) {
        double p = 1.0;
        for (int k = 0; k < M; ++k) p *= double(N - k) / double(k + 1);
        return p * std::pow(0.5, double(N));
    };
    for (int M = 0; M <= N; ++M) max_pM_err = std::max(max_pM_err, std::fabs(pM[M] - binom_p(M)));

    // Compute exact 1-body operator matrix elements <M, P1, a1 | a_q^dag a_p | M, P2, a2>
    // Note: psi^dag(x) psi(0) = (1/L) sum_{q, p} e^{-i q x} a_q^dag a_p (so momentum shift dq = q - p = P1 - P2!)
    // Store Fourier vector f[dq + 2*Mcut]? Even simpler: cache directly on x_grid!
    int nx = 41;
    std::vector<double> xg(nx);
    for (int ix = 0; ix < nx; ++ix) xg[ix] = L * double(ix) / double(nx - 1);

    // Precompute phase table exp(-i k_unit * m * x) for m in [-Mcut, Mcut]
    std::vector<std::vector<std::complex<double>>> ephase(nm, std::vector<std::complex<double>>(nx));
    for (int idx = 0; idx < nm; ++idx) {
        double km = k_unit * double(idx - Mcut);
        for (int ix = 0; ix < nx; ++ix) ephase[idx][ix] = std::complex<double>(std::cos(km * xg[ix]), -std::sin(km * xg[ix]));
    }

    // Fast 1-body matrix element for two eigenstates (M, P1, a1) and (M, P2, a2):
    // <a1 | a_q^dag a_p | a2> only nonzero for q - p = P1 - P2!
    auto compute_ob_vec = [&](int M, int P1, int a1, int P2, int a2, std::vector<double>& c_q) {
        c_q.assign(nm, 0.0); // coefficient of (1/L) e^{-i k_q x}
        if (M == 0) return;
        const auto& s1 = secs.at({M, P1});
        const auto& s2 = secs.at({M, P2});
        int dp = P1 - P2;
        std::vector<int> tmp(nm);
        for (int f2 = 0; f2 < s2.dim; ++f2) {
            double v2 = s2.evecs[f2 * s2.dim + a2];
            if (std::fabs(v2) < 1e-14) continue;
            const auto& o2 = s2.fb.occ[f2];
            for (int ip = 0; ip < nm; ++ip) {
                if (o2[ip] == 0) continue;
                int iq = ip + dp;
                if (iq < 0 || iq >= nm) continue;
                tmp = o2;
                double fac = std::sqrt(double(tmp[ip]));
                tmp[ip]--;
                fac *= std::sqrt(double(tmp[iq] + 1));
                tmp[iq]++;
                auto it = s1.fb.occ_map.find(tmp);
                if (it == s1.fb.occ_map.end()) continue;
                double v1 = s1.evecs[it->second * s1.dim + a1];
                c_q[iq] += v1 * v2 * fac;
            }
        }
    };

    std::map<std::tuple<int, int, int, int, int>, std::vector<std::complex<double>>> ob_cache;
    auto ob_ref = [&](int M, int P1, int a1, int P2, int a2) -> const std::vector<std::complex<double>>& {
        auto key = std::make_tuple(M, P1, a1, P2, a2);
        auto it = ob_cache.find(key);
        if (it == ob_cache.end()) {
            std::vector<double> cq;
            compute_ob_vec(M, P1, a1, P2, a2, cq);
            std::vector<std::complex<double>> fx(nx, {0.0, 0.0});
            double invL = 1.0 / L;
            for (int iq = 0; iq < nm; ++iq) {
                if (std::fabs(cq[iq]) < 1e-15) continue;
                double w = cq[iq] * invL;
                for (int ix = 0; ix < nx; ++ix) fx[ix] += w * ephase[iq][ix];
            }
            it = ob_cache.emplace(key, std::move(fx)).first;
        }
        return it->second;
    };

    // Exact correlations with full decomposition
    std::vector<double> CL_ex(nx, 0.0), CLR_ex(nx, 0.0);
    std::vector<double> CLR_diag(nx, 0.0), CLR_I(nx, 0.0), CLR_S(nx, 0.0), CLR_SI(nx, 0.0), CLR_acc(nx, 0.0);
    int n_acc_pairs = 0;
    for (const auto& blk : eblocks) {
        for (int i : blk) {
            if (w_ex[i] > 1e-16) {
                const auto& fL = ob_ref(st[i].M, st[i].P_int, st[i].aL, st[i].P_int, st[i].aL);
                for (int ix = 0; ix < nx; ++ix) CL_ex[ix] += w_ex[i] * fL[ix].real();
            }
        }
        for (int i : blk) {
            for (int j : blk) {
                if (st[i].M != st[j].M) continue;
                int M = st[i].M, R = N - M;
                double rij = rho_elem(i, j);
                if (std::fabs(rij) < 1e-16) continue;
                if (i != j && j != st[i].inv_idx && j != st[i].swap_idx && j != st[i].si_idx)
                    ++n_acc_pairs;
                if (i != j && st[i].aR == st[j].aR && st[i].P_int == st[j].P_int && M > 0) {
                    const auto& fL = ob_ref(M, st[i].P_int, st[i].aL, st[j].P_int, st[j].aL);
                    for (int ix = 0; ix < nx; ++ix) CL_ex[ix] += rij * fL[ix].real();
                }
                if (M == 0 || R == 0) continue;
                // <i | psi_L^dag(x) psi_L(0) psi_R^dag(0) psi_R(x) | j>
                // = <iL | psi^dag(x) psi(0) | jL> * conj(<jR | psi^dag(x) psi(0) | iR>)
                const auto& fL = ob_ref(M, st[i].P_int, st[i].aL, st[j].P_int, st[j].aL);
                const auto& fR = ob_ref(R, -st[j].P_int, st[j].aR, -st[i].P_int, st[i].aR);
                std::vector<double>* bucket = &CLR_acc;
                if (i == j) bucket = &CLR_diag;
                else if (j == st[i].inv_idx) bucket = &CLR_I;
                else if (j == st[i].swap_idx) bucket = &CLR_S;
                else if (j == st[i].si_idx) bucket = &CLR_SI;
                for (int ix = 0; ix < nx; ++ix) {
                    double v = rij * (fL[ix] * std::conj(fR[ix])).real();
                    CLR_ex[ix] += v;
                    (*bucket)[ix] += v;
                }
            }
        }
    }

    // Build exact symmetry-projected orbit multiplicity for SP ensembles!
    // Under <I, S> = Z2 x Z2, each state i lies in an orbit of size 1, 2, or 4.
    // For P_int == 0 eigenstates with inv_sign[aL]*inv_sign[aR] == -1, they are killed by Pi_I^+ when chi_I == 1.
    // General exact handling for arbitrary chi_I, chi_S in [0, 1]:
    //   Construct exact multiplicity inside each M-sector matching Tr(rho) for exp(-beta H + eta_I I + eta_S S).
    //   Notice: on an orbit O of size |O| under <I, S>, we form its simultaneous (I, S) eigenbasis
    //   with eigenvalues (sI, sS) in {+1, -1}^2 and solve the exact Lagrange multipliers (eta_I, eta_S)
    //   matching <I> = I_avg and <S> = S_avg!
    //   Wait: at I_avg = +1, S_avg = +1, that projects strictly onto the (+1, +1) eigenstate of each orbit!
    std::vector<int> orb_id(ns, -1);
    std::vector<std::vector<int>> orbits;
    for (int i = 0; i < ns; ++i) {
        if (orb_id[i] >= 0) continue;
        int oid = static_cast<int>(orbits.size());
        std::vector<int> mem;
        for (int j : {i, st[i].inv_idx, st[i].swap_idx, st[i].si_idx}) {
            if (std::find(mem.begin(), mem.end(), j) == mem.end()) {
                mem.push_back(j);
                orb_id[j] = oid;
            }
        }
        orbits.push_back(std::move(mem));
    }

    // Represent each exact (I, S) symmetry-adapted mode in the global basis!
    struct SymMode {
        int M;
        double E;
        double LogE;
        double PL2;
        double Pi0;
        double Nvar;
        double Ktau;
        double sI; // +1 or -1
        double sS; // +1 or -1
        // Weight contribution to diagonal states i and off-diagonal pairs (i, j)
        std::vector<std::pair<int, double>> vec; // normalized eigenvector in pair-state basis
    };
    double tau = 1.0 / std::max(E_avg, 1e-6);
    double E_unit = k_unit * k_unit;
    std::vector<SymMode> modes;
    for (const auto& orb : orbits) {
        int d = static_cast<int>(orb.size());
        int i0 = orb[0];
        double E0 = st[i0].E;
        double LogE_0 = std::log1p(E0 / E_unit);
        double PL2_0 = st[i0].PL * st[i0].PL;
        double Pi0_0 = (st[i0].P_int == 0) ? 1.0 : 0.0;
        double Nv_0 = (double(st[i0].M) - 0.5 * double(N)) * (double(st[i0].M) - 0.5 * double(N));
        double Kt_0 = std::exp(-tau * E0);
        // Build d x d I and S matrices on orb
        std::vector<double> Im(d * d, 0.0), Sm(d * d, 0.0);
        auto pos_of = [&](int idx) {
            return static_cast<int>(std::find(orb.begin(), orb.end(), idx) - orb.begin());
        };
        for (int a = 0; a < d; ++a) {
            int ia = orb[a];
            double si = (st[ia].P_int == 0)
                ? (secs.at({st[ia].M, 0}).inv_sign[st[ia].aL] * secs.at({N - st[ia].M, 0}).inv_sign[st[ia].aR])
                : 1.0;
            Im[pos_of(st[ia].inv_idx) * d + a] = si;
            Sm[pos_of(st[ia].swap_idx) * d + a] = 1.0;
        }
        // Simultaneously diagonalize commuting I and S via I + 0.37 * S (exact integer eigenvalues: 1.37, 0.63, -0.63, -1.37!)
        std::vector<double> combo(d * d);
        for (int k = 0; k < d * d; ++k) combo[k] = Im[k] + 0.37 * Sm[k];
        std::vector<double> ev, ec;
        symeig_jacobi_or_trid(combo, d, ev, ec);
        for (int col = 0; col < d; ++col) {
            SymMode sm;
            sm.M = st[i0].M; sm.E = E0; sm.LogE = LogE_0; sm.PL2 = PL2_0; sm.Pi0 = Pi0_0; sm.Nvar = Nv_0; sm.Ktau = Kt_0;
            double sI_v = 0.0, sS_v = 0.0;
            for (int r = 0; r < d; ++r) {
                double vr = ec[r * d + col];
                for (int c_i = 0; c_i < d; ++c_i) {
                    double vc = ec[c_i * d + col];
                    sI_v += vr * Im[r * d + c_i] * vc;
                    sS_v += vr * Sm[r * d + c_i] * vc;
                }
                if (std::fabs(vr) > 1e-12) sm.vec.push_back({orb[r], vr});
            }
            sm.sI = (sI_v >= 0.0) ? +1.0 : -1.0;
            sm.sS = (sS_v >= 0.0) ? +1.0 : -1.0;
            modes.push_back(std::move(sm));
        }
    }

    // Helper: evaluate C_L and C_LR for any diagonal mode weights wm[m] (length == modes.size() == ns!)
    auto eval_modes = [&](const std::vector<double>& wm, std::vector<double>& cl, std::vector<double>& clr) {
        cl.assign(nx, 0.0); clr.assign(nx, 0.0);
        for (size_t mi = 0; mi < modes.size(); ++mi) {
            double w = wm[mi];
            if (w < 1e-18) continue;
            const auto& v = modes[mi].vec;
            for (size_t a = 0; a < v.size(); ++a) {
                int i = v[a].first;
                double wi = w * v[a].second * v[a].second;
                const auto& fL = ob_ref(st[i].M, st[i].P_int, st[i].aL, st[i].P_int, st[i].aL);
                for (int ix = 0; ix < nx; ++ix) cl[ix] += wi * fL[ix].real();
                for (size_t b = 0; b < v.size(); ++b) {
                    int j = v[b].first;
                    if (st[i].M != st[j].M) continue;
                    int M = st[i].M, R = N - M;
                    double wij = w * v[a].second * v[b].second;
                    if (i != j && st[i].aR == st[j].aR && st[i].P_int == st[j].P_int && M > 0) {
                        const auto& fLp = ob_ref(M, st[i].P_int, st[i].aL, st[j].P_int, st[j].aL);
                        for (int ix = 0; ix < nx; ++ix) cl[ix] += wij * fLp[ix].real();
                    }
                    if (M == 0 || R == 0) continue;
                    const auto& fLp = ob_ref(M, st[i].P_int, st[i].aL, st[j].P_int, st[j].aL);
                    const auto& fRp = ob_ref(R, -st[j].P_int, st[j].aR, -st[i].P_int, st[i].aR);
                    for (int ix = 0; ix < nx; ++ix) clr[ix] += wij * (fLp[ix] * std::conj(fRp[ix])).real();
                }
            }
        }
    };

    auto err_of = [&](const std::vector<double>& cl, const std::vector<double>& clr, const std::vector<double>& params) {
        EnsResult er; er.params = params;
        double mL = 0.0, sL = 0.0, mR = 0.0, sR = 0.0;
        for (int ix = 0; ix < nx; ++ix) {
            double dL = std::fabs(cl[ix] - CL_ex[ix]);
            double dR = std::fabs(clr[ix] - CLR_ex[ix]);
            mL = std::max(mL, dL); sL += dL * dL;
            mR = std::max(mR, dR); sR += dR * dR;
        }
        er.max_dCL = mL; er.rmse_CL = std::sqrt(sL / double(nx));
        er.max_dCLR = mR; er.rmse_CLR = std::sqrt(sR / double(nx));
        return er;
    };

    // Exact convex MaxEnt solver on the symmetry-adapted mode basis!
    // Flags: project_I (force sI=+1), project_S (force sS=+1), use_bin (exact pM=binom(N,1/2))
    auto solve_ens = [&](bool use_bin, bool proj_I, bool proj_S,
                         const std::vector<std::string>& fnames,
                         const std::vector<double>& targets) -> EnsResult {
        int nm_tot = static_cast<int>(modes.size());
        int K = static_cast<int>(fnames.size());
        // Build active mask and feature matrix
        std::vector<int> act;
        for (int mi = 0; mi < nm_tot; ++mi) {
            if (proj_I && modes[mi].sI < 0.0) continue;
            if (proj_S && modes[mi].sS < 0.0) continue;
            act.push_back(mi);
        }
        int na = static_cast<int>(act.size());
        // Sector membership weight w_m(M) = sum_{i in vec, st[i].M == M} v_i^2
        std::vector<std::vector<double>> feats(K, std::vector<double>(na, 0.0));
        for (int k = 0; k < K; ++k) {
            for (int ia = 0; ia < na; ++ia) {
                const auto& md = modes[act[ia]];
                if (fnames[k] == "E") feats[k][ia] = md.E;
                else if (fnames[k] == "L") feats[k][ia] = md.LogE;
                else if (fnames[k] == "Nvar") feats[k][ia] = md.Nvar;
                else if (fnames[k] == "PL2") feats[k][ia] = md.PL2;
                else if (fnames[k] == "Pi0") feats[k][ia] = md.Pi0;
                else if (fnames[k] == "Ktau") feats[k][ia] = md.Ktau;
                else if (fnames[k] == "I") feats[k][ia] = md.sI;
                else if (fnames[k] == "S") feats[k][ia] = md.sS;
            }
        }
        std::vector<double> lam(K, 0.0);
        lam[0] = (fnames[0] == "L") ? 1.0 : 0.15;
        auto get_w = [&](const std::vector<double>& lm, std::vector<double>& w_act, double& lZ_tot) {
            w_act.assign(na, 0.0);
            if (!use_bin) {
                std::vector<double> a(na, 0.0);
                double amax = -1e300;
                for (int ia = 0; ia < na; ++ia) {
                    double v = 0.0;
                    for (int k = 0; k < K; ++k) v -= lm[k] * feats[k][ia];
                    a[ia] = v; amax = std::max(amax, v);
                }
                double Z = 0.0;
                for (int ia = 0; ia < na; ++ia) Z += std::exp(a[ia] - amax);
                for (int ia = 0; ia < na; ++ia) w_act[ia] = std::exp(a[ia] - amax) / Z;
                lZ_tot = amax + std::log(Z);
            } else {
                // Group by M (for S-eigenstates spanning (M, N-M), pair {M, N-M} gets binomial p_M + p_{N-M}!)
                lZ_tot = 0.0;
                for (int M = 0; M <= N / 2; ++M) {
                    int R = N - M;
                    double p_pair = (M == R) ? binom_p(M) : (binom_p(M) + binom_p(R));
                    std::vector<int> idxM;
                    double amax = -1e300;
                    for (int ia = 0; ia < na; ++ia) {
                        int mrep = modes[act[ia]].M;
                        if (mrep == M || mrep == R) {
                            idxM.push_back(ia);
                            double v = 0.0;
                            for (int k = 0; k < K; ++k) v -= lm[k] * feats[k][ia];
                            amax = std::max(amax, v);
                        }
                    }
                    if (idxM.empty()) continue;
                    double Z = 0.0;
                    for (int ia : idxM) {
                        double v = 0.0;
                        for (int k = 0; k < K; ++k) v -= lm[k] * feats[k][ia];
                        Z += std::exp(v - amax);
                    }
                    for (int ia : idxM) {
                        double v = 0.0;
                        for (int k = 0; k < K; ++k) v -= lm[k] * feats[k][ia];
                        w_act[ia] = p_pair * std::exp(v - amax) / Z;
                    }
                    lZ_tot += p_pair * (amax + std::log(Z));
                }
            }
        };
        std::vector<double> w_act;
        double lZ;
        for (int it = 0; it < 200; ++it) {
            get_w(lam, w_act, lZ);
            std::vector<double> mean(K, 0.0), g(K, 0.0);
            for (int k = 0; k < K; ++k) {
                for (int ia = 0; ia < na; ++ia) mean[k] += w_act[ia] * feats[k][ia];
                g[k] = targets[k] - mean[k];
            }
            double gnrm = 0.0;
            for (int k = 0; k < K; ++k) gnrm += g[k] * g[k];
            if (std::sqrt(gnrm) < 1e-11) break;
            std::vector<double> H(K * K, 0.0);
            for (int k = 0; k < K; ++k)
                for (int l = 0; l < K; ++l) {
                    double s = 0.0;
                    for (int ia = 0; ia < na; ++ia) s += w_act[ia] * (feats[k][ia] - mean[k]) * (feats[l][ia] - mean[l]);
                    H[k * K + l] = s;
                }
            for (int k = 0; k < K; ++k) H[k * K + k] += 1e-9;
            std::vector<double> ng(K), step(K);
            for (int k = 0; k < K; ++k) ng[k] = -g[k];
            if (!solve_linear(H, ng, step, K)) break;
            double d0 = lZ;
            for (int k = 0; k < K; ++k) d0 += lam[k] * targets[k];
            double alpha = 1.0;
            while (alpha > 1e-8) {
                std::vector<double> lt(K);
                bool ok = true;
                for (int k = 0; k < K; ++k) {
                    lt[k] = lam[k] + alpha * step[k];
                    if (fnames[k] == "E" || fnames[k] == "L") {
                        if (lt[k] < 0.0) lt[k] = 0.0;
                        if (lt[k] > 50.0) ok = false;
                    } else if (std::fabs(lt[k]) > 40.0) ok = false;
                }
                if (ok) {
                    std::vector<double> wt; double lZt;
                    get_w(lt, wt, lZt);
                    double dt = lZt;
                    for (int k = 0; k < K; ++k) dt += lt[k] * targets[k];
                    if (dt < d0 - 1e-15) { lam = lt; break; }
                }
                alpha *= 0.5;
            }
            if (alpha <= 1e-8) break;
        }
        get_w(lam, w_act, lZ);
        std::vector<double> wm(nm_tot, 0.0);
        for (int ia = 0; ia < na; ++ia) wm[act[ia]] = w_act[ia];
        std::vector<double> cl, clr;
        eval_modes(wm, cl, clr);
        return err_of(cl, clr, lam);
    };

    double K_avg = 0.0, L_avg = 0.0;
    for (int i = 0; i < ns; ++i) {
        K_avg += w_ex[i] * std::exp(-tau * st[i].E);
        L_avg += w_ex[i] * std::log1p(st[i].E / E_unit);
    }

    // Error of the exact diagonal part rho_diag only (fixed exact diagonal weights)
    double diag_part_max = 0.0, diag_part_rmse = 0.0;
    for (int ix = 0; ix < nx; ++ix) {
        double d = std::fabs(CLR_ex[ix] - CLR_diag[ix]);
        diag_part_max = std::max(diag_part_max, d);
        diag_part_rmse += d * d;
    }
    diag_part_rmse = std::sqrt(diag_part_rmse / double(nx));

    bool proj_I = (I_avg > 1.0 - 1e-9);
    bool proj_S = (S_avg > 1.0 - 1e-9);

    auto E0 = solve_ens(false, false, false, {"E"}, {E_avg});
    auto E1 = solve_ens(true,  false, false, {"E"}, {E_avg});
    EnsResult E2, E2b, E3, E4, E5, E7, E8, E9;
    if (proj_I && proj_S) {
        E2  = solve_ens(true,  true,  true,  {"E"}, {E_avg});
        E2b = solve_ens(false, true,  true,  {"E", "Nvar"}, {E_avg, Nvar_avg});
        E3  = solve_ens(true,  true,  true,  {"E", "PL2"}, {E_avg, PL2_avg});
        E4  = solve_ens(true,  true,  true,  {"E", "Pi0"}, {E_avg, w0_avg});
        E5  = solve_ens(false, true,  true,  {"E", "Nvar", "PL2", "Pi0"}, {E_avg, Nvar_avg, PL2_avg, w0_avg});
        E7  = solve_ens(false, true,  true,  {"E", "Nvar", "Ktau", "PL2", "Pi0"}, {E_avg, Nvar_avg, K_avg, PL2_avg, w0_avg});
        E8  = solve_ens(true,  true,  true,  {"L", "PL2", "Pi0"}, {L_avg, PL2_avg, w0_avg});
        E9  = solve_ens(true,  true,  true,  {"E", "L", "PL2", "Pi0"}, {E_avg, L_avg, PL2_avg, w0_avg});
    } else {
        E2  = solve_ens(true,  false, false, {"E", "I", "S"}, {E_avg, I_avg, S_avg});
        E2b = solve_ens(false, false, false, {"E", "Nvar", "I", "S"}, {E_avg, Nvar_avg, I_avg, S_avg});
        E3  = solve_ens(true,  false, false, {"E", "PL2", "I", "S"}, {E_avg, PL2_avg, I_avg, S_avg});
        E4  = solve_ens(true,  false, false, {"E", "Pi0", "I", "S"}, {E_avg, w0_avg, I_avg, S_avg});
        E5  = solve_ens(false, false, false, {"E", "Nvar", "PL2", "Pi0", "I", "S"}, {E_avg, Nvar_avg, PL2_avg, w0_avg, I_avg, S_avg});
        E7  = solve_ens(false, false, false, {"E", "Nvar", "Ktau", "PL2", "Pi0", "I", "S"}, {E_avg, Nvar_avg, K_avg, PL2_avg, w0_avg, I_avg, S_avg});
        E8  = solve_ens(true,  false, false, {"L", "PL2", "Pi0", "I", "S"}, {L_avg, PL2_avg, w0_avg, I_avg, S_avg});
        E9  = solve_ens(true,  false, false, {"E", "L", "PL2", "Pi0", "I", "S"}, {E_avg, L_avg, PL2_avg, w0_avg, I_avg, S_avg});
    }

    auto emit_er = [&](const std::string& name, const EnsResult& er, bool last) {
        out << "        \"" << name << "\": {\"params\": [";
        for (size_t k = 0; k < er.params.size(); ++k) {
            if (k) out << ", ";
            out << er.params[k];
        }
        out << "], \"max_dCL\": " << er.max_dCL << ", \"rmse_CL\": " << er.rmse_CL
            << ", \"max_dCLR\": " << er.max_dCLR << ", \"rmse_CLR\": " << er.rmse_CLR << "}"
            << (last ? "\n" : ",\n");
    };

    if (!first_case) out << ",\n";
    first_case = false;
    out << std::setprecision(12);
    out << "    {\n";
    out << "      \"tag\": \"" << tag << "\",\n";
    out << "      \"N\": " << N << ", \"L\": " << L << ", \"c_pre\": " << c_pre
        << ", \"c_post\": " << c_post << ", \"M_cut\": " << Mcut << ", \"P_max\": " << Pmax << ",\n";
    out << "      \"pre_state_idx\": " << pre_state_idx << ", \"thermal_beta\": " << thermal_beta
        << ", \"chi_I\": " << chi_I << ", \"chi_S\": " << chi_S << ",\n";
    out << "      \"n_states\": " << ns << ", \"norm_sq\": " << norm_sq
        << ", \"n_acc_pairs\": " << n_acc_pairs << ", \"pM_err_vs_binom\": " << max_pM_err << ",\n";
    out << "      \"max_inv_ov\": " << max_inv_ov << ", \"max_swap_ov\": " << max_swap_ov << ",\n";
    out << "      \"E_pre\": " << E_pre << ", \"E_avg\": " << E_avg << ", \"PL2_avg\": " << PL2_avg
        << ", \"w0_avg\": " << w0_avg << ", \"I_avg\": " << I_avg << ", \"S_avg\": " << S_avg << ",\n";
    out << "      \"CL_0\": " << CL_ex[0] << ", \"CL_half\": " << CL_ex[nx / 2] << ",\n";
    out << "      \"CLR_0\": " << CLR_ex[0] << ", \"CLR_half\": " << CLR_ex[nx / 2] << ",\n";
    out << "      \"CLR_diag_half\": " << CLR_diag[nx / 2] << ", \"CLR_I_half\": " << CLR_I[nx / 2]
        << ", \"CLR_S_half\": " << CLR_S[nx / 2] << ", \"CLR_SI_half\": " << CLR_SI[nx / 2]
        << ", \"CLR_acc_half\": " << CLR_acc[nx / 2] << ",\n";
    out << "      \"CLR_I_0\": " << CLR_I[0] << ", \"CLR_S_0\": " << CLR_S[0] << ",\n";
    out << "      \"diag_part_max_CLR\": " << diag_part_max << ", \"diag_part_rmse_CLR\": " << diag_part_rmse << ",\n";
    out << "      \"ensembles\": {\n";
    emit_er("E0_CE_local", E0, false);
    emit_er("E1_can_bin_local", E1, false);
    emit_er("E2_SP_CE_bin", E2, false);
    emit_er("E2b_SP_CE_Nvar", E2b, false);
    emit_er("E3_SP_PL2", E3, false);
    emit_er("E4_SP_Pi0", E4, false);
    emit_er("E5_SP_Nv_PL2_Pi0", E5, false);
    emit_er("E7_SP_Nv_Ktau_PL2_Pi0", E7, false);
    emit_er("E8_SP_Log_PL2_Pi0", E8, false);
    emit_er("E9_SP_Log_E_PL2_Pi0", E9, true);
    out << "      }\n";
    out << "    }";

    std::cout << std::fixed << std::setprecision(5)
              << tag << " | ns=" << ns << " norm=" << norm_sq
              << " E1=(" << E1.max_dCL << "," << E1.max_dCLR << ")"
              << " E2=(" << E2.max_dCL << "," << E2.max_dCLR << ")"
              << " E3=(" << E3.max_dCL << "," << E3.max_dCLR << ")"
              << " E7=(" << E7.max_dCL << "," << E7.max_dCLR << ")"
              << " | CLR_half[d,I,S,SI,a]=[" << CLR_diag[nx/2] << "," << CLR_I[nx/2]
              << "," << CLR_S[nx/2] << "," << CLR_SI[nx/2] << "," << CLR_acc[nx/2] << "]\n";
}

int main(int argc, char** argv) {
    bool smoke = (argc > 2 && std::string(argv[2]) == "--smoke");
    std::string out_path = (argc > 1) ? argv[1] : "data/results_ed.json";
    std::ofstream f(out_path);
    if (!f) { std::cerr << "Cannot open " << out_path << "\n"; return 1; }
    f << "{\n  \"engine\": \"split_ll_ed_cpp17\",\n  \"cases\": [\n";
    bool first = true;
    if (smoke) {
        run_ed_case("N3_c1_chalf_M2_smoke", 3, 3.0, 1.0, 0.5, 2, 0, 0.0, 1.0, 1.0, 2, f, first);
        f << "\n  ]\n}\n";
        return 0;
    }
    // Cross-check vs Bethe ansatz at N=3, c=1 and N=4, c=1
    run_ed_case("N3_c1_chalf_M3", 3, 3.0, 1.0, 0.5, 3, 0, 0.0, 1.0, 1.0, 3, f, first);
    run_ed_case("N3_c1_cequal_M3", 3, 3.0, 1.0, 1.0, 3, 0, 0.0, 1.0, 1.0, 3, f, first);
    run_ed_case("N3_c1_chalf_M4", 3, 3.0, 1.0, 0.5, 4, 0, 0.0, 1.0, 1.0, 3, f, first);
    run_ed_case("N3_c2_chalf_M3", 3, 3.0, 2.0, 1.0, 3, 0, 0.0, 1.0, 1.0, 3, f, first);
    // N=3 preparations at c=1, c'=0.5: excited, partial I-dephasing, thermal
    run_ed_case("N3_c1_ex1_M3",    3, 3.0, 1.0, 0.5, 3, 1, 0.0, 1.0, 1.0, 3, f, first);
    run_ed_case("N3_c1_chi0p5_M3", 3, 3.0, 1.0, 0.5, 3, 0, 0.0, 0.5, 1.0, 3, f, first);
    run_ed_case("N3_c1_therm_M3",  3, 3.0, 1.0, 0.5, 3, 0, 0.5, 1.0, 1.0, 3, f, first);
    // N=4 (exhibits genuine S_LR swap symmetry distinct from I!)
    run_ed_case("N4_c1_chalf_M2",  4, 4.0, 1.0, 0.5, 2, 0, 0.0, 1.0, 1.0, 2, f, first);
    run_ed_case("N4_c1_chalf_M3",  4, 4.0, 1.0, 0.5, 3, 0, 0.0, 1.0, 1.0, 2, f, first);
    run_ed_case("N4_c1_cequal_M3", 4, 4.0, 1.0, 1.0, 3, 0, 0.0, 1.0, 1.0, 2, f, first);
    run_ed_case("N4_c1_swap0_M3",  4, 4.0, 1.0, 0.5, 3, 0, 0.0, 1.0, 0.0, 2, f, first);
    run_ed_case("N4_c1_chi0p5_M3", 4, 4.0, 1.0, 0.5, 3, 0, 0.0, 0.5, 1.0, 2, f, first);
    // N=5 and N=6 (including arXiv:1712.08790 Fig. 7: N=6, rho_0=1, c=1, L=6!)
    run_ed_case("N5_c1_chalf_M2",  5, 5.0, 1.0, 0.5, 2, 0, 0.0, 1.0, 1.0, 2, f, first);
    run_ed_case("N5_c1_cequal_M2", 5, 5.0, 1.0, 1.0, 2, 0, 0.0, 1.0, 1.0, 2, f, first);
    run_ed_case("N5_c1_chalf_M3",  5, 5.0, 1.0, 0.5, 3, 0, 0.0, 1.0, 1.0, 2, f, first);
    run_ed_case("N6_c1_chalf_M2",  6, 6.0, 1.0, 0.5, 2, 0, 0.0, 1.0, 1.0, 2, f, first);
    run_ed_case("N6_c1_cequal_M2", 6, 6.0, 1.0, 1.0, 2, 0, 0.0, 1.0, 1.0, 2, f, first);
    run_ed_case("N6_c1_chalf_M3",  6, 6.0, 1.0, 0.5, 3, 0, 0.0, 1.0, 1.0, 2, f, first);
    run_ed_case("N6_c1_cequal_M3", 6, 6.0, 1.0, 1.0, 3, 0, 0.0, 1.0, 1.0, 2, f, first);
    f << "\n  ]\n}\n";
    return 0;
}
