// Production ISO C++17 Exact Finite-c & TG Coordinate Bethe Ansatz Engine for
// the coherently split 1D Lieb-Liniger Bose gas (PC-2231).
//
// Zero external dependencies; compiles cleanly with -std=c++17 -O2 -Wall -Wextra -Werror.
// Uses long double (80-bit extended precision on x86_64) for exact simplex exponential
// integrals, Gaudin-Korepin norms, coordinate Bethe overlaps, 1-body form factors,
// exact energy-block infinite-time average rho_bar = sum_E P_E rho_0 P_E,
// decomposition of C_LR(x) into diag / I / S / S*I / accidental, and nested
// few-parameter nonlocal statistical ensembles (E0..E7).
// Also fits effective inverse temperature beta_fit_CL to C_L(x) (auditing arXiv:1410.5576).
#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

using ld = long double;
using cld = std::complex<ld>;
static constexpr ld PI = 3.141592653589793238462643383279502884L;

static bool solve_linear(std::vector<ld> A, std::vector<ld> b, std::vector<ld>& x, int n) {
    x.assign(n, 0.0L);
    for (int col = 0; col < n; ++col) {
        int piv = col;
        ld best = std::fabsl(A[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            ld v = std::fabsl(A[r * n + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-30L) return false;
        if (piv != col) {
            for (int j = col; j < n; ++j) std::swap(A[col * n + j], A[piv * n + j]);
            std::swap(b[col], b[piv]);
        }
        ld diag = A[col * n + col];
        for (int r = col + 1; r < n; ++r) {
            ld f = A[r * n + col] / diag;
            A[r * n + col] = 0.0L;
            for (int j = col + 1; j < n; ++j) A[r * n + j] -= f * A[col * n + j];
            b[r] -= f * b[col];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        ld s = b[r];
        for (int j = r + 1; j < n; ++j) s -= A[r * n + j] * x[j];
        x[r] = s / A[r * n + r];
    }
    return true;
}

static ld det_ld(std::vector<ld> A, int n) {
    ld d = 1.0L;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        ld best = std::fabsl(A[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            ld v = std::fabsl(A[r * n + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-30L) return 0.0L;
        if (piv != col) {
            for (int j = col; j < n; ++j) std::swap(A[col * n + j], A[piv * n + j]);
            d = -d;
        }
        ld diag = A[col * n + col];
        d *= diag;
        for (int r = col + 1; r < n; ++r) {
            ld f = A[r * n + col] / diag;
            for (int j = col + 1; j < n; ++j) A[r * n + j] -= f * A[col * n + j];
        }
    }
    return d;
}

static void symeig_ld(const std::vector<ld>& A_in, int n,
                      std::vector<ld>& evals, std::vector<ld>& evecs) {
    evecs.assign(n * n, 0.0L);
    for (int i = 0; i < n; ++i) evecs[i * n + i] = 1.0L;
    if (n == 0) { evals.clear(); return; }
    if (n == 1) { evals = {A_in[0]}; return; }
    // Cyclic Jacobi for tiny orbit matrices (n <= 4!)
    std::vector<ld> A = A_in;
    for (int sw = 0; sw < 50; ++sw) {
        ld off = 0.0L;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                off += std::fabsl(A[p * n + q]);
        if (off < 1e-18L) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                ld apq = A[p * n + q];
                if (std::fabsl(apq) < 1e-20L) continue;
                ld tau = (A[q * n + q] - A[p * n + p]) / (2.0L * apq);
                ld t = (tau >= 0.0L) ? 1.0L / (tau + std::sqrtl(1.0L + tau * tau))
                                     : -1.0L / (-tau + std::sqrtl(1.0L + tau * tau));
                ld c = 1.0L / std::sqrtl(1.0L + t * t);
                ld s = t * c;
                A[p * n + p] -= t * apq;
                A[q * n + q] += t * apq;
                A[p * n + q] = A[q * n + p] = 0.0L;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    ld arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    ld vrp = evecs[r * n + p], vrq = evecs[r * n + q];
                    evecs[r * n + p] = c * vrp - s * vrq;
                    evecs[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    evals.resize(n);
    for (int i = 0; i < n; ++i) evals[i] = A[i * n + i];
}

struct ExpTerm { ld a; int m; cld c; };

static inline ld fact_ld(int m) {
    static constexpr ld f[14] = {
        1.0L, 1.0L, 2.0L, 6.0L, 24.0L, 120.0L, 720.0L, 5040.0L,
        40320.0L, 362880.0L, 3628800.0L, 39916800.0L, 479001600.0L, 6227020800.0L
    };
    return f[m];
}

static cld simplex_exp_integral(const ld* q, int d, ld L) {
    if (d == 0) return cld(1.0L, 0.0L);
    std::vector<ExpTerm> terms;
    terms.reserve(64);
    terms.push_back({0.0L, 0, cld(1.0L, 0.0L)});
    std::vector<ExpTerm> next;
    next.reserve(128);
    ld tol_merge = 1e-13L / (L > 1.0L ? L : 1.0L);
    auto add_term = [&](ld a, int m, cld c) {
        if (std::abs(c) == 0.0L) return;
        for (auto& t : next) {
            if (t.m == m && std::fabsl(t.a - a) <= tol_merge) {
                t.c += c;
                return;
            }
        }
        next.push_back({a, m, c});
    };
    for (int j = 0; j < d; ++j) {
        ld qj = q[j];
        next.clear();
        for (const auto& t : terms) {
            ld w = t.a + qj;
            if (std::fabsl(w * L) < 1e-5L) {
                cld iw(0.0L, w);
                cld pw(1.0L, 0.0L);
                for (int r = 0; r <= 9; ++r) {
                    add_term(0.0L, t.m + r + 1, t.c * pw / (fact_ld(r) * ld(t.m + r + 1)));
                    pw *= iw;
                }
            } else {
                cld iw(0.0L, w);
                cld inv_iw = cld(1.0L, 0.0L) / iw;
                ld fm = fact_ld(t.m);
                cld p = inv_iw;
                ld sgn = 1.0L;
                for (int r = 0; r <= t.m; ++r) {
                    add_term(w, t.m - r, t.c * sgn * (fm / fact_ld(t.m - r)) * p);
                    if (r < t.m) { p *= inv_iw; sgn = -sgn; }
                }
                add_term(0.0L, 0, -t.c * sgn * fm * p);
            }
        }
        terms.swap(next);
    }
    cld total(0.0L, 0.0L);
    for (const auto& t : terms) {
        ld Lm = 1.0L;
        for (int p = 0; p < t.m; ++p) Lm *= L;
        total += t.c * Lm * cld(std::cosl(t.a * L), std::sinl(t.a * L));
    }
    return total;
}

struct BetheState {
    std::vector<int> twoI;
    std::vector<ld> k;
    ld E = 0.0L;
    ld P = 0.0L;
    int P_int = 0;
    ld gn = 1.0L;
    std::vector<std::vector<int>> perms;
    std::vector<cld> amps;
    std::vector<int> inv_twoI;
    bool self_inv = false;
};

static std::vector<ld> solve_bae(const std::vector<int>& twoI, ld L, ld c) {
    int M = static_cast<int>(twoI.size());
    if (M == 0) return {};
    std::vector<ld> I(M), k(M);
    for (int j = 0; j < M; ++j) { I[j] = 0.5L * ld(twoI[j]); k[j] = 2.0L * PI * I[j] / L; }
    if (std::isinf(c) || M == 1) return k;
    std::vector<ld> c_steps;
    if (c >= 2.0L) c_steps = {c};
    else if (c >= 0.4L) c_steps = {2.0L, c};
    else c_steps = {4.0L, 1.0L, c};
    std::vector<ld> J(M * M), F(M), dk(M), kt(M), Ft(M);
    for (ld cc : c_steps) {
        for (int it = 0; it < 200; ++it) {
            ld nF = 0.0L;
            for (int j = 0; j < M; ++j) {
                ld s = 0.0L;
                for (int l = 0; l < M; ++l) if (l != j) s += std::atanl((k[j] - k[l]) / cc);
                F[j] = k[j] * L - 2.0L * PI * I[j] + 2.0L * s;
                nF += F[j] * F[j];
            }
            nF = std::sqrtl(nF);
            if (nF < 1e-16L * (L > 1.0L ? L : 1.0L)) break;
            for (int j = 0; j < M; ++j) {
                ld dsum = 0.0L;
                for (int l = 0; l < M; ++l) {
                    if (l != j) {
                        ld dl = k[j] - k[l];
                        ld g = cc / (cc * cc + dl * dl);
                        J[j * M + l] = -2.0L * g;
                        dsum += g;
                    }
                }
                J[j * M + j] = L + 2.0L * dsum;
            }
            std::vector<ld> negF(M);
            for (int j = 0; j < M; ++j) negF[j] = -F[j];
            solve_linear(J, negF, dk, M);
            ld step = 1.0L;
            bool ok = false;
            while (step > 1e-8L) {
                ld nFt = 0.0L;
                for (int j = 0; j < M; ++j) kt[j] = k[j] + step * dk[j];
                for (int j = 0; j < M; ++j) {
                    ld s = 0.0L;
                    for (int l = 0; l < M; ++l) if (l != j) s += std::atanl((kt[j] - kt[l]) / cc);
                    Ft[j] = kt[j] * L - 2.0L * PI * I[j] + 2.0L * s;
                    nFt += Ft[j] * Ft[j];
                }
                if (std::sqrtl(nFt) < nF) { k = kt; ok = true; break; }
                step *= 0.5L;
            }
            if (!ok) break;
        }
    }
    return k;
}

static BetheState make_state(const std::vector<int>& twoI, ld L, ld c) {
    BetheState st;
    st.twoI = twoI;
    int M = static_cast<int>(twoI.size());
    st.k = solve_bae(twoI, L, c);
    ld E = 0.0L, P = 0.0L;
    int s2 = 0;
    for (int j = 0; j < M; ++j) { E += st.k[j] * st.k[j]; P += st.k[j]; s2 += twoI[j]; }
    st.E = E; st.P = P; st.P_int = s2 / 2;
    st.inv_twoI.resize(M);
    for (int j = 0; j < M; ++j) st.inv_twoI[j] = -twoI[M - 1 - j];
    st.self_inv = (st.inv_twoI == st.twoI);
    if (M == 0) {
        st.gn = 1.0L; st.perms = {{}}; st.amps = {cld(1.0L, 0.0L)};
        return st;
    }
    if (M == 1) st.gn = L;
    else if (std::isinf(c)) {
        st.gn = 1.0L; for (int j = 0; j < M; ++j) st.gn *= L;
    } else {
        std::vector<ld> G(M * M, 0.0L);
        for (int j = 0; j < M; ++j) {
            ld dsum = 0.0L;
            for (int l = 0; l < M; ++l) {
                if (l != j) {
                    ld dl = st.k[j] - st.k[l];
                    ld K = 2.0L * c / (c * c + dl * dl);
                    G[j * M + l] = -K;
                    dsum += K;
                }
            }
            G[j * M + j] = L + dsum;
        }
        st.gn = det_ld(G, M);
    }
    std::vector<int> p(M);
    std::iota(p.begin(), p.end(), 0);
    do {
        st.perms.push_back(p);
        if (std::isinf(c)) {
            int inv = 0;
            for (int a = 0; a < M; ++a)
                for (int b = a + 1; b < M; ++b)
                    if (p[a] > p[b]) ++inv;
            st.amps.push_back(cld((inv & 1) ? -1.0L : 1.0L, 0.0L));
        } else {
            std::vector<int> pos(M);
            for (int i = 0; i < M; ++i) pos[p[i]] = i;
            cld amp(1.0L, 0.0L);
            for (int a = 0; a < M; ++a) {
                for (int b = a + 1; b < M; ++b) {
                    ld u = (st.k[a] - st.k[b]) / c;
                    ld den = std::hypotl(1.0L, u);
                    if (pos[a] < pos[b]) amp *= cld(1.0L, -u) / den;
                    else amp *= cld(-1.0L, -u) / den;
                }
            }
            st.amps.push_back(amp);
        }
    } while (std::next_permutation(p.begin(), p.end()));
    return st;
}

static std::vector<BetheState> build_basis(int M, ld L, ld c, int I_max) {
    std::vector<BetheState> out;
    if (M == 0) { out.push_back(make_state({}, L, c)); return out; }
    std::vector<int> pool;
    if (M % 2 == 1) for (int i = -I_max; i <= I_max; ++i) pool.push_back(2 * i);
    else for (int i = -I_max; i < I_max; ++i) pool.push_back(2 * i + 1);
    int P = static_cast<int>(pool.size());
    std::vector<int> cur(M);
    auto dfs = [&](auto&& self, int start, int depth) -> void {
        if (depth == M) { out.push_back(make_state(cur, L, c)); return; }
        for (int i = start; i <= P - (M - depth); ++i) {
            cur[depth] = pool[i];
            self(self, i + 1, depth + 1);
        }
    };
    dfs(dfs, 0, 0);
    return out;
}

static cld psi_overlap(const BetheState& sL, const BetheState& sR, const BetheState& sGS, ld L) {
    int M = static_cast<int>(sL.k.size());
    int R = static_cast<int>(sR.k.size());
    int N = M + R;
    ld pref = std::powl(2.0L, -0.5L * ld(N)) / std::sqrtl(sL.gn * sR.gn * sGS.gn);
    std::vector<int> mask(N, 0);
    for (int i = N - M; i < N; ++i) mask[i] = 1;
    std::vector<int> lpos(M), rpos(R);
    ld q_base[8], q[8];
    cld total(0.0L, 0.0L);
    do {
        int li = 0, ri = 0;
        for (int j = 0; j < N; ++j) {
            if (mask[j]) lpos[li++] = j;
            else rpos[ri++] = j;
        }
        for (size_t iL = 0; iL < sL.perms.size(); ++iL) {
            const auto& pL = sL.perms[iL];
            cld cL = std::conj(sL.amps[iL]);
            for (int j = 0; j < M; ++j) q_base[lpos[j]] = -sL.k[pL[j]];
            for (size_t iR = 0; iR < sR.perms.size(); ++iR) {
                const auto& pR = sR.perms[iR];
                cld wLR = cL * std::conj(sR.amps[iR]);
                for (int j = 0; j < R; ++j) q_base[rpos[j]] = -sR.k[pR[j]];
                for (size_t iG = 0; iG < sGS.perms.size(); ++iG) {
                    const auto& pG = sGS.perms[iG];
                    for (int j = 0; j < N; ++j) q[j] = q_base[j] + sGS.k[pG[j]];
                    total += wLR * sGS.amps[iG] * simplex_exp_integral(q, N, L);
                }
            }
        }
    } while (std::next_permutation(mask.begin(), mask.end()));
    return pref * total;
}

static cld psi0_matrix_elem(const BetheState& sq, const BetheState& s, ld L) {
    int M = static_cast<int>(s.k.size());
    ld pref = 1.0L / std::sqrtl(sq.gn * s.gn);
    ld q[8];
    cld total(0.0L, 0.0L);
    for (size_t iq = 0; iq < sq.perms.size(); ++iq) {
        const auto& pq = sq.perms[iq];
        cld cq = std::conj(sq.amps[iq]);
        for (size_t is = 0; is < s.perms.size(); ++is) {
            const auto& ps = s.perms[is];
            for (int j = 0; j < M - 1; ++j) q[j] = s.k[ps[j + 1]] - sq.k[pq[j]];
            total += cq * s.amps[is] * simplex_exp_integral(q, M - 1, L);
        }
    }
    return pref * total;
}

struct PairState {
    int M, iL, iR;
    ld E, PL;
    int PL_int;
    bool self_inv;
    int inv_idx = -1, swap_idx = -1, si_idx = -1;
    cld ov;
};

struct EnsResult {
    std::vector<ld> params;
    ld max_dCL, rmse_CL, max_dCLR, rmse_CLR;
};

static void run_case(const std::string& tag, int N, ld L, ld c_pre, ld c_post, int I_max,
                     bool excited_pre, ld chi_I, ld chi_S,
                     std::ostream& out, bool& first_case) {
    std::vector<int> twoI_pre(N);
    for (int j = 0; j < N; ++j) twoI_pre[j] = -(N - 1) + 2 * j;
    if (excited_pre) {
        // First symmetric zero-momentum excited Bethe state: shift outer pair outward by +-1!
        twoI_pre[0] -= 2;
        twoI_pre[N - 1] += 2;
    }
    BetheState sGS = make_state(twoI_pre, L, c_pre);

    std::vector<std::vector<BetheState>> bases(N + 1);
    std::vector<std::map<std::vector<int>, int>> bmaps(N + 1);
    for (int M = 0; M <= N; ++M) {
        bases[M] = build_basis(M, L, c_post, I_max);
        for (int i = 0; i < static_cast<int>(bases[M].size()); ++i)
            bmaps[M][bases[M][i].twoI] = i;
    }

    std::vector<PairState> st;
    std::map<std::tuple<int, int, int>, int> pmap;
    for (int M = 0; M <= N; ++M) {
        int R = N - M;
        for (int iL = 0; iL < static_cast<int>(bases[M].size()); ++iL) {
            for (int iR = 0; iR < static_cast<int>(bases[R].size()); ++iR) {
                if (bases[M][iL].P_int + bases[R][iR].P_int == 0) {
                    PairState ps;
                    ps.M = M; ps.iL = iL; ps.iR = iR;
                    ps.E = bases[M][iL].E + bases[R][iR].E;
                    ps.PL = bases[M][iL].P;
                    ps.PL_int = bases[M][iL].P_int;
                    ps.self_inv = bases[M][iL].self_inv && bases[R][iR].self_inv;
                    ps.ov = psi_overlap(bases[M][iL], bases[R][iR], sGS, L);
                    pmap[{M, iL, iR}] = static_cast<int>(st.size());
                    st.push_back(ps);
                }
            }
        }
    }
    int ns = static_cast<int>(st.size());
    for (int i = 0; i < ns; ++i) {
        int M = st[i].M, R = N - M;
        int invL = bmaps[M][bases[M][st[i].iL].inv_twoI];
        int invR = bmaps[R][bases[R][st[i].iR].inv_twoI];
        st[i].inv_idx = pmap.at({M, invL, invR});
        st[i].swap_idx = pmap.at({R, st[i].iR, st[i].iL});
        st[i].si_idx = pmap.at({R, invR, invL});
    }

    ld norm_sq = 0.0L, max_inv_ov = 0.0L, max_swap_ov = 0.0L;
    std::vector<ld> pM(N + 1, 0.0L);
    for (int i = 0; i < ns; ++i) {
        ld w = std::norm(st[i].ov);
        norm_sq += w;
        pM[st[i].M] += w;
        max_inv_ov = std::max(max_inv_ov, std::abs(st[i].ov - st[st[i].inv_idx].ov));
        max_swap_ov = std::max(max_swap_ov, std::abs(st[i].ov - st[st[i].swap_idx].ov));
    }
    for (int M = 0; M <= N; ++M) pM[M] /= norm_sq;
    auto binom_p = [&](int M) -> ld {
        ld num = 1.0L;
        for (int k = 0; k < M; ++k) num *= ld(N - k) / ld(k + 1);
        return num * std::powl(0.5L, ld(N));
    };
    ld max_pM_err = 0.0L;
    for (int M = 0; M <= N; ++M) max_pM_err = std::max(max_pM_err, std::fabsl(pM[M] - binom_p(M)));

    auto rho_elem = [&](int i, int j) -> cld {
        cld v = std::conj(st[i].ov) * st[j].ov / norm_sq;
        if (i == j) return v;
        if (j == st[i].inv_idx) return chi_I * v;
        if (j == st[i].swap_idx) return chi_S * v;
        if (j == st[i].si_idx) return chi_I * chi_S * v;
        return v;
    };

    ld E_avg = 0.0L, PL2_avg = 0.0L, w0_avg = 0.0L, Nvar_avg = 0.0L, I_avg = 0.0L, S_avg = 0.0L;
    for (int i = 0; i < ns; ++i) {
        ld w = std::norm(st[i].ov) / norm_sq;
        E_avg += w * st[i].E;
        PL2_avg += w * st[i].PL * st[i].PL;
        if (st[i].PL_int == 0) w0_avg += w;
        ld dN = ld(st[i].M) - 0.5L * ld(N);
        Nvar_avg += w * dN * dN;
        if (st[i].inv_idx == i) I_avg += w;
        else I_avg += rho_elem(i, st[i].inv_idx).real();
        if (st[i].swap_idx == i) S_avg += w;
        else S_avg += rho_elem(i, st[i].swap_idx).real();
    }

    // Precompute <q | psi(0) | s>
    std::vector<std::vector<std::vector<cld>>> psi0(N + 1);
    for (int M = 1; M <= N; ++M) {
        int nb = static_cast<int>(bases[M].size());
        int nq = static_cast<int>(bases[M - 1].size());
        psi0[M].assign(nb, std::vector<cld>(nq));
        for (int i = 0; i < nb; ++i)
            for (int iq = 0; iq < nq; ++iq)
                psi0[M][i][iq] = psi0_matrix_elem(bases[M - 1][iq], bases[M][i], L);
    }

    int nx = 41;
    std::vector<ld> xg(nx);
    for (int ix = 0; ix < nx; ++ix) xg[ix] = L * ld(ix) / ld(nx - 1);

    std::map<std::tuple<int, int, int>, std::vector<cld>> ob_cache;
    auto ob_ref = [&](int M, int i1, int i2) -> const std::vector<cld>& {
        auto key = std::make_tuple(M, i1, i2);
        auto it = ob_cache.find(key);
        if (it == ob_cache.end()) {
            std::vector<cld> v(nx, cld(0.0L, 0.0L));
            if (M > 0) {
                int nq = static_cast<int>(bases[M - 1].size());
                ld P1 = bases[M][i1].P;
                for (int iq = 0; iq < nq; ++iq) {
                    cld amp = std::conj(psi0[M][i1][iq]) * psi0[M][i2][iq];
                    if (std::abs(amp) < 1e-18L) continue;
                    ld dP = bases[M - 1][iq].P - P1;
                    for (int ix = 0; ix < nx; ++ix) {
                        ld ph = dP * xg[ix];
                        v[ix] += amp * cld(std::cosl(ph), std::sinl(ph));
                    }
                }
            }
            it = ob_cache.emplace(key, std::move(v)).first;
        }
        return it->second;
    };

    // Energy clusters
    std::vector<int> order(ns);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return st[a].E < st[b].E; });
    std::vector<std::vector<int>> eblocks;
    for (int idx : order) {
        if (eblocks.empty() || std::fabsl(st[idx].E - st[eblocks.back()[0]].E) > 1e-10L * std::max(1.0L, st[idx].E))
            eblocks.push_back({idx});
        else
            eblocks.back().push_back(idx);
    }

    std::vector<ld> CL_ex(nx, 0.0L), CLR_ex(nx, 0.0L);
    std::vector<ld> CLR_diag(nx, 0.0L), CLR_I(nx, 0.0L), CLR_S(nx, 0.0L), CLR_SI(nx, 0.0L), CLR_acc(nx, 0.0L);
    int n_acc_pairs = 0;
    for (const auto& blk : eblocks) {
        for (int i : blk) {
            ld w = std::norm(st[i].ov) / norm_sq;
            const auto& fL = ob_ref(st[i].M, st[i].iL, st[i].iL);
            for (int ix = 0; ix < nx; ++ix) CL_ex[ix] += w * fL[ix].real();
        }
        for (int i : blk) for (int j : blk) {
            if (st[i].M != st[j].M) continue;
            int M = st[i].M, R = N - M;
            cld rij = rho_elem(i, j);
            if (std::abs(rij) < 1e-18L) continue;
            if (i != j && j != st[i].inv_idx && j != st[i].swap_idx && j != st[i].si_idx)
                ++n_acc_pairs;
            if (i != j && st[i].iR == st[j].iR && M > 0) {
                const auto& fL = ob_ref(M, st[i].iL, st[j].iL);
                for (int ix = 0; ix < nx; ++ix) CL_ex[ix] += (rij * fL[ix]).real();
            }
            if (M == 0 || R == 0) continue;
            const auto& fL = ob_ref(M, st[i].iL, st[j].iL);
            const auto& fR = ob_ref(R, st[j].iR, st[i].iR);
            std::vector<ld>* bucket = &CLR_acc;
            if (i == j) bucket = &CLR_diag;
            else if (j == st[i].inv_idx) bucket = &CLR_I;
            else if (j == st[i].swap_idx) bucket = &CLR_S;
            else if (j == st[i].si_idx) bucket = &CLR_SI;
            for (int ix = 0; ix < nx; ++ix) {
                ld v = (rij * fL[ix] * std::conj(fR[ix])).real();
                CLR_ex[ix] += v;
                (*bucket)[ix] += v;
            }
        }
    }

    // Build exact (I, S) symmetry-adapted modes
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
    struct SymMode {
        int M;
        ld E, LogE, PL2, Pi0, Nvar, Ktau, sI, sS;
        std::vector<std::pair<int, ld>> vec;
    };
    ld tau = 1.0L / std::max(E_avg, 1e-6L);
    ld E_unit = (2.0L * PI / L) * (2.0L * PI / L);
    std::vector<SymMode> modes;
    for (const auto& orb : orbits) {
        int d = static_cast<int>(orb.size());
        int i0 = orb[0];
        auto pos_of = [&](int idx) {
            return static_cast<int>(std::find(orb.begin(), orb.end(), idx) - orb.begin());
        };
        std::vector<ld> Im(d * d, 0.0L), Sm(d * d, 0.0L), combo(d * d, 0.0L);
        for (int a = 0; a < d; ++a) {
            int ia = orb[a];
            Im[pos_of(st[ia].inv_idx) * d + a] = 1.0L;
            Sm[pos_of(st[ia].swap_idx) * d + a] = 1.0L;
        }
        for (int k = 0; k < d * d; ++k) combo[k] = Im[k] + 0.37L * Sm[k];
        std::vector<ld> ev, ec;
        symeig_ld(combo, d, ev, ec);
        for (int col = 0; col < d; ++col) {
            SymMode sm;
            sm.M = st[i0].M; sm.E = st[i0].E; sm.LogE = std::log1pl(st[i0].E / E_unit); sm.PL2 = st[i0].PL * st[i0].PL;
            sm.Pi0 = (st[i0].PL_int == 0) ? 1.0L : 0.0L;
            ld dN = ld(st[i0].M) - 0.5L * ld(N);
            sm.Nvar = dN * dN;
            sm.Ktau = std::expl(-tau * sm.E);
            ld sIv = 0.0L, sSv = 0.0L;
            for (int r = 0; r < d; ++r) {
                ld vr = ec[r * d + col];
                for (int c_i = 0; c_i < d; ++c_i) {
                    ld vc = ec[c_i * d + col];
                    sIv += vr * Im[r * d + c_i] * vc;
                    sSv += vr * Sm[r * d + c_i] * vc;
                }
                if (std::fabsl(vr) > 1e-12L) sm.vec.push_back({orb[r], vr});
            }
            sm.sI = (sIv >= 0.0L) ? +1.0L : -1.0L;
            sm.sS = (sSv >= 0.0L) ? +1.0L : -1.0L;
            modes.push_back(std::move(sm));
        }
    }

    auto eval_modes = [&](const std::vector<ld>& wm, std::vector<ld>& cl, std::vector<ld>& clr) {
        cl.assign(nx, 0.0L); clr.assign(nx, 0.0L);
        for (size_t mi = 0; mi < modes.size(); ++mi) {
            ld w = wm[mi];
            if (w < 1e-18L) continue;
            const auto& v = modes[mi].vec;
            for (size_t a = 0; a < v.size(); ++a) {
                int i = v[a].first;
                ld wi = w * v[a].second * v[a].second;
                const auto& fL = ob_ref(st[i].M, st[i].iL, st[i].iL);
                for (int ix = 0; ix < nx; ++ix) cl[ix] += wi * fL[ix].real();
                for (size_t b = 0; b < v.size(); ++b) {
                    int j = v[b].first;
                    if (st[i].M != st[j].M) continue;
                    int M = st[i].M, R = N - M;
                    ld wij = w * v[a].second * v[b].second;
                    if (i != j && st[i].iR == st[j].iR && M > 0) {
                        const auto& fLp = ob_ref(M, st[i].iL, st[j].iL);
                        for (int ix = 0; ix < nx; ++ix) cl[ix] += wij * fLp[ix].real();
                    }
                    if (M == 0 || R == 0) continue;
                    const auto& fLp = ob_ref(M, st[i].iL, st[j].iL);
                    const auto& fRp = ob_ref(R, st[j].iR, st[i].iR);
                    for (int ix = 0; ix < nx; ++ix) clr[ix] += wij * (fLp[ix] * std::conj(fRp[ix])).real();
                }
            }
        }
    };

    auto err_of = [&](const std::vector<ld>& cl, const std::vector<ld>& clr, const std::vector<ld>& params) {
        EnsResult er; er.params = params;
        ld mL = 0.0L, sL = 0.0L, mR = 0.0L, sR = 0.0L;
        for (int ix = 0; ix < nx; ++ix) {
            ld dL = std::fabsl(cl[ix] - CL_ex[ix]);
            ld dR = std::fabsl(clr[ix] - CLR_ex[ix]);
            mL = std::max(mL, dL); sL += dL * dL;
            mR = std::max(mR, dR); sR += dR * dR;
        }
        er.max_dCL = mL; er.rmse_CL = std::sqrtl(sL / ld(nx));
        er.max_dCLR = mR; er.rmse_CLR = std::sqrtl(sR / ld(nx));
        return er;
    };

    auto solve_ens = [&](bool use_bin, bool proj_I, bool proj_S,
                         const std::vector<std::string>& fnames,
                         const std::vector<ld>& targets) -> EnsResult {
        int nm_tot = static_cast<int>(modes.size());
        int K = static_cast<int>(fnames.size());
        std::vector<int> act;
        for (int mi = 0; mi < nm_tot; ++mi) {
            if (proj_I && modes[mi].sI < 0.0L) continue;
            if (proj_S && modes[mi].sS < 0.0L) continue;
            act.push_back(mi);
        }
        int na = static_cast<int>(act.size());
        std::vector<std::vector<ld>> feats(K, std::vector<ld>(na, 0.0L));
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
        std::vector<ld> lam(K, 0.0L);
        lam[0] = (fnames[0] == "L") ? 1.0L : 0.15L;
        auto get_w = [&](const std::vector<ld>& lm, std::vector<ld>& w_act, ld& lZ_tot) {
            w_act.assign(na, 0.0L);
            if (!use_bin) {
                std::vector<ld> a(na);
                ld amax = -1e30L;
                for (int ia = 0; ia < na; ++ia) {
                    ld v = 0.0L;
                    for (int k = 0; k < K; ++k) v -= lm[k] * feats[k][ia];
                    a[ia] = v; amax = std::max(amax, v);
                }
                ld Z = 0.0L;
                for (int ia = 0; ia < na; ++ia) Z += std::expl(a[ia] - amax);
                for (int ia = 0; ia < na; ++ia) w_act[ia] = std::expl(a[ia] - amax) / Z;
                lZ_tot = amax + std::logl(Z);
            } else {
                lZ_tot = 0.0L;
                for (int M = 0; M <= N / 2; ++M) {
                    int R = N - M;
                    ld p_pair = (M == R) ? binom_p(M) : (binom_p(M) + binom_p(R));
                    std::vector<int> idxM;
                    ld amax = -1e30L;
                    for (int ia = 0; ia < na; ++ia) {
                        int mr = modes[act[ia]].M;
                        if (mr == M || mr == R) {
                            idxM.push_back(ia);
                            ld v = 0.0L;
                            for (int k = 0; k < K; ++k) v -= lm[k] * feats[k][ia];
                            amax = std::max(amax, v);
                        }
                    }
                    if (idxM.empty()) continue;
                    ld Z = 0.0L;
                    for (int ia : idxM) {
                        ld v = 0.0L; for (int k = 0; k < K; ++k) v -= lm[k] * feats[k][ia];
                        Z += std::expl(v - amax);
                    }
                    for (int ia : idxM) {
                        ld v = 0.0L; for (int k = 0; k < K; ++k) v -= lm[k] * feats[k][ia];
                        w_act[ia] = p_pair * std::expl(v - amax) / Z;
                    }
                    lZ_tot += p_pair * (amax + std::logl(Z));
                }
            }
        };
        std::vector<ld> w_act; ld lZ;
        for (int it = 0; it < 200; ++it) {
            get_w(lam, w_act, lZ);
            std::vector<ld> mean(K, 0.0L), g(K, 0.0L);
            for (int k = 0; k < K; ++k) {
                for (int ia = 0; ia < na; ++ia) mean[k] += w_act[ia] * feats[k][ia];
                g[k] = targets[k] - mean[k];
            }
            ld gnrm = 0.0L; for (int k = 0; k < K; ++k) gnrm += g[k] * g[k];
            if (std::sqrtl(gnrm) < 1e-12L) break;
            std::vector<ld> H(K * K, 0.0L);
            for (int k = 0; k < K; ++k)
                for (int l = 0; l < K; ++l) {
                    ld s = 0.0L;
                    for (int ia = 0; ia < na; ++ia) s += w_act[ia] * (feats[k][ia] - mean[k]) * (feats[l][ia] - mean[l]);
                    H[k * K + l] = s;
                }
            for (int k = 0; k < K; ++k) H[k * K + k] += 1e-10L;
            std::vector<ld> ng(K), step(K);
            for (int k = 0; k < K; ++k) ng[k] = -g[k];
            if (!solve_linear(H, ng, step, K)) break;
            ld d0 = lZ; for (int k = 0; k < K; ++k) d0 += lam[k] * targets[k];
            ld alpha = 1.0L;
            while (alpha > 1e-8L) {
                std::vector<ld> lt(K);
                bool ok = true;
                for (int k = 0; k < K; ++k) {
                    lt[k] = lam[k] + alpha * step[k];
                    if (fnames[k] == "E" || fnames[k] == "L") {
                        if (lt[k] < 0.0L) lt[k] = 0.0L;
                        if (lt[k] > 50.0L) ok = false;
                    } else if (std::fabsl(lt[k]) > 40.0L) ok = false;
                }
                if (ok) {
                    std::vector<ld> wt; ld lZt;
                    get_w(lt, wt, lZt);
                    ld dt = lZt; for (int k = 0; k < K; ++k) dt += lt[k] * targets[k];
                    if (dt < d0 - 1e-15L) { lam = lt; break; }
                }
                alpha *= 0.5L;
            }
            if (alpha <= 1e-8L) break;
        }
        get_w(lam, w_act, lZ);
        std::vector<ld> wm(nm_tot, 0.0L);
        for (int ia = 0; ia < na; ++ia) wm[act[ia]] = w_act[ia];
        std::vector<ld> cl, clr;
        eval_modes(wm, cl, clr);
        return err_of(cl, clr, lam);
    };

    // Fit effective beta_fit_CL by minimizing RMSE of C_L(x) in binomial local canonical ensemble (like 1410.5576!)
    ld beta_fit_CL = 0.0L, best_rmse_L = 1e30L;
    for (int ib = 1; ib <= 80; ++ib) {
        ld b_try = 0.01L * ld(ib);
        std::vector<ld> wm(modes.size(), 0.0L);
        for (int M = 0; M <= N / 2; ++M) {
            int R = N - M;
            ld p_pair = (M == R) ? binom_p(M) : (binom_p(M) + binom_p(R));
            ld emin = 1e30L;
            for (size_t mi = 0; mi < modes.size(); ++mi)
                if (modes[mi].M == M || modes[mi].M == R) emin = std::min(emin, modes[mi].E);
            ld Z = 0.0L;
            for (size_t mi = 0; mi < modes.size(); ++mi)
                if (modes[mi].M == M || modes[mi].M == R) Z += std::expl(-b_try * (modes[mi].E - emin));
            if (Z == 0.0L) continue;
            for (size_t mi = 0; mi < modes.size(); ++mi)
                if (modes[mi].M == M || modes[mi].M == R) wm[mi] = p_pair * std::expl(-b_try * (modes[mi].E - emin)) / Z;
        }
        std::vector<ld> cl(nx, 0.0L);
        for (size_t mi = 0; mi < modes.size(); ++mi) {
            if (wm[mi] < 1e-18L) continue;
            for (const auto& pr : modes[mi].vec) {
                int i = pr.first;
                ld wi = wm[mi] * pr.second * pr.second;
                const auto& fL = ob_ref(st[i].M, st[i].iL, st[i].iL);
                for (int ix = 0; ix < nx; ++ix) cl[ix] += wi * fL[ix].real();
            }
        }
        ld s = 0.0L;
        for (int ix = 0; ix < nx; ++ix) { ld d = cl[ix] - CL_ex[ix]; s += d * d; }
        ld rmse = std::sqrtl(s / ld(nx));
        if (rmse < best_rmse_L) { best_rmse_L = rmse; beta_fit_CL = b_try; }
    }

    ld K_avg = 0.0L, L_avg = 0.0L;
    for (int i = 0; i < ns; ++i) {
        ld wi = std::norm(st[i].ov) / norm_sq;
        K_avg += wi * std::expl(-tau * st[i].E);
        L_avg += wi * std::log1pl(st[i].E / E_unit);
    }

    ld diag_part_max = 0.0L, diag_part_rmse = 0.0L;
    for (int ix = 0; ix < nx; ++ix) {
        ld d = std::fabsl(CLR_ex[ix] - CLR_diag[ix]);
        diag_part_max = std::max(diag_part_max, d);
        diag_part_rmse += d * d;
    }
    diag_part_rmse = std::sqrtl(diag_part_rmse / ld(nx));

    bool proj_I = (I_avg > 1.0L - 1e-9L);
    bool proj_S = (S_avg > 1.0L - 1e-9L);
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
        for (size_t k = 0; k < er.params.size(); ++k) { if (k) out << ", "; out << er.params[k]; }
        out << "], \"max_dCL\": " << er.max_dCL << ", \"rmse_CL\": " << er.rmse_CL
            << ", \"max_dCLR\": " << er.max_dCLR << ", \"rmse_CLR\": " << er.rmse_CLR << "}"
            << (last ? "\n" : ",\n");
    };

    if (!first_case) out << ",\n";
    first_case = false;
    out << std::setprecision(12);
    out << "    {\n";
    out << "      \"tag\": \"" << tag << "\",\n";
    out << "      \"N\": " << N << ", \"L\": " << L << ", \"c_pre\": ";
    if (std::isinf(c_pre)) out << "\"inf\""; else out << c_pre;
    out << ", \"c_post\": ";
    if (std::isinf(c_post)) out << "\"inf\""; else out << c_post;
    out << ", \"I_max\": " << I_max << ", \"excited_pre\": " << (excited_pre ? "true" : "false")
        << ", \"chi_I\": " << chi_I << ", \"chi_S\": " << chi_S << ",\n";
    out << "      \"n_states\": " << ns << ", \"norm_sq\": " << norm_sq
        << ", \"n_acc_pairs\": " << n_acc_pairs << ", \"pM_err_vs_binom\": " << max_pM_err << ",\n";
    out << "      \"max_inv_ov\": " << max_inv_ov << ", \"max_swap_ov\": " << max_swap_ov << ",\n";
    out << "      \"E_pre\": " << sGS.E << ", \"E_avg\": " << E_avg << ", \"PL2_avg\": " << PL2_avg
        << ", \"w0_avg\": " << w0_avg << ", \"I_avg\": " << I_avg << ", \"S_avg\": " << S_avg
        << ", \"beta_fit_CL\": " << beta_fit_CL << ",\n";
    out << "      \"CL_0\": " << CL_ex[0] << ", \"CL_half\": " << CL_ex[nx / 2] << ",\n";
    out << "      \"CLR_0\": " << CLR_ex[0] << ", \"CLR_half\": " << CLR_ex[nx / 2] << ",\n";
    out << "      \"CLR_diag_half\": " << CLR_diag[nx / 2] << ", \"CLR_I_half\": " << CLR_I[nx / 2]
        << ", \"CLR_S_half\": " << CLR_S[nx / 2] << ", \"CLR_SI_half\": " << CLR_SI[nx / 2]
        << ", \"CLR_acc_half\": " << CLR_acc[nx / 2] << ",\n";
    out << "      \"CLR_I_at_0\": " << CLR_I[0] << ", \"CLR_S_at_0\": " << CLR_S[0] << ",\n";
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
              << " b1=" << E1.params[0] << " bfit=" << beta_fit_CL
              << " E1=(" << E1.max_dCL << "," << E1.max_dCLR << ")"
              << " E2=(" << E2.max_dCL << "," << E2.max_dCLR << ")"
              << " E3=(" << E3.max_dCL << "," << E3.max_dCLR << ")"
              << " E7=(" << E7.max_dCL << "," << E7.max_dCLR << ")"
              << " | CLR_I0=" << CLR_I[0] << " half[d,I,S,SI,a]=[" << CLR_diag[nx/2]
              << "," << CLR_I[nx/2] << "," << CLR_S[nx/2] << "," << CLR_SI[nx/2]
              << "," << CLR_acc[nx/2] << "]\n";
}

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "data/results_cpp.json";
    std::ofstream f(out_path);
    if (!f) { std::cerr << "Cannot open " << out_path << "\n"; return 1; }
    f << "{\n  \"engine\": \"split_ll_bethe_cpp17\",\n  \"cases\": [\n";
    bool first = true;
    // N=2 Bethe cross-check + convergence
    run_case("N2_c1_chalf_I6",   2, 2.0L, 1.0L,  0.5L,  6, false, 1.0L, 1.0L, f, first);
    run_case("N2_c50_chalf_I6",  2, 2.0L, 50.0L, 25.0L, 6, false, 1.0L, 1.0L, f, first);
    run_case("N2_c50_chalf_I10", 2, 2.0L, 50.0L, 25.0L, 10, false, 1.0L, 1.0L, f, first);
    // N=3 exact Bethe ansatz sweep (reproducing arXiv:1410.5576 Figs. 1 & 3 + coupling sweep + convergence)
    run_case("N3_c1_chalf_I4",   3, 3.0L, 1.0L,  0.5L,  4, false, 1.0L, 1.0L, f, first);
    run_case("N3_c1_cequal_I4",  3, 3.0L, 1.0L,  1.0L,  4, false, 1.0L, 1.0L, f, first);
    run_case("N3_c5_chalf_I4",   3, 3.0L, 5.0L,  2.5L,  4, false, 1.0L, 1.0L, f, first);
    run_case("N3_c10_chalf_I4",  3, 3.0L, 10.0L, 5.0L,  4, false, 1.0L, 1.0L, f, first);
    run_case("N3_c50_chalf_I3",  3, 3.0L, 50.0L, 25.0L, 3, false, 1.0L, 1.0L, f, first);
    run_case("N3_c50_chalf_I4",  3, 3.0L, 50.0L, 25.0L, 4, false, 1.0L, 1.0L, f, first);
    run_case("N3_TG_I4",         3, 3.0L, INFINITY, INFINITY, 4, false, 1.0L, 1.0L, f, first);
    // N=3 preparations at c=50, c'=25
    run_case("N3_c50_ex1_I4",    3, 3.0L, 50.0L, 25.0L, 4, true,  1.0L, 1.0L, f, first);
    run_case("N3_c50_chi0p5_I4", 3, 3.0L, 50.0L, 25.0L, 4, false, 0.5L, 1.0L, f, first);
    run_case("N3_c50_chi0_I4",   3, 3.0L, 50.0L, 25.0L, 4, false, 0.0L, 1.0L, f, first);
    // N=4 exact Bethe ansatz (arXiv:1410.5576 Fig. 2 + genuine S_LR swap symmetry!)
    run_case("N4_c1_chalf_I2",   4, 4.0L, 1.0L,  0.5L,  2, false, 1.0L, 1.0L, f, first);
    run_case("N4_c1_chalf_I3",   4, 4.0L, 1.0L,  0.5L,  3, false, 1.0L, 1.0L, f, first);
    run_case("N4_c50_chalf_I2",  4, 4.0L, 50.0L, 25.0L, 2, false, 1.0L, 1.0L, f, first);
    run_case("N4_c50_chalf_I3",  4, 4.0L, 50.0L, 25.0L, 3, false, 1.0L, 1.0L, f, first);
    run_case("N4_TG_I3",         4, 4.0L, INFINITY, INFINITY, 3, false, 1.0L, 1.0L, f, first);
    run_case("N4_c50_swap0_I3",  4, 4.0L, 50.0L, 25.0L, 3, false, 1.0L, 0.0L, f, first);
    run_case("N4_c50_chi0p5_I3", 4, 4.0L, 50.0L, 25.0L, 3, false, 0.5L, 1.0L, f, first);
    f << "\n  ]\n}\n";
    return 0;
}
