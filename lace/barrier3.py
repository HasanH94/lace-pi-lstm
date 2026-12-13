"""Constants of Theorem 2 (common safety barrier) in the nominal-inertia metric.

Barrier  S = 1/2|e|^2 + 1/2 mu r^T M0(q) r = 1/2|e|^2 + 1/2 mu |rho|^2,
         rho = M0^{1/2} r,   M0(q) = M(q, theta_M) known, mode independent.
Fallback u_fb = Phi0 - k_e e - K M0 r.

Certified constants over the region (q2 cells x split mode boxes x
reference time cells), all via outward-rounded interval arithmetic:
  n'   <= lambda_min(M0^{1/2} M_s^{-1} M0^{1/2}) = 1/lambda_max(M0^{-1} M_s)
  c_e  >= |M0^{-1/2} (I - kappa_e N_s)|,   N_s = M0 M_s^{-1}, kappa_e = mu k_e
  c_C  >= lambda_max(M0^{-1} sym(1/2 dM0/dt - N_s C_s))  (per |qdot|) * Vbar
  D_M  >= |M0^{1/2} M_s^{-1} (Phi0 - Phi_s - d)|
  n_B  >= |M0^{1/2} M_s^{-1}|
Then with  beta = mu(K n' - c_C) - c_e^2/(2 alpha) > 0,
  zeta = min(alpha, beta/mu),  delta = (mu D_M)^2/(2 beta):
  dS/dt(u_fb) <= -zeta S + delta  in every mode,
  dS/dt(u) - dS/dt(u_fb) <= mu n_B |rho| |u - u_fb|.
"""
import itertools
import numpy as np
from .iv import I, iv_sin, iv_cos
from . import plant as P
from . import region as RG


def _M(c2, p):
    p1, p2, p3 = p
    return [[p1 + c2 * p3 * 2, p2 + c2 * p3], [p2 + c2 * p3, I(0.0) * c2 + p2]]


def _inv(Mv):
    a, b, d = Mv[0][0], Mv[0][1], Mv[1][1]
    det = a * d - b.sq()
    rd = det.recip_pos()
    return [[d * rd, -b * rd], [-b * rd, a * rd]], det


def _mul(A, B):
    return [[A[i][0] * B[0][j] + A[i][1] * B[1][j] for j in range(2)] for i in range(2)]


def _T(A):
    return [[A[0][0], A[1][0]], [A[0][1], A[1][1]]]


def _sym(A):
    o = (A[0][1] + A[1][0]) * 0.5
    return [[A[0][0], o], [o, A[1][1]]]


def _lmax_sym_upper(S):
    a, b, d = S[0][0], S[0][1], S[1][1]
    half = (a - d) * 0.5
    return (a.hi + d.hi) * 0.5 + np.sqrt(half.mag ** 2 + b.mag ** 2)


def _gen_lmax_upper(A, B):
    """upper bound on the largest eigenvalue of B^{-1} A, A sym, B sym PD."""
    Binv, detB = _inv(B)
    X = _mul(Binv, A)
    tr = X[0][0] + X[1][1]
    detA = A[0][0] * A[1][1] - A[0][1].sq()
    det = detA * detB.recip_pos()
    disc = np.maximum(tr.mag ** 2 - 4 * det.lo, 0.0)
    return 0.5 * (tr.hi + np.sqrt(disc))


def _quad_upper(x, Mv):
    """upper bound on x^T M x for interval vector x, interval matrix M."""
    v = x[0] * x[0] * Mv[0][0] + x[0] * x[1] * Mv[0][1] * 2 + x[1] * x[1] * Mv[1][1]
    return v.hi


def constants(fam, ref, alpha, ebar, rbar, dbar, theta_M, kappa_e=1.0, nsplit=4, T=40.0, dt=0.01):
    th, lo, hi = P.mode_params(fam)
    reg = RG.region(fam, ref, alpha, ebar, rbar, dbar, T=T, dt=dt)
    thPhi = reg["thPhi"]
    R = reg["cells"]
    ebar_, rbar_ = np.asarray(ebar, float), np.asarray(rbar, float)
    eI = [I(-ebar_[i], ebar_[i]) for i in range(2)]
    rI = [I(-rbar_[i], rbar_[i]) for i in range(2)]
    edot = [rI[i] - eI[i] * alpha for i in range(2)]
    q2 = R[0][1] + eI[1]
    c2, s2 = iv_cos(q2), iv_sin(q2)
    qd = [R[1][i] + edot[i] for i in range(2)]
    v = [R[1][i] - eI[i] * alpha for i in range(2)]
    nu = [R[2][i] - edot[i] * alpha for i in range(2)]
    pM = [I(x) for x in theta_M]
    M0 = _M(c2, pM)
    M0inv, _ = _inv(M0)
    dq2 = I(-1.0, 1.0)            # unit-box qdot_2 for the per-|qdot| constant
    dM0 = [[pM[2] * s2 * dq2 * (-2.0), pM[2] * s2 * dq2 * (-1.0)],
           [pM[2] * s2 * dq2 * (-1.0), I(0.0) * s2]]
    nprime, ce, cC, DM, nB = np.inf, 0.0, -np.inf, 0.0, 0.0
    a1, a2 = I(-1.0, 1.0), I(-1.0, 1.0)
    for s in range(3):
        g = [np.linspace(lo[s, j], hi[s, j], nsplit + 1) for j in range(5)]
        for idx in itertools.product(range(nsplit), repeat=3):
            p = [I(g[j][idx[j]], g[j][idx[j] + 1]) for j in range(3)]
            Ms = _M(c2, p)
            Msinv, _ = _inv(Ms)
            N = _mul(M0, Msinv)
            nprime = min(nprime, float((1.0 / _gen_lmax_upper(Ms, M0)).min()))
            A = [[(1.0 if i == j else 0.0) - N[i][j] * kappa_e for j in range(2)] for i in range(2)]
            B = _mul(_mul(_T(A), M0inv), A)
            ce = max(ce, float(np.sqrt(np.maximum(_lmax_sym_upper(_sym(B)), 0)).max()))
            Cs = [[p[2] * s2 * a2 * (-1.0), p[2] * s2 * (a1 + a2) * (-1.0)],
                  [p[2] * s2 * a1, I(0.0) * s2]]
            NC = _mul(N, Cs)
            Tm = _sym([[dM0[i][j] * 0.5 - NC[i][j] for j in range(2)] for i in range(2)])
            cC = max(cC, float(_gen_lmax_upper(Tm, M0).max()))
            nB = max(nB, float(np.sqrt(np.maximum(_lmax_sym_upper(_sym(_mul(_mul(Msinv, M0), Msinv))), 0)).max()))
            # D_M with the friction coordinates split too
            for jf in itertools.product(range(nsplit), repeat=2):
                pf = [I(g[3][jf[0]], g[3][jf[0] + 1]), I(g[4][jf[1]], g[4][jf[1] + 1])]
                dth = [I(thPhi[j]) - p[j] for j in range(3)] + [I(thPhi[3]) - pf[0], I(thPhi[4]) - pf[1]]
                y1, y2 = RG.Ytheta(c2, s2, qd, nu, v, dth)
                w = [y1 + I(-dbar, dbar), y2 + I(-dbar, dbar)]
                x = [Msinv[0][0] * w[0] + Msinv[0][1] * w[1], Msinv[1][0] * w[0] + Msinv[1][1] * w[1]]
                DM = max(DM, float(np.sqrt(np.maximum(_quad_upper(x, M0), 0)).max()))
    # eigen bounds of M0 over the q2 range
    qq = np.linspace(*reg["q2range"], 2001)
    ev = np.array([np.linalg.eigvalsh(P.M_of(x, np.array([*theta_M, 0, 0]))) for x in qq])
    m0m, m0p = ev[:, 0].min() * (1 - 1e-6), ev[:, 1].max() * (1 + 1e-6)
    return dict(nprime=nprime, ce=ce, cC=max(cC, 0.0) * reg["Vbar"], DM=DM, nB=nB,
                m0minus=m0m, m0plus=m0p, Phi0max=reg["Phi0max"], D=reg["D"], Vbar=reg["Vbar"],
                thPhi=thPhi, theta_M=np.asarray(theta_M), q2range=reg["q2range"])


def theta_M_for(fam):
    scales = np.array(P.FAMILIES[fam]["scale_p"])
    cstar = 2.0 / (1 / scales.min() + 1 / scales.max())
    return cstar * P.P_NOM
