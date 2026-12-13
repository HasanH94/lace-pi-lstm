"""Certified region constants over time cells of the reference.

Region: t in [0, T], |e_i| <= ebar_i, |r_i| <= rbar_i (box containing the
barrier sublevel set), every mode box of the family.  The reference is
evaluated in interval arithmetic on cells [t_j, t_{j+1}], which keeps the
correlation between q_d, qdot_d, qddot_d that a componentwise max loses.
"""
import numpy as np
from .iv import I, iv_sin, iv_cos
from . import plant as P


def ref_cells(ref, T, dt):
    edges = np.arange(0.0, T + dt, dt)
    t = I(edges[:-1], edges[1:])
    out = [[None] * 2 for _ in range(4)]
    for i in range(2):
        acc = [I(0.0), I(0.0), I(0.0), I(0.0)]
        for k in range(ref.a.shape[1]):
            a, w, p = ref.a[i, k], ref.w[i, k], ref.p[i, k]
            arg = t * w + p
            s, c = iv_sin(arg), iv_cos(arg)
            acc[0] = acc[0] + s * a
            acc[1] = acc[1] + c * (a * w)
            acc[2] = acc[2] - s * (a * w * w)
            acc[3] = acc[3] - c * (a * w ** 3)
        for kk in range(4):
            out[kk][i] = acc[kk]
    return out  # out[derivative][joint] -> I over cells


def Ytheta(c2, s2, qd, a, w, th):
    """interval of Y(q,qd,a,w) theta, th list of 5 intervals/floats."""
    y1 = a[0] * th[0] + a[1] * th[1] + (c2 * a[0] * 2 + c2 * a[1] - s2 * qd[1] * w[0]
                                        - s2 * (qd[0] + qd[1]) * w[1]) * th[2] + qd[0] * th[3]
    y2 = (a[0] + a[1]) * th[1] + (c2 * a[0] + s2 * qd[0] * w[0]) * th[2] + qd[1] * th[4]
    return y1, y2


def norm2_upper(y1, y2):
    return float(np.sqrt(y1.mag ** 2 + y2.mag ** 2).max())


def region(fam, ref, alpha, ebar, rbar, dbar, T=40.0, dt=0.005):
    th, lo, hi = P.mode_params(fam)
    hull_lo, hull_hi = lo.min(0), hi.max(0)
    thPhi = 0.5 * (hull_lo + hull_hi)
    R = ref_cells(ref, T, dt)
    ebar, rbar = np.asarray(ebar, float), np.asarray(rbar, float)
    eI = [I(-ebar[i], ebar[i]) for i in range(2)]
    rI = [I(-rbar[i], rbar[i]) for i in range(2)]
    edot = [rI[i] - eI[i] * alpha for i in range(2)]
    q2 = R[0][1] + eI[1]
    c2, s2 = iv_cos(q2), iv_sin(q2)
    qd = [R[1][i] + edot[i] for i in range(2)]
    v = [R[1][i] - eI[i] * alpha for i in range(2)]
    nu = [R[2][i] - edot[i] * alpha for i in range(2)]
    y1, y2 = Ytheta(c2, s2, qd, nu, v, [I(x) for x in thPhi])
    Phi0max = norm2_upper(y1, y2)
    D = 0.0
    Phimax = 0.0
    for s in range(3):
        d = [I(thPhi[j] - hi[s, j], thPhi[j] - lo[s, j]) for j in range(5)]
        z1, z2 = Ytheta(c2, s2, qd, nu, v, d)
        D = max(D, norm2_upper(z1, z2))
        b = [I(lo[s, j], hi[s, j]) for j in range(5)]
        z1, z2 = Ytheta(c2, s2, qd, nu, v, b)
        Phimax = max(Phimax, norm2_upper(z1, z2))
    D += np.sqrt(2) * dbar
    Vbar = float(np.sqrt(qd[0].mag ** 2 + qd[1].mag ** 2).max())
    q2range = (float(q2.lo.min()), float(q2.hi.max()))
    return dict(thPhi=thPhi, Phi0max=Phi0max, D=D, Phimax=Phimax, Vbar=Vbar, q2range=q2range,
                cells=R, ebar=ebar, rbar=rbar)
