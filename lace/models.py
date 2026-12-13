"""Plant models with float and interval (certified) evaluations.

Every guard quantity used by the supervisor is computed here, as outward-
rounded interval enclosures over (state box) x (mode parameter boxes) x
(disturbance box).  A point state is a degenerate interval.

Notation follows the paper:  e = q - q_d, r = edot + alpha e,
v = qdot_d - alpha e, nu = qddot_d - alpha edot,
Phi_s = M_s nu + C_s v + G_s + F_s,  W = alpha|e|^2 + k|r|^2,
barrier S = 1/2(|e|^2 + mu r^T M0 r).
"""
import itertools
import math
import numpy as np
from .iv import I, iv_sin, iv_cos


def iv_tanh(x: I) -> I:
    lo = np.nextafter(np.tanh(x.lo), -np.inf)
    hi = np.nextafter(np.tanh(x.hi), np.inf)
    return I(np.maximum(lo, -1.0), np.minimum(hi, 1.0))


def iv_abs(x: I) -> I:
    lo = np.where((x.lo <= 0) & (x.hi >= 0), 0.0, np.minimum(np.abs(x.lo), np.abs(x.hi)))
    return I(lo, x.mag)


def split_boxes(lo, hi, idx, nsplit):
    """Split coordinates idx of the box into nsplit pieces; returns (lo, hi)
    arrays of shape (nb, p)."""
    grids = [np.linspace(lo[j], hi[j], nsplit + 1) for j in idx]
    los, his = [], []
    for comb in itertools.product(range(nsplit), repeat=len(idx)):
        l, h = lo.copy(), hi.copy()
        for k, j in enumerate(idx):
            l[j], h[j] = grids[k][comb[k]], grids[k][comb[k] + 1]
        los.append(l)
        his.append(h)
    return np.array(los), np.array(his)


# =====================================================================
class TwoLink:
    n = 2
    p = 5
    name = "two_link"

    def __init__(self, theta_true, lo, hi, theta_M, alpha, k, mu, dbar, Q, nsplit=2):
        self.th_true = np.asarray(theta_true)      # (N,5) true mode params (sim only)
        self.lo, self.hi = np.asarray(lo), np.asarray(hi)   # (N,5) mode boxes
        self.N = self.lo.shape[0]
        self.thM = np.asarray(theta_M)             # (3,) barrier inertia params
        self.alpha, self.k, self.mu, self.dbar = alpha, k, mu, dbar
        self.Q = np.asarray(Q)
        # sub-boxes (split the three inertial coordinates) for every mode
        sl, sh, sm = [], [], []
        for s in range(self.N):
            a, b = split_boxes(self.lo[s], self.hi[s], [0, 1, 2], nsplit)
            sl.append(a)
            sh.append(b)
            sm += [s] * len(a)
        self.sub_lo, self.sub_hi = np.vstack(sl), np.vstack(sh)
        self.sub_mode = np.array(sm)
        self.thP = [I(self.sub_lo[:, j], self.sub_hi[:, j]) for j in range(5)]

    # ---------------- float model (simulation truth & controller) --------
    def M(self, q, th):
        c2 = np.cos(q[1])
        return np.array([[th[0] + 2 * th[2] * c2, th[1] + th[2] * c2], [th[1] + th[2] * c2, th[1]]])

    def M0(self, q):
        return self.M(q, self.thM)

    def accel(self, q, qd, u, d, th):
        s2 = np.sin(q[1])
        Cqd = th[2] * s2 * np.array([-(qd[1] * qd[0]) - (qd[0] + qd[1]) * qd[1], qd[0] ** 2])
        rhs = u - Cqd - th[3:5] * qd - d
        return np.linalg.solve(self.M(q, th), rhs)

    def regressor(self, q, qd, a, v):
        c2, s2 = np.cos(q[1]), np.sin(q[1])
        return np.array([
            [a[0], a[1], 2 * c2 * a[0] + c2 * a[1] - s2 * qd[1] * v[0] - s2 * (qd[0] + qd[1]) * v[1], qd[0], 0.0],
            [0.0, a[0] + a[1], c2 * a[0] + s2 * qd[0] * v[0], 0.0, qd[1]]])

    def history_eps(self, q, eps_a, s):
        """componentwise radius eps_{i,s} of eq. (16) for a bounded-error
        acceleration measurement (exact q, qdot and applied torque)."""
        c2 = abs(np.cos(q[1]))
        hi = self.hi[s]
        m11 = hi[0] + 2 * hi[2] * c2
        m12 = hi[1] + hi[2] * c2
        m22 = hi[1]
        eps = np.array([(m11 + m12) * eps_a, (m12 + m22) * eps_a]) + self.dbar
        return eps * (1 + 1e-9) + 1e-12

    # ---------------- interval helpers ----------------------------------
    def _signals(self, q, qd, ref):
        """ref = (qdes, vdes, ades) as lists of I; q, qd lists of I."""
        a = self.alpha
        e = [q[i] - ref[0][i] for i in range(2)]
        ed = [qd[i] - ref[1][i] for i in range(2)]
        r = [ed[i] + e[i] * a for i in range(2)]
        v = [ref[1][i] - e[i] * a for i in range(2)]
        nu = [ref[2][i] - ed[i] * a for i in range(2)]
        return e, ed, r, v, nu

    def W_lower(self, e, r):
        return float((e[0].sq() * self.alpha + e[1].sq() * self.alpha
                      + r[0].sq() * self.k + r[1].sq() * self.k).lo.min())

    def barrier_upper(self, q, e, r):
        c2 = iv_cos(q[1])
        p1, p2, p3 = self.thM
        M11 = c2 * (2 * p3) + p1
        M12 = c2 * p3 + p2
        rMr = r[0].sq() * M11 + r[0] * r[1] * M12 * 2 + r[1].sq() * p2
        return float(((e[0].sq() + e[1].sq()) * 0.5 + rMr * (0.5 * self.mu)).hi.max())

    def H_upper(self, q, qd, e, r, v, nu):
        """Upper bound of H = max_s h_s, eq. (37), full simplex."""
        c2, s2 = iv_cos(q[1]), iv_sin(q[1])
        # Y^T r  (coefficients of theta in r^T Phi)
        Y = [[nu[0], nu[1], c2 * nu[0] * 2 + c2 * nu[1] - s2 * qd[1] * v[0] - s2 * (qd[0] + qd[1]) * v[1], qd[0], I(0.0)],
             [I(0.0), nu[0] + nu[1], c2 * nu[0] + s2 * qd[0] * v[0], I(0.0), qd[1]]]
        YTr = [Y[0][j] * r[0] + Y[1][j] * r[1] for j in range(5)]
        m = [r[0].sq(), r[0] * r[1] * 2 + r[1].sq(), (r[0].sq() + r[0] * r[1]) * (c2 * 2), I(0.0), I(0.0)]
        base = e[0] * r[0] + e[1] * r[1] + (r[0].sq() + r[1].sq()) * self.k \
            + (iv_abs(r[0]) + iv_abs(r[1])) * self.dbar
        best = -np.inf
        for s in range(self.N):
            qs = -self.Q[s, s]
            tot = base
            for j in range(5):
                cj = -YTr[j] - m[j] * (0.5 * qs)
                tot = tot + cj * I(self.lo[s, j], self.hi[s, j])
            for l in range(self.N):
                if l == s:
                    continue
                for j in range(3):
                    tot = tot + m[j] * I(self.lo[l, j], self.hi[l, j]) * (0.5 * self.Q[s, l])
            val = float(tot.hi.max())
            if math.isnan(val):                       # upper bound: never let a NaN be swallowed by max()
                return math.inf
            best = max(best, val)
        return best

    def Rx_upper(self, q, qd, e, r, v, nu, u):
        """Upper bound of H + r^T u with the torque error grouped as
        r^T (u - Phi_s), which keeps the u/Phi cancellation in the box."""
        c2, s2 = iv_cos(q[1]), iv_sin(q[1])
        m = [r[0].sq(), r[0] * r[1] * 2 + r[1].sq(), (r[0].sq() + r[0] * r[1]) * (c2 * 2), I(0.0), I(0.0)]
        base = e[0] * r[0] + e[1] * r[1] + (r[0].sq() + r[1].sq()) * self.k \
            + (iv_abs(r[0]) + iv_abs(r[1])) * self.dbar
        best = -np.inf
        for s in range(self.N):
            th = [I(self.lo[s, j], self.hi[s, j]) for j in range(5)]
            P1 = nu[0] * th[0] + nu[1] * th[1] + (c2 * nu[0] * 2 + c2 * nu[1] - s2 * qd[1] * v[0]
                                                   - s2 * (qd[0] + qd[1]) * v[1]) * th[2] + qd[0] * th[3]
            P2 = (nu[0] + nu[1]) * th[1] + (c2 * nu[0] + s2 * qd[0] * v[0]) * th[2] + qd[1] * th[4]
            tot = base + r[0] * (-P1 + u[0]) + r[1] * (-P2 + u[1])
            qs = -self.Q[s, s]
            for j in range(3):
                tot = tot - m[j] * th[j] * (0.5 * qs)
            for l in range(self.N):
                if l == s:
                    continue
                for j in range(3):
                    tot = tot + m[j] * I(self.lo[l, j], self.hi[l, j]) * (0.5 * self.Q[s, l])
            val = float(tot.hi.max())
            if math.isnan(val):                       # upper bound: never let a NaN be swallowed by max()
                return math.inf
            best = max(best, val)
        return best

    def _Minv_n(self, q, qd, u, d_iv):
        """interval (num1, num2, det) with qdd = (num1, num2)/det over all
        sub-boxes (vectorised)."""
        c2, s2 = iv_cos(q[1]), iv_sin(q[1])
        p1, p2, p3, f1, f2 = [self.thP[j] for j in range(5)]
        # each mode's friction box per sub-box
        f1 = I(self.lo[self.sub_mode, 3], self.hi[self.sub_mode, 3])
        f2 = I(self.lo[self.sub_mode, 4], self.hi[self.sub_mode, 4])
        M11 = p1 + p3 * c2 * 2
        M12 = p2 + p3 * c2
        M22 = p2
        det = p2 * (p1 - p2) - (p3 * c2).sq()
        Cq1 = (qd[0] * qd[1] + (qd[0] + qd[1]) * qd[1]) * s2 * p3   # = -(C qd)_1
        Cq2 = qd[0].sq() * s2 * p3                                  # = (C qd)_2
        n1 = Cq1 - f1 * qd[0] - d_iv + u[0]
        n2 = -Cq2 - f2 * qd[1] - d_iv + u[1]
        return M11, M12, M22, det, n1, n2

    def accel_hull(self, q, qd, u):
        d_iv = I(-self.dbar, self.dbar)
        M11, M12, M22, det, n1, n2 = self._Minv_n(q, qd, u, d_iv)
        a1 = (M22 * n1 - M12 * n2) / det
        a2 = (M11 * n2 - M12 * n1) / det
        return I(np.array([a1.lo.min(), a2.lo.min()]), np.array([a1.hi.max(), a2.hi.max()]))

    def Ebar(self, q, qd, e, r, nu, u):
        """certified upper bound on sup_s dS_s/dt(u) (Corollary 1, E-bar).
        Uses rdot = M_s^{-1}(u - M_s nu - C_s qdot - F_s qdot - d), i.e. the
        identity M_s rdot + C_s r = u - Phi_s - d with v + r = qdot, which
        keeps the cancellation between qddot and nu inside the enclosure."""
        mu = self.mu
        c2, s2 = iv_cos(q[1]), iv_sin(q[1])
        p1, p2, p3 = self.thM
        w1 = r[0] * (c2 * (2 * p3) + p1) + r[1] * (c2 * p3 + p2)
        w2 = r[0] * (c2 * p3 + p2) + r[1] * p2
        d_iv = I(-self.dbar, self.dbar)
        M11, M12, M22, det, n1, n2 = self._Minv_n(q, qd, u, d_iv)
        m1 = n1 - (M11 * nu[0] + M12 * nu[1])
        m2 = n2 - (M12 * nu[0] + M22 * nu[1])
        num = w1 * (M22 * m1 - M12 * m2) + w2 * (M11 * m2 - M12 * m1)
        nh = num.hi
        part = np.where(nh >= 0, nh / det.lo, nh / det.hi) * mu
        part = np.nextafter(part, np.inf)
        rest = -(e[0].sq() + e[1].sq()) * self.alpha + e[0] * r[0] + e[1] * r[1] \
            - (r[0].sq() * 2 + r[0] * r[1] * 2) * (s2 * qd[1]) * (0.5 * mu * p3)
        return float(part.max() + rest.hi.max())
