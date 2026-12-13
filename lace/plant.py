"""Two-link planar (horizontal) direct-drive robot with hidden CTMC modes.

theta = [p1, p2, p3, fd1, fd2]
M(q)  = [[p1 + 2 p3 c2, p2 + p3 c2], [p2 + p3 c2, p2]]
C     = p3 s2 [[-qd2, -(qd1 + qd2)], [qd1, 0]]
F     = diag(fd1, fd2) qd,   G = 0
Dynamics:  M qdd + C qd + F + d = u,   |d_i| <= d_bar (componentwise).
Nominal parameters follow the two-link benchmark of Hart et al. (2024).
"""
import numpy as np

P_NOM = np.array([3.473, 0.196, 0.242])
FD_NOM = np.array([5.3, 1.1])
THETA_NOM = np.concatenate([P_NOM, FD_NOM])

FAMILIES = {
    # three modes = low / nominal / high
    # prior mode boxes: relative half-widths (5% on inertia, 8% on friction)
    "inertia": dict(scale_p=[0.72, 1.00, 1.32], scale_f=[1.0, 1.0, 1.0],
                    rel=np.array([0.05, 0.05, 0.05, 0.08, 0.08])),
    "friction": dict(scale_p=[1.0, 1.0, 1.0], scale_f=[0.45, 1.00, 1.90],
                     rel=np.array([0.05, 0.05, 0.05, 0.08, 0.08])),
}


def mode_params(family):
    f = FAMILIES[family]
    th = np.array([np.concatenate([P_NOM * sp, FD_NOM * sf])
                   for sp, sf in zip(f["scale_p"], f["scale_f"])])  # (3,5)
    lo = th * (1 - f["rel"])
    hi = th * (1 + f["rel"])
    return th, lo, hi


def M_of(q2, th):
    c2 = np.cos(q2)
    p1, p2, p3 = th[0], th[1], th[2]
    return np.array([[p1 + 2 * p3 * c2, p2 + p3 * c2], [p2 + p3 * c2, p2]])


def C_of(q2, qd, th):
    s2 = np.sin(q2)
    p3 = th[2]
    return p3 * s2 * np.array([[-qd[1], -(qd[0] + qd[1])], [qd[0], 0.0]])


def regressor(q, qd, a, vref):
    """Y(q,qd,a,vref) theta = M(q) a + C(q,qd) vref + F(qd).  Independent reference implementation (tests)."""
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    a1, a2 = a
    v1, v2 = qd
    w1, w2 = vref
    return np.array([
        [a1, a2, 2 * c2 * a1 + c2 * a2 - s2 * v2 * w1 - s2 * (v1 + v2) * w2, v1, 0.0],
        [0.0, a1 + a2, c2 * a1 + s2 * v1 * w1, 0.0, v2],
    ])


def mass_regressor_quad(q2, r):
    """m(r) with r^T M(q,theta) r = m(r)^T theta (only p-coordinates)."""
    c2 = np.cos(q2)
    r1, r2 = r
    return np.array([r1 * r1, 2 * r1 * r2 + r2 * r2, 2 * c2 * r1 * r1 + 2 * c2 * r1 * r2, 0.0, 0.0])


def accel(q, qd, u, d, th):
    M = M_of(q[1], th)
    rhs = u - C_of(q[1], qd, th) @ qd - th[3:5] * qd - d
    return np.linalg.solve(M, rhs)


# ---------------------------------------------------------------- reference
class Reference:
    """Smooth (C^infinity) two-sine reference per joint.

    q_d,i(t) = sum_k a_ik sin(w_ik t + phi_ik)
    """

    def __init__(self, amp, freq, phase):
        self.a = np.asarray(amp, float)    # (2, K)
        self.w = np.asarray(freq, float)
        self.p = np.asarray(phase, float)

    def __call__(self, t):
        arg = self.w * t + self.p
        s, c = np.sin(arg), np.cos(arg)
        a, w = self.a, self.w
        q = (a * s).sum(1)
        v = (a * w * c).sum(1)
        acc = -(a * w ** 2 * s).sum(1)
        jerk = -(a * w ** 3 * c).sum(1)
        return q, v, acc, jerk

    def bounds(self):
        """Componentwise sup |q_d^(k)| for k = 0..3 (exact triangle bounds)."""
        a, w = np.abs(self.a), np.abs(self.w)
        return [(a * w ** k).sum(1) for k in range(4)]


DEFAULT_REF = Reference(amp=[[0.45, 0.20], [0.50, 0.25]],
                        freq=[[1.0, 2.6], [1.3, 3.0]],
                        phase=[[0.0, 0.0], [0.4, 0.0]])


# ---------------------------------------------------------------- CTMC
GENERATOR = np.array([[-1 / 6, 1 / 12, 1 / 12],
                      [1 / 12, -1 / 6, 1 / 12],
                      [1 / 12, 1 / 12, -1 / 6]])


def sample_ctmc(Q, s0, T, rng):
    times, modes = [0.0], [s0]
    t, s = 0.0, s0
    while True:
        rate = -Q[s, s]
        t += rng.exponential(1.0 / rate)
        if t >= T:
            break
        p = Q[s].copy()
        p[s] = 0.0
        s = int(rng.choice(len(p), p=p / p.sum()))
        times.append(t)
        modes.append(s)
    return np.array(times), np.array(modes)


def reference_interval(ref, t0, t1):
    """Interval enclosure of (q_d, qdot_d, qddot_d) over [t0, t1]."""
    if hasattr(ref, "interval"):
        return ref.interval(t0, t1)
    from .iv import I, iv_sin, iv_cos
    t = I(t0, t1)
    n = ref.a.shape[0]
    out = [[I(0.0) for _ in range(n)] for _ in range(3)]
    for i in range(n):
        for k in range(ref.a.shape[1]):
            a, w, p = ref.a[i, k], ref.w[i, k], ref.p[i, k]
            arg = t * w + p
            s, c = iv_sin(arg), iv_cos(arg)
            out[0][i] = out[0][i] + s * a
            out[1][i] = out[1][i] + c * (a * w)
            out[2][i] = out[2][i] - s * (a * w * w)
    return out


class PickPlace:
    """Pick-and-place reference: holds at poses joined by septic (C^3,
    zero velocity/acceleration/jerk at both ends) point-to-point moves.
    s(tau) = 35 tau^4 - 84 tau^5 + 70 tau^6 - 20 tau^7."""

    def __init__(self, poses, move=1.5, hold=1.5):
        self.P = np.asarray(poses, float)
        self.move, self.hold = move, hold
        self.per = move + hold
        c = np.array([-20, 70, -84, 35, 0, 0, 0, 0], float)        # highest power first
        self.s = [np.poly1d(c)]
        for _ in range(4):
            self.s.append(self.s[-1].deriv())
        # exact sup of |s^(k)| on [0,1], k=1..4, via critical points of s^(k)
        self.smax = []
        for k in range(1, 5):
            pk, dk = self.s[k], self.s[k].deriv()
            cand = [0.0, 1.0] + [r.real for r in dk.r if abs(r.imag) < 1e-12 and 0 <= r.real <= 1]
            self.smax.append(max(abs(pk(x)) for x in cand) * (1 + 1e-9))
        dP = np.abs(np.diff(np.vstack([self.P, self.P[:1]]), axis=0)).max(0)
        self.dmax = dP

    def __call__(self, t):
        k = int(np.floor(t / self.per))
        tl = t - k * self.per
        a, b = self.P[k % len(self.P)], self.P[(k + 1) % len(self.P)]
        if tl < self.hold:
            return a.copy(), np.zeros(2), np.zeros(2), np.zeros(2)
        tau = (tl - self.hold) / self.move
        d = b - a
        out = [a + d * self.s[0](tau)]
        for j in range(1, 4):
            out.append(d * self.s[j](tau) / self.move ** j)
        return out[0], out[1], out[2], out[3]

    def bounds(self):
        b = [np.abs(self.P).max(0)]
        for j in range(1, 4):
            b.append(self.dmax * self.smax[j - 1] / self.move ** j)
        return b

    def interval(self, t0, t1):
        """rigorous enclosure over [t0,t1] via the sup of the next derivative"""
        from .iv import I
        T = t1 - t0
        q, v, a, _ = self(t0)
        b = self.bounds()
        jerk = self.dmax * self.smax[2] / self.move ** 3
        out = [[I.pm(q[i], T * b[1][i] + 1e-12) for i in range(2)],
               [I.pm(v[i], T * b[2][i] + 1e-12) for i in range(2)],
               [I.pm(a[i], T * jerk[i] + 1e-12) for i in range(2)]]
        return out


PICK_PLACE = PickPlace(poses=[[0.0, 0.0], [0.5, -0.3], [-0.3, 0.4], [0.4, 0.3], [-0.4, -0.3]], move=1.5, hold=1.5)
