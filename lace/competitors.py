"""Re-implementations of the comparator controllers of the paper.

The gains used in the paper are set in experiments/cases.py; where they differ from the defaults below, they were
chosen on the development sequence (see README).


HartPILSTM: R. G. Hart et al., "Lyapunov-based physics-informed LSTM ...",
  IEEE CSL 8 (2024); equations (2-4)-(2-18) and Table 2-1 of R. G. Hart,
  PhD dissertation, Univ. Florida (Sec. 2.1).  Blocks M, C, F (planar arm,
  G = 0), each = DNN (4 hidden tanh layers x 7) + continuous-time LSTM
  (2 neurons) + output layer; 817 adaptive weights.
PanCEL: Y. Pan et al., "Bioinspired composite learning control under
  discontinuous friction for industrial robots", arXiv:2206.12195,
  eqs. (11), (14)-(19), experimental gains of Sec. 5.  The filtered
  regressor avoids acceleration through d/dt(M qd) = M qdd + C qd + C^T qd.
"""
import numpy as np
from .lstm import LSTMBlock


class DNN:
    def __init__(self, nin, nout, width, layers, rng):
        sizes = [nin] + [width] * layers + [nout]
        self.W = [rng.uniform(-1, 1, (a + 1, b)) for a, b in zip(sizes[:-1], sizes[1:])]

    @property
    def n(self):
        return sum(w.size for w in self.W)

    def flat(self):
        return np.concatenate([w.ravel(order="F") for w in self.W])

    def set_flat(self, v):
        o = 0
        for k, w in enumerate(self.W):
            self.W[k] = v[o:o + w.size].reshape(w.shape, order="F")
            o += w.size

    def eval(self, x):
        L = len(self.W)
        a, pre, val = [], [], x
        for k in range(L):
            a.append(np.concatenate([val, [1.0]]))
            pre.append(self.W[k].T @ a[k])
            val = np.tanh(pre[k]) if k < L - 1 else pre[k]
        y = val
        sens = np.eye(y.size)
        pieces = [None] * L
        for k in range(L - 1, -1, -1):
            pieces[k] = sens @ np.kron(np.eye(self.W[k].shape[1]), a[k][None, :])
            if k > 0:
                sens = sens @ self.W[k][:-1, :].T @ np.diag(1 - np.tanh(pre[k - 1]) ** 2)
        return y, np.hstack(pieces)


class HartBlock:
    def __init__(self, nin, nout, bc, bh, gd, gl, rng):
        self.dnn = DNN(nin, nout, 7, 4, rng)
        self.lstm = LSTMBlock(nin, nout, 2, bc, bh, 1e9, rng)
        self.lstm.w = rng.uniform(-1, 1, self.lstm.nw)          # U(-1,1), incl. output layer
        self.c, self.h = np.zeros(2), np.zeros(2)
        self.gd, self.gl = gd, gl

    def eval(self, x):
        yd, Jd = self.dnn.eval(x)
        yl, cd, hd, Jl = self.lstm.forward(x, self.c, self.h, jac=True)
        return yd + yl, Jd, Jl, cd, hd


class HartPILSTM:
    """Gains of Table 2-1 (developed method)."""

    def __init__(self, seed=2403, alpha=7.0, k1=0.8, k2=0.6, k3=0.7, k4=0.2):
        rng = np.random.default_rng(seed)
        self.M = HartBlock(2, 4, 5.9, 2.7, 1.2, 1.0, rng)
        self.C = HartBlock(4, 4, 7.6, 7.7, 3.6, 10.8, rng)
        self.F = HartBlock(2, 2, 1.6, 2.0, 1.9, 9.2, rng)
        self.alpha, self.k1, self.k2, self.k3, self.k4 = alpha, k1, k2, k3, k4
        nW = sum(b.dnn.n + b.lstm.nw for b in (self.M, self.C, self.F))
        assert nW == 817, nW

    def step(self, q, qd, ref, dt):
        qdes, vdes, ades = ref
        a = self.alpha
        e = q - qdes
        ed = qd - vdes
        r = ed + a * e
        v = vdes - a * e
        nu = ades - a * ed
        yM, JdM, JlM, cdM, hdM = self.M.eval(q)
        yC, JdC, JlC, cdC, hdC = self.C.eval(np.concatenate([q, qd]))
        yF, JdF, JlF, cdF, hdF = self.F.eval(qd)
        A = np.kron(nu[None, :], np.eye(2))
        V = np.kron(v[None, :], np.eye(2))
        rho = self.k2 + self.k3 * np.linalg.norm(V, 2) + self.k4 * np.linalg.norm(A, 2)
        tau = V @ yC + yF - self.k1 * r - e + A @ yM - np.sign(r) * rho
        # adaptation (2-15)-(2-17), forward Euler at the sampling period
        for blk, J_d, J_l, reg in ((self.M, JdM, JlM, A.T @ r), (self.C, JdC, JlC, V.T @ r), (self.F, JdF, JlF, r)):
            blk.dnn.set_flat(blk.dnn.flat() - dt * blk.gd * (J_d.T @ reg))
            blk.lstm.w = blk.lstm.w - dt * blk.gl * (J_l.T @ reg)
        for blk, cd, hd in ((self.M, cdM, hdM), (self.C, cdC, hdC), (self.F, cdF, hdF)):
            blk.c = blk.c + dt * cd
            blk.h = blk.h + dt * hd
        return tau, e


# --------------------------------------------------------------------------
def _Ymom(q, qd):
    """M(q) qd = Ymom theta (theta = [p1,p2,p3,fd1,fd2])."""
    c2 = np.cos(q[1])
    return np.array([[qd[0], qd[1], c2 * (2 * qd[0] + qd[1]), 0, 0],
                     [0, qd[0] + qd[1], c2 * qd[0], 0, 0]])


def _Yrest(q, qd):
    """-C^T qd + F qd = Yrest theta;  C^T qd = [0, -p3 s2 qd1 (qd1+qd2)]."""
    s2 = np.sin(q[1])
    return np.array([[0, 0, 0, qd[0], 0],
                     [0, 0, s2 * qd[0] * (qd[0] + qd[1]), 0, qd[1]]])


class PanCEL:
    """Composite error learning robot control.  Gains: Lambda1 = 4 I,
    Lambda2 = 6 I (first two joints of the paper), alpha_f = 5, tau_d = 4 s,
    gamma = 0.15, kappa = 0.5, sigma_0 = 0.1, W(0) = 0.  The excitation time
    T_e is the first time lambda_min(Theta) >= sigma_e (not specified in the
    paper; declared here)."""

    def __init__(self, regressor, Ts, L1=4.0, L2=6.0, af=5.0, taud=4.0, gamma=0.15, kappa=0.5,
                 sigma0=0.1, cw=12.0, sigma_e=1e-3):
        self.Y = regressor
        self.Ts = Ts
        self.L1, self.L2, self.af, self.gamma, self.kappa, self.sigma0, self.cw = L1, L2, af, gamma, kappa, sigma0, cw
        self.sigma_e = sigma_e
        self.W = np.zeros(5)
        self.zmom = None
        self.zrest = np.zeros((2, 5))
        self.ztau = np.zeros(2)
        self.nwin = int(round(taud / Ts))
        self.buf_T = np.zeros((self.nwin, 5, 5))
        self.buf_N = np.zeros((self.nwin, 5))
        self.Theta, self.N = np.zeros((5, 5)), np.zeros(5)
        self.k = 0
        self.Te = None
        self.Theta_e = self.N_e = None

    def step(self, q, qd, ref, tau_applied, dt, t):
        qdes, vdes, ades = ref
        e1 = qdes - q
        e1d = vdes - qd
        e2 = e1d + self.L1 * e1
        qr = vdes + self.L1 * e1
        # regressor at the desired trajectory (H) and at qdot_r (friction)
        Yd = self.Y(qdes, vdes, ades, vdes).copy()
        Yd[:, 3:5] = np.diag(qr)
        tau = e1 + self.L2 * e2 + Yd @ self.W
        # filtered regressor and torque (alpha/(s+alpha)), exact derivative trick
        Ym = _Ymom(q, qd)
        if self.zmom is None:
            self.zmom = Ym.copy()
        PhiF = self.af * (Ym - self.zmom) + self.zrest      # filtered [M qdd + C qd + F]
        tauF = self.ztau
        self.zmom += dt * self.af * (Ym - self.zmom)
        self.zrest += dt * self.af * (_Yrest(q, qd) - self.zrest)
        self.ztau += dt * self.af * (tau_applied - self.ztau)
        # sliding-window excitation matrix (16) and data memory (17)
        i = self.k % self.nwin
        dT = PhiF.T @ PhiF * dt
        dN = PhiF.T @ tauF * dt
        self.Theta += dT - self.buf_T[i]
        self.N += dN - self.buf_N[i]
        self.buf_T[i], self.buf_N[i] = dT, dN
        self.k += 1
        if self.Te is None and np.linalg.eigvalsh(self.Theta)[0] >= self.sigma_e:
            self.Te, self.Theta_e, self.N_e = t, self.Theta.copy(), self.N.copy()
        if self.Te is None:
            xi = self.N - self.Theta @ self.W
        else:
            xi = self.N_e - self.Theta_e @ self.W
        nW = np.linalg.norm(self.W)
        if nW < self.cw:
            sig = 0.0
        elif nW > 2 * self.cw:
            sig = self.sigma0
        else:
            sig = self.sigma0 * (nW / self.cw - 1)
        self.W = self.W + dt * self.gamma * (Yd.T @ e2 + self.kappa * xi - sig * self.W)
        return tau, -e1


class WangETCLRC:
    """Dynamic event-triggered composite learning robot control, exactly as in
    Algorithm 1 of Q. Wang, T. Shi, C. Wen, Y. Pan, IEEE TIE 72(12), 2025:
      e = q_d - q, e_s = qdot_r - qdot, qdot_r = qdot_d + Lambda e     (sliding var.)
      z = e_s(t) - e_s(t_k);  trigger iff ||z|| >= g ||e_s|| + mu,  gdot = -c g
      at a trigger: tau = K e_s + U^T(q,qd,qdot_r,qddot_r) W,
                    W += Ts Gamma [U e_s + kappa1 U_s eps + kappa2 xi]
      otherwise tau and W are held (ZOH).
      eps = tau_s - U_s^T W (filtered, L(s)=nu/(s+nu)),
      H = int_{t-taud}^t U_s U_s^T, phi = int U_s tau_s,
      xi = phi - H W if sigma_min(H) improved (te <- t), else phi(te) - H(te) W.
    Viscous friction D qdot (actual velocity, eq. (2)) is linear in (fd1, fd2)."""

    def __init__(self, regressor, Ts, K=10.0, Lam=3.0, nu=15.0, taud=25.0, Gamma=0.4, k1=1.0, k2=1.0,
                 mu=0.03, c=2e-4, g0=0.02):
        self.Y, self.Ts = regressor, Ts
        self.K, self.Lam, self.nu, self.Gamma, self.k1, self.k2 = K, Lam, nu, Gamma, k1, k2
        self.mu, self.c, self.g = mu, c, g0
        self.W = np.zeros(5)
        self.zmom = None
        self.zrest = np.zeros((2, 5))
        self.ztau = np.zeros(2)
        self.nwin = int(round(taud / Ts))
        self.buf_H = np.zeros((self.nwin, 5, 5))
        self.buf_p = np.zeros((self.nwin, 5))
        self.H, self.phi = np.zeros((5, 5)), np.zeros(5)
        self.k = 0
        self.sig_c, self.H_e, self.phi_e = 0.0, None, None
        self.es_k = None
        self.tau_held = np.zeros(2)
        self.triggered = False

    def step(self, q, qd, ref, tau_applied, dt, t):
        qdes, vdes, ades = ref
        e = qdes - q
        ed = vdes - qd
        qr = vdes + self.Lam * e
        qrr = ades + self.Lam * ed
        es = qr - qd
        # filtered regressor U_s and filtered torque tau_s (exact, no acceleration)
        Ym = _Ymom(q, qd)
        if self.zmom is None:
            self.zmom = Ym.copy()
        Us = self.nu * (Ym - self.zmom) + self.zrest
        taus = self.ztau
        self.zmom += dt * self.nu * (Ym - self.zmom)
        self.zrest += dt * self.nu * (_Yrest(q, qd) - self.zrest)
        self.ztau += dt * self.nu * (tau_applied - self.ztau)
        i = self.k % self.nwin
        dH = Us.T @ Us * dt
        dp = Us.T @ taus * dt
        self.H += dH - self.buf_H[i]
        self.phi += dp - self.buf_p[i]
        self.buf_H[i], self.buf_p[i] = dH, dp
        self.k += 1
        sig = float(np.linalg.svd(self.H, compute_uv=False)[-1])
        # Algorithm 1, lines 7-13: executed at every sample
        if sig > self.sig_c:
            xi = self.phi - self.H @ self.W
            self.sig_c, self.H_e, self.phi_e = sig, self.H.copy(), self.phi.copy()
        elif self.H_e is not None:
            xi = self.phi_e - self.H_e @ self.W
        else:
            xi = np.zeros(5)
        # trigger (5)-(6)
        if self.es_k is None:
            fire = True
        else:
            fire = np.linalg.norm(es - self.es_k) >= self.g * np.linalg.norm(es) + self.mu
        self.g += dt * (-self.c * self.g)
        if fire:
            eps = taus - Us @ self.W
            U = self.Y(q, qd, qrr, qr)                   # H = M qrr + C qr + D qdot  (eq. 2)
            self.tau_held = self.K * es + U @ self.W
            self.W = self.W + dt * self.Gamma * (U.T @ es + self.k1 * (Us.T @ eps) + self.k2 * xi)
            self.es_k = es.copy()
        self.triggered = fire
        return self.tau_held, -e
