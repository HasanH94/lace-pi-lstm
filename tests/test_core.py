"""Unit checks of the certified building blocks against sampled truth.

    python -m tests.test_core      (exit code 1 if any check fails)
"""
import sys
import numpy as np
from lace.iv import I
from lace import plant as PL
from lace import models as MD
from lace import certify as CF
from lace.lstm import LSTMBlock

rng = np.random.default_rng(1)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok &= bool(cond)


# ---- LSTM Jacobian ---------------------------------------------------
net = LSTMBlock(10, 2, 3, 5.0, 2.5, 2.0, rng)
net.w = rng.uniform(-1, 1, net.nw)
x, c, h = rng.normal(size=10), rng.normal(size=3) * 0.3, rng.normal(size=3) * 0.3
y, _, _, J = net.forward(x, c, h, jac=True)
Jn = np.zeros_like(J)
for i in range(net.nw):
    w2 = net.w.copy(); w2[i] += 1e-6
    Jn[:, i] = (net.forward(x, c, h, w=w2)[0] - y) / 1e-6
check("LSTM Jacobian vs finite differences (max err %.2e)" % np.abs(J - Jn).max(), np.abs(J - Jn).max() < 1e-5)

# ---- two-link interval bounds ----------------------------------------
fam = "inertia"
th, lo, hi = PL.mode_params(fam)
scales = np.array(PL.FAMILIES[fam]["scale_p"]); cst = 2 / (1 / scales.min() + 1 / scales.max())
m = MD.TwoLink(th, lo, hi, cst * PL.P_NOM, alpha=2.0, k=4.0, mu=1.0, dbar=0.05, Q=PL.GENERATOR)
ref = PL.DEFAULT_REF
worstE, worstH, worstA, worstR = np.inf, np.inf, np.inf, np.inf
for trial in range(300):
    t = rng.uniform(0, 30)
    qdes, vdes, ades, _ = ref(t)
    q = qdes + rng.uniform(-0.2, 0.2, 2); qd = vdes + rng.uniform(-0.5, 0.5, 2)
    u = rng.uniform(-15, 15, 2)
    a = m.alpha
    e = q - qdes; ed = qd - vdes; r = ed + a * e; v = vdes - a * e; nu = ades - a * ed
    Bq = [I(x_) for x_ in q]; Bv = [I(x_) for x_ in qd]
    refI = [[I(x_) for x_ in qdes], [I(x_) for x_ in vdes], [I(x_) for x_ in ades]]
    eI, edI, rI, vI, nuI = m._signals(Bq, Bv, refI)
    Eb = m.Ebar(Bq, Bv, eI, rI, nuI, u)
    Hb = m.H_upper(Bq, Bv, eI, rI, vI, nuI)
    Rb = m.Rx_upper(Bq, Bv, eI, rI, vI, nuI, u)
    Ah = m.accel_hull(Bq, Bv, u)
    for s2 in range(200):
        s = rng.integers(3)
        thx = lo[s] + rng.uniform(0, 1, 5) * (hi[s] - lo[s])
        d = rng.uniform(-0.05, 0.05, 2)
        qdd = m.accel(q, qd, u, d, thx)
        M0 = m.M0(q)
        Mdot0 = -m.thM[2] * np.sin(q[1]) * qd[1] * np.array([[2, 1], [1, 0]])
        Sdot = -a * e @ e + e @ r + m.mu * r @ M0 @ (qdd - nu) + 0.5 * m.mu * r @ Mdot0 @ r
        worstE = min(worstE, Eb - Sdot)
        worstA = min(worstA, np.min(np.concatenate([qdd - Ah.lo, Ah.hi - qdd])))
        # h_s with a random target-mode inertia
        Phi = m.M(q, thx) @ nu + (thx[2] * np.sin(q[1]) * np.array([[-qd[1], -(qd[0] + qd[1])], [qd[0], 0]])) @ v + thx[3:5] * qd
        jump = 0.0
        for l in range(3):
            if l != s:
                thl = lo[l] + rng.uniform(0, 1, 5) * (hi[l] - lo[l])
                jump += m.Q[s, l] * 0.5 * r @ (m.M(q, thl) - m.M(q, thx)) @ r
        hs = e @ r + m.k * r @ r - r @ (Phi + d) + jump
        worstH = min(worstH, Hb - hs)
        worstR = min(worstR, Rb - (hs + r @ u))
check("E-bar >= true dS/dt   (min slack %.3e)" % worstE, worstE >= 0)
check("H-bar >= true h_s     (min slack %.3e)" % worstH, worstH >= 0)
check("Rx-bar >= true h_s + r^T u (min slack %.3e)" % worstR, worstR >= 0)
check("accel hull contains qdd (min slack %.3e)" % worstA, worstA >= 0)

# ---- Farkas / certified LP ------------------------------------------
lo5, hi5 = np.zeros(2), np.ones(2)
G = np.array([[1.0, 1.0], [-1.0, -1.0]]); h = np.array([0.5, -0.8])   # x+y<=0.5 and x+y>=0.8
okc, _ = CF.infeasibility_certificate(G, h, lo5, hi5)
check("Farkas certificate on infeasible system", okc)
okc2, z = CF.infeasibility_certificate(G[:1], h[:1], lo5, hi5)
check("no certificate on feasible system", not okc2)
c = np.array([1.0, -2.0]); Gf = np.array([[1.0, 1.0]]); hf = np.array([1.2])
lb, zz = CF.certified_min(c, Gf, hf, lo5, hi5)
check("certified min <= true min (%.6f <= %.6f)" % (lb, -2 + 0.0), lb <= -2.0 + 1e-15)

# ---- plant: controller model vs independent dynamics of lace.plant ----
model = MD.TwoLink(*PL.mode_params("inertia"), PL.P_NOM, 2.0, 4.0, 1.0, 0.05, PL.GENERATOR)
err_a = err_y = 0.0
for _ in range(200):
    q, qd, u, d, a, v = (rng.normal(size=2) for _ in range(6))
    th = model.th_true[rng.integers(3)]
    err_a = max(err_a, np.abs(model.accel(q, qd, u, d, th) - PL.accel(q, qd, u, d, th)).max())
    err_y = max(err_y, np.abs(model.regressor(q, qd, a, v) @ th
                              - (PL.M_of(q[1], th) @ a + PL.C_of(q[1], qd, th) @ v + th[3:5] * qd)).max())
check("model accel == plant dynamics (max err %.1e)" % err_a, err_a < 1e-12)
check("regressor Y theta == M a + C v + F qd (max err %.1e)" % err_y, err_y < 1e-12)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
