"""Learning-aware sampled PI-LSTM supervisor (Algorithm 1 of the paper).

One grid step [t_k, t_k + T_s):
  1. observation tick  -> nominal HMM update (belief for expert choice)
  2. history tick      -> recursive falsification archive, certified readout
                          update, signed reserve transfer B+ = B- - lam*J_spec
  3. online LSTM step  -> projected increment, charged by J_omega (Theorem 4)
  4. keep test         -> interval certificates G_k, G_Sk of the held action
  5. intervention      -> compound action restoring g >= h, g_S >= m_S, G >= 0
  6. flow              -> RK4 of plant, recurrent states and reserve with the
                          held torque (exact split at CTMC switch times)
Guards use certified enclosures (models.py); D_Z = 0 during flow because
all learning is applied as charged increments at grid points.
"""
import math
import time
import numpy as np
from .iv import I
from . import plant as PL
from .archive import Archive, readout_update
from .lstm import LSTMBlock


class Expert:
    def __init__(self, s, model, cfg, rng, lo=None, hi=None):
        if lo is None:
            lo, hi = model.lo[s], model.hi[s]
        fr = np.asarray(cfg["init_fractions"])[: model.p]
        self.theta = lo + fr * (hi - lo)
        nin = 5 * model.n
        self.net = LSTMBlock(nin, model.n, cfg["nh"], cfg["bc"], cfg["bh"], cfg["wbox"], rng)
        self.c = np.zeros(cfg["nh"])
        self.h = np.zeros(cfg["nh"])


class Supervisor:
    def __init__(self, model, ref, cfg, seed=0):
        self.m, self.ref, self.cfg = model, ref, cfg
        self.rng = np.random.default_rng(seed)
        self.n = model.n
        N = model.N
        rng_w = np.random.default_rng(cfg.get("weight_seed", 2404))
        self.single = bool(cfg.get("single_expert", False))
        if self.single:
            # ablation: one expert over the hull of all mode boxes, no bank, no HMM
            hlo, hhi = model.lo.min(0), model.hi.max(0)
            self.experts = [Expert(0, model, cfg, rng_w, hlo, hhi)]
            self.arch = Archive(hlo[None, :], hhi[None, :], capacity=cfg["pool"])
        else:
            self.experts = [Expert(s, model, cfg, rng_w) for s in range(N)]
            self.arch = Archive(model.lo, model.hi, capacity=cfg["pool"])
        self.thPhi = 0.5 * (model.lo.min(0) + model.hi.max(0))
        # hidden mode path and disturbance (simulation truth only)
        self.sw_t, self.sw_m = PL.sample_ctmc(model.Q, cfg["mode0"], cfg["T"], np.random.default_rng(cfg["ctmc_seed"]))
        dr = np.random.default_rng(cfg["dist_seed"])
        self.d_w = dr.uniform(0.5, 6.0, (self.n, 3))
        self.d_p = dr.uniform(0, 2 * np.pi, (self.n, 3))
        self.d_a = dr.uniform(0, 1, (self.n, 3))
        self.d_a = self.d_a / self.d_a.sum(1, keepdims=True) * cfg["dbar"] * 0.999
        # HMM
        Tobs = cfg["T_obs"]
        from scipy.linalg import expm
        self.P_obs = expm(model.Q * Tobs)
        self.emis = np.asarray(cfg["emission"])
        self.phat = np.asarray(cfg["prior"], float)
        self.obs_rng = np.random.default_rng(cfg["obs_seed"])
        self.acc_rng = np.random.default_rng(cfg["acc_seed"])

    # ---------------- truth -------------------------------------------
    def mode_at(self, t):
        return int(self.sw_m[np.searchsorted(self.sw_t, t, side="right") - 1])

    def dist(self, t):
        return (self.d_a * np.sin(self.d_w * t + self.d_p)).sum(1)

    # ---------------- controller pieces --------------------------------
    def signals(self, q, qd, t):
        qdes, vdes, ades, _ = self.ref(t)
        a = self.cfg["alpha"]
        e = q - qdes
        ed = qd - vdes
        r = ed + a * e
        v = vdes - a * e
        nu = ades - a * ed
        return e, ed, r, v, nu, (qdes, vdes, ades)

    def W(self, e, r):
        return self.cfg["alpha"] * e @ e + self.cfg["k"] * r @ r

    def H_float(self, q, qd, e, r, v, nu):
        m = self.m
        Y = m.regressor(q, qd, nu, v)
        YTr = Y.T @ r
        mq = PL.mass_regressor_quad(q[1], r)
        base = e @ r + self.cfg["k"] * r @ r + m.dbar * np.abs(r).sum()
        best = -np.inf
        for s in range(m.N):
            qs = -m.Q[s, s]
            c = -YTr - 0.5 * qs * mq
            tot = base + np.maximum(c * m.lo[s], c * m.hi[s]).sum()
            for l in range(m.N):
                if l != s:
                    tot += 0.5 * m.Q[s, l] * np.maximum(mq * m.lo[l], mq * m.hi[l]).sum()
            best = max(best, tot)
        return best

    def supply(self, q, qd, t, u):
        e, ed, r, v, nu, _ = self.signals(q, qd, t)
        Rx = max(0.0, self.H_float(q, qd, e, r, v, nu) + r @ u)
        return (1 - self.cfg["rho"]) * self.W(e, r) + self.cfg["eta"] - Rx

    def net_input(self, q, qd, refpt):
        return np.concatenate([q, qd, refpt[0], refpt[1], refpt[2]])

    def u_PI(self, j, q, qd, t):
        cfg = self.cfg
        e, ed, r, v, nu, refpt = self.signals(q, qd, t)
        ex = self.experts[j]
        y, _, _ = ex.net.forward(self.net_input(q, qd, refpt), ex.c, ex.h)
        Phi_hat = self.m.regressor(q, qd, nu, v) @ ex.theta + y
        uR = cfg["kR"] * r / (np.linalg.norm(r) + cfg["deltaR"])
        return Phi_hat - e - cfg["k"] * r - uR

    def u_fb(self, q, qd, t, Kmul=1.0):
        cfg = self.cfg
        e, ed, r, v, nu, _ = self.signals(q, qd, t)
        Phi0 = self.m.regressor(q, qd, nu, v) @ self.thPhi
        return Phi0 - cfg["k_e"] * e - Kmul * cfg["K_fb"] * self.m.M0(q) @ r

    # ---------------- certificates -------------------------------------
    def enclosure(self, q, qd, u, T):
        m = self.m
        A0 = m.accel_hull([I(x) for x in q], [I(x) for x in qd], u)
        dv = 1.05 * T * A0.mag + 1e-9
        dq = 1.05 * T * (np.abs(qd) + dv) + 1e-12
        for _ in range(30):
            Bq = [I(q[i] - dq[i], q[i] + dq[i]) for i in range(self.n)]
            Bv = [I(qd[i] - dv[i], qd[i] + dv[i]) for i in range(self.n)]
            A = m.accel_hull(Bq, Bv, u)
            need_v = T * A.mag
            need_q = T * (np.abs(qd) + dv)
            if np.all(need_v <= dv) and np.all(need_q <= dq):
                return Bq, Bv
            dv = np.maximum(dv, 1.3 * need_v + 1e-9)
            dq = np.maximum(dq, 1.3 * T * (np.abs(qd) + dv) + 1e-12)
        raise RuntimeError("enclosure not validated")

    def point_guards(self, q, qd, t, u, B):
        cfg, m = self.cfg, self.m
        S = self.supply(q, qd, t, u)
        g = B + cfg["theta"] * S
        Bq = [I(x) for x in q]
        Bv = [I(x) for x in qd]
        qdes, vdes, ades, _ = self.ref(t)
        refI = [[I(x) for x in qdes], [I(x) for x in vdes], [I(x) for x in ades]]
        e, ed, r, v, nu = m._signals(Bq, Bv, refI)
        Sb = m.barrier_upper(Bq, e, r)
        gS = cfg["kappaS"] * (cfg["Smax"] - Sb) - m.Ebar(Bq, Bv, e, r, nu, u)
        return g, gS, S, Sb

    def certificates(self, q, qd, t, u, B):
        cfg, m = self.cfg, self.m
        T = cfg["Ts"]
        Bq, Bv = self.enclosure(q, qd, u, T)
        refI = PL.reference_interval(self.ref, t, t + T)
        e, ed, r, v, nu = m._signals(Bq, Bv, refI)
        Wl = m.W_lower(e, r)
        Hu = m.H_upper(Bq, Bv, e, r, v, nu)
        rTu = I(0.0)
        for i in range(self.n):
            rTu = rTu + r[i] * u[i]
        Rxu = min(Hu + float(rTu.hi.max()), m.Rx_upper(Bq, Bv, e, r, v, nu, u))
        if math.isnan(Rxu) or math.isnan(float(Wl)):     # never certify on NaN (max(0, nan) would return 0)
            return -math.inf, -math.inf
        Slow = (1 - cfg["rho"]) * Wl + cfg["eta"] - max(0.0, Rxu)
        lb, th = cfg["lamB"], cfg["theta"]
        ex = math.exp(-lb * T)
        G = min(B + th * Slow, ex * B + ((1 - ex) / lb + th) * Slow)
        Sbar = m.barrier_upper(Bq, e, r)
        GS = cfg["kappaS"] * (cfg["Smax"] - Sbar) - m.Ebar(Bq, Bv, e, r, nu, u)
        G, GS = (-math.inf if math.isnan(x) else x for x in (G, GS))
        return G, GS

    def admissible(self, q, qd, t, u, B):
        cfg = self.cfg
        if np.linalg.norm(u) > cfg["Umax"] * (1 - 1e-12):
            return False
        g, gS, _, _ = self.point_guards(q, qd, t, u, B)
        if g < cfg["h"] or gS < cfg["mS_reset"]:
            return False
        G, GS = self.certificates(q, qd, t, u, B)
        return G >= 0 and GS >= 0

    def clipU(self, u):
        nu_ = np.linalg.norm(u)
        U = self.cfg["Umax"] * (1 - 1e-9)
        return u if nu_ <= U else u * (U / nu_)

    def select(self, j, q, qd, t, B):
        """compound action selector (eq. (54)): torque as close to u_PI as the
        certified constraints allow, searched along segments from anchors."""
        target = self.clipU(self.u_PI(j, q, qd, t))
        if self.admissible(q, qd, t, target, B):
            return target, "pi"
        anchors = [self.clipU(self.u_fb(q, qd, t, km)) for km in (1.0, 2.0, 4.0)]
        # Proposition 1 (strict reset): the reserve is restorable iff the torque
        # minimising r^T u over the safe set restores it -> anchors along -r
        # and -M0 r (which lowers both R_x and the barrier derivative).
        e_, ed_, r_, v_, nu_, _ = self.signals(q, qd, t)
        ufb = anchors[0]
        for dirv in (r_, self.m.M0(q) @ r_):
            nd = np.linalg.norm(dirv)
            if nd > 0:
                for frac in (0.25, 0.5, 1.0):
                    anchors.append(self.clipU(ufb - frac * self.cfg["Umax"] * dirv / nd))
                    anchors.append(self.clipU(-frac * self.cfg["Umax"] * dirv / nd))
        for a in anchors:
            if self.admissible(q, qd, t, a, B):
                lo_, hi_ = 0.0, 1.0
                best = a
                for _ in range(self.cfg["bisect"]):
                    mid = 0.5 * (lo_ + hi_)
                    um = self.clipU(a + mid * (target - a))
                    if self.admissible(q, qd, t, um, B):
                        lo_, best = mid, um
                    else:
                        hi_ = mid
                return best, "filtered"
        self.fail_info = []
        for a in anchors[:1] + anchors[3:]:
            g, gS, _, _ = self.point_guards(q, qd, t, a, B)
            G, GS = self.certificates(q, qd, t, a, B)
            self.fail_info.append((g - self.cfg["h"], gS - self.cfg["mS_reset"], G, GS))
        return None, "none"

    # ---------------- flow ---------------------------------------------
    def rhs(self, t, X, u, mode):
        n, nh = self.n, self.cfg["nh"]
        q, qd, B = X[:n], X[n:2 * n], X[2 * n]
        th = self.m.th_true[mode]
        qdd = self.m.accel(q, qd, u, self.dist(t), th)
        dX = np.empty_like(X)
        dX[:n], dX[n:2 * n] = qd, qdd
        dX[2 * n] = -self.cfg["lamB"] * B + self.supply(q, qd, t, u)
        refpt = self.ref(t)
        xin = self.net_input(q, qd, refpt)
        o = 2 * n + 1
        for ex in self.experts:
            c, h = X[o:o + nh], X[o + nh:o + 2 * nh]
            _, cd, hd = ex.net.forward(xin, c, h)
            dX[o:o + nh], dX[o + nh:o + 2 * nh] = cd, hd
            o += 2 * nh
        return dX

    def pack(self, q, qd, B):
        parts = [q, qd, [B]]
        for ex in self.experts:
            parts += [ex.c, ex.h]
        return np.concatenate(parts)

    def unpack(self, X):
        n, nh = self.n, self.cfg["nh"]
        o = 2 * n + 1
        for ex in self.experts:
            ex.c, ex.h = X[o:o + nh].copy(), X[o + nh:o + 2 * nh].copy()
            o += 2 * nh
        return X[:n].copy(), X[n:2 * n].copy(), float(X[2 * n])

    def flow(self, t0, T, X, u):
        cuts = [t0] + [s for s in self.sw_t if t0 < s < t0 + T] + [t0 + T]
        for a, b in zip(cuts[:-1], cuts[1:]):
            mode = self.mode_at(a + 1e-12)
            nsub = max(1, int(math.ceil(self.cfg["n_sub"] * (b - a) / T)))
            hstep = (b - a) / nsub
            t = a
            for _ in range(nsub):
                k1 = self.rhs(t, X, u, mode)
                k2 = self.rhs(t + hstep / 2, X + hstep / 2 * k1, u, mode)
                k3 = self.rhs(t + hstep / 2, X + hstep / 2 * k2, u, mode)
                k4 = self.rhs(t + hstep, X + hstep * k3, u, mode)
                X = X + hstep / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                t += hstep
        return X

    # ---------------- learning -------------------------------------------
    def lstm_increments(self, q, qd, t):
        cfg = self.cfg
        e, ed, r, v, nu, refpt = self.signals(q, qd, t)
        xin = self.net_input(q, qd, refpt)
        incs, Jw = [], 0.0
        wb, gw = cfg["wbox"], cfg["gamma_w"]
        for s, ex in enumerate(self.experts):
            _, _, _, J = ex.net.forward(xin, ex.c, ex.h, jac=True)
            ps = 1.0 if self.single else self.phat[s]
            step = -cfg["Ts"] * gw * ps * (J.T @ r)
            wn = np.clip(ex.net.w + step, -wb, wb)
            dw = wn - ex.net.w
            supp = np.maximum((ex.net.w + wb) * dw, (ex.net.w - wb) * dw).sum()
            Jw += (supp + 0.5 * dw @ dw) / gw
            incs.append(wn)
        return incs, Jw

    # ---------------- main loop -----------------------------------------
    def run(self, verbose=True):
        cfg, m = self.cfg, self.m
        Ts, T = cfg["Ts"], cfg["T"]
        nsteps = int(round(T / Ts))
        k_hist = int(round(cfg["T_hist"] / Ts))
        k_obs = int(round(cfg["T_obs"] / Ts))
        qdes0, vdes0, _, _ = self.ref(0.0)
        q = qdes0 + np.asarray(cfg["e0"], float)
        qd = vdes0.copy()
        B = cfg["B0"]
        u = np.zeros(self.n)
        j = 0 if self.single else int(np.argmax(self.phat))
        L = {k: [] for k in ("t", "q", "qd", "qdes", "e", "u", "mode", "expert", "B", "g", "gS", "G", "GS",
                             "Sb", "refresh", "kind", "Jspec", "Jw", "lstm_acc", "theta_err", "ncert", "phat")}
        tf = None
        self.lost_log = []
        self.comp = None
        t_wall = time.time()
        first = True
        for kstep in range(nsteps):
            t = kstep * Ts
            mode = self.mode_at(t)
            Jspec, Jw, lstm_acc = 0.0, 0.0, False
            # 1. observation tick
            if kstep % k_obs == 0:
                sym = self.obs_rng.choice(m.N, p=self.emis[mode])
                prior = self.P_obs.T @ self.phat if kstep > 0 else self.phat
                post = self.emis[:, sym] * prior
                self.phat = post / post.sum()
                j = 0 if self.single else int(np.argmax(self.phat))
            # 2. history tick (left-limit sample with the held torque)
            if cfg["replay"] and kstep % k_hist == 0 and kstep > 0:
                qdd_true = m.accel(q, qd, u, self.dist(t), m.th_true[mode])
                qdd_meas = qdd_true + self.acc_rng.uniform(-cfg["eps_a"], cfg["eps_a"], self.n)
                A = m.regressor(q, qd, qdd_meas, qd)
                eps = np.array([m.history_eps(q, cfg["eps_a"], s) for s in range(m.N)])
                if self.single:
                    eps = eps.max(0)[None, :]          # radius valid for every mode
                self.arch.add(A, u.copy(), eps, t)
                self.arch.recursive_pass(t)
                theta_old, B_before_readout = [ex.theta.copy() for ex in self.experts], B
                for s, ex in enumerate(self.experts):
                    tp, Jh, info = readout_update(self.arch, s, ex.theta, cfg["gamma"], cfg["kcl"], cfg["taus"])
                    if Jh < 0:
                        ex.theta = tp
                        Jspec += Jh
                if cfg["couple"]:
                    B = B - cfg["lam"] * Jspec          # signed transfer, J_spec <= 0
            # 3. online LSTM increments (charged)
            if cfg["online_lstm"]:
                incs, Jl = self.lstm_increments(q, qd, t)
                ungated = cfg["policy"] == "static_et" and cfg.get("static_ungated")   # no supervisor: no reserve gate
                if ungated or B - cfg["lam"] * Jl >= 0:
                    old = [ex.net.w.copy() for ex in self.experts]
                    for ex, wn in zip(self.experts, incs):
                        ex.net.w = wn
                    B_try = B - cfg["lam"] * Jl
                    Jw += Jl
                    lstm_acc = True
                else:
                    B_try = B
            else:
                B_try = B
            # Algorithm 1 ("accept the update only if") / Theorem 4: a neural jump (readout and/or recurrent) is applied only if a
            # post-update action satisfying the strict margins g >= h_B, g_S >= m_S (and G, G_S >= 0) exists;
            # otherwise the recurrent increment, then the readout increment, is rejected.
            if cfg.get("strict_jump") and cfg["policy"] == "event" and not first and (lstm_acc or Jspec < 0):
                def _exists(Bx):
                    return self.admissible(q, qd, t, u, Bx) or self.select(j, q, qd, t, Bx)[0] is not None
                if not _exists(B_try):
                    self.n_jump_rejected = getattr(self, "n_jump_rejected", 0) + 1
                    if lstm_acc:
                        for ex, w0 in zip(self.experts, old):
                            ex.net.w = w0
                        B_try, Jw, lstm_acc = B, 0.0, False
                    if Jspec < 0 and not _exists(B_try):
                        for ex, th0 in zip(self.experts, theta_old):
                            ex.theta = th0
                        B = B_before_readout
                        B_try, Jspec = B, 0.0
            # 4./5. keep test or intervention
            refresh, kind = False, "keep"
            Glog = (np.nan, np.nan)                 # certificates of the held action (event policy only)
            if cfg["policy"] == "event":
                keep = False
                if not first:
                    G, GS = self.certificates(q, qd, t, u, B_try)
                    keep = G >= 0 and GS >= 0
                    # optional performance intervention (permitted at grid points,
                    # Sec. VI-A, eq. (65)); it must satisfy the same constraints of (54)
                    perf_fire = False
                    if keep and cfg.get("perf_N") is not None:
                        upi = self.clipU(self.u_PI(j, q, qd, t))
                        _, _, r_p, _, _, _ = self.signals(q, qd, t)
                        if (upi - u) @ (upi - u) >= cfg["perf_M"] * (r_p @ r_p) + cfg["perf_N"]:
                            perf_fire = True
                    if keep and perf_fire:
                        un, kind_p = self.select(j, q, qd, t, B_try)
                        if un is not None:
                            u, refresh, kind = un, True, "perf_" + kind_p
                        # otherwise keep the current, certified action
                if not keep:
                    un, kind = self.select(j, q, qd, t, B_try)
                    if un is None and lstm_acc:            # reject the neural increment, retry
                        for ex, w0 in zip(self.experts, old):
                            ex.net.w = w0
                        B_try, Jw, lstm_acc = B, 0.0, False
                        un, kind = self.select(j, q, qd, t, B_try)
                    if un is None:
                        if tf is None:
                            tf = t
                        un, kind = self.clipU(self.u_fb(q, qd, t)), "LOST"
                        if len(self.lost_log) < 50:
                            self.lost_log.append((t, self.fail_info))
                    u, refresh = un, True
                B = B_try
                # log the certificates of the action held over the next period (logging only)
                if keep and not refresh:
                    Glog = (G, GS)
                else:
                    try:
                        Glog = self.certificates(q, qd, t, u, B)
                    except RuntimeError:                # enclosure not validated (only possible after a loss)
                        Glog = (-np.inf, -np.inf)
            elif cfg["policy"] == "static_et":
                # static relative-threshold event trigger on the same PI-LSTM bank
                uc = self.clipU(self.u_PI(j, q, qd, t))
                e_, ed_, r_, _, _, _ = self.signals(q, qd, t)
                if first or np.linalg.norm(uc - u) > cfg["et_c1"] * np.linalg.norm(r_) + cfg["et_c0"]:
                    u, refresh, kind = uc, True, "static_et"
                B = B_try
            elif cfg["policy"] == "wang":
                refpt = self.ref(t)[:3]
                if self.comp is None:
                    from . import competitors as CP
                    self.comp = CP.WangETCLRC(m.regressor, Ts, **cfg.get("wang_kw", {}))
                uc, _ = self.comp.step(q, qd, refpt, u, Ts, t)
                if self.comp.triggered:
                    u, refresh, kind = self.clipU(uc), True, "wang"
                B = B_try
            elif cfg["policy"] in ("hart", "cel"):
                refpt = self.ref(t)[:3]
                if self.comp is None:
                    from . import competitors as CP
                    if cfg["policy"] == "hart":
                        self.comp = CP.HartPILSTM(**cfg.get("hart_kw", {}))
                    else:
                        self.comp = CP.PanCEL(m.regressor, Ts, **cfg.get("cel_kw", {}))
                if cfg["policy"] == "hart":
                    uc, _ = self.comp.step(q, qd, refpt, Ts)
                else:
                    uc, _ = self.comp.step(q, qd, refpt, u, Ts, t)
                u, refresh, kind = self.clipU(uc), True, cfg["policy"]
                B = B_try
            else:
                raise ValueError(f"unknown policy {cfg['policy']!r}")
            first = False
            # log (guards at t_k^+ for the applied action)
            g, gS, S, Sb = self.point_guards(q, qd, t, u, B)
            e = q - self.ref(t)[0]
            _e, _ed, _r, _v, _nu, _rp = self.signals(q, qd, t)
            _ex = self.experts[j]
            _y, _, _ = _ex.net.forward(self.net_input(q, qd, _rp), _ex.c, _ex.h)
            L.setdefault("lstm_out", []).append(float(np.linalg.norm(_y)))
            L.setdefault("phys_out", []).append(float(np.linalg.norm(m.regressor(q, qd, _nu, _v) @ _ex.theta)))
            for key, val in (("t", t), ("q", q.copy()), ("qd", qd.copy()), ("qdes", self.ref(t)[0]), ("e", e),
                             ("u", u.copy()), ("mode", mode), ("expert", j), ("B", B), ("g", g), ("gS", gS),
                             ("Sb", Sb), ("refresh", refresh), ("kind", kind), ("Jspec", Jspec), ("Jw", Jw),
                             ("lstm_acc", lstm_acc),
                             ("theta_err", np.array([np.linalg.norm(ex.theta - m.th_true[mode if self.single else s]) for s, ex in enumerate(self.experts)])),
                             ("ncert", np.array([len(H) for H in self.arch.H])), ("phat", self.phat.copy())):
                L[key].append(val)
            L["G"].append(Glog[0])
            L["GS"].append(Glog[1])
            # 6. flow
            X = self.flow(t, Ts, self.pack(q, qd, B), u)
            q, qd, B = self.unpack(X)
            if verbose and kstep % int(round(1.0 / Ts)) == 0:
                print(f"t={t:6.2f} |e|={np.linalg.norm(e):.4f} S/Smax={Sb / cfg['Smax']:.3f} B={B:.3f} "
                      f"refresh={sum(L['refresh'])} cert={[len(H) for H in self.arch.H]} "
                      f"mode={mode} exp={j} wall={time.time() - t_wall:.0f}s", flush=True)
        out = {k: np.array(v) for k, v in L.items() if k != "kind"}
        out["kind"] = np.array(L["kind"])
        out["tf"] = tf
        out["n_jump_rejected"] = getattr(self, "n_jump_rejected", 0)
        out["sw_t"], out["sw_m"] = self.sw_t, self.sw_m
        out["arch_log"] = self.arch.log
        out["lost_log"] = self.lost_log
        return out
