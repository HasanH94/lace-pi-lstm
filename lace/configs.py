"""Benchmark configurations.  Nothing here uses the true mode at run time;
true parameters enter only the simulated plant."""
import numpy as np
from . import plant as PL
from . import models as MD


def twolink(family="inertia", **over):
    th, lo, hi = PL.mode_params(family)
    scales = np.array(PL.FAMILIES[family]["scale_p"])
    cst = 2.0 / (1 / scales.min() + 1 / scales.max())
    cfg = dict(
        T=36.0, Ts=1e-3, n_sub=2, T_hist=0.05, T_obs=0.10, Umax=21.5,
        alpha=2.0, k=4.0, kR=0.2, deltaR=0.05,
        mu=1.0, kappaS=10.0, Smax=0.05, mS_reset=0.02, K_fb=8.0, k_e=4.0,
        rho=0.5, lamB=1.0, theta=0.1, h=0.003, eta=0.6, B0=0.2,
        lam=0.05, gamma=1e-3, kcl=1e3, taus=[1e-3, 1e-2, 1e-1, 1.0],
        gamma_w=1000.0, strict_jump=True, static_ungated=True, wbox=2.0, nh=2, bc=5.0, bh=2.5,
        init_fractions=[0.20, 0.75, 0.25, 0.80, 0.30],
        eps_a=0.02, dbar=0.05, pool=40, bisect=8,
        emission=[[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]],
        prior=[0.05, 0.9, 0.05], mode0=1,
        ctmc_seed=20261119, dist_seed=20261120, obs_seed=112026, acc_seed=7,
        e0=[0.05, -0.05],
        replay=True, couple=True, online_lstm=True, policy="event",
    )
    cfg.update(over)
    # q_scale (stress test only) scales the mode-switching generator; absent -> the paper's generator
    model = MD.TwoLink(th, lo, hi, cst * PL.P_NOM, cfg["alpha"], cfg["k"], cfg["mu"], cfg["dbar"],
                       PL.GENERATOR * cfg.get("q_scale", 1.0))
    ref = PL.PICK_PLACE if cfg.get("scenario") == "pickplace" else PL.DEFAULT_REF
    return model, ref, cfg
