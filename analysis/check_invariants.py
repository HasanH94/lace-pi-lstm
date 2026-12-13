"""Independent checks of the guarantees on every saved run, using simulation truth the controller never sees.

    python -m analysis.check_invariants            # $RESULTS (default results/)
    RESULTS=results_stress python -m analysis.check_invariants

For each run of the proposed method (event policy) it reports and checks:
  labels   every sample certified for mode s was generated in mode s (true hidden mode at the sample time);
           this is the correctness of recursive falsification (single-expert runs have one label and are skipped)
  S bound  the logged certified barrier bound Sb is never below the barrier recomputed from the logged state
  safe     S <= Smax and B >= 0 at every grid point before t_f (the guarantees hold on [t0, t_f))
  cert     the runtime certificate was never lost (t_f = None), except in the eta sweep (curve_* cases), where the
           paper reports the losses
Comparator runs (no certificate) are listed with their peak S/Smax only.
"""
import glob
import os
import pickle
import sys

import numpy as np

RES = os.environ.get("RESULTS", "results")


def true_mode(R, t):
    return int(R["sw_m"][np.searchsorted(R["sw_t"], t, side="right") - 1])


def barrier(R, mu, thM):
    """S = 1/2 |e|^2 + 1/2 mu r^T M0(q) r from the logged state (float), M0 = M(q, theta_M)."""
    cfg = R["cfg"]
    e = R["e"]
    t = R["t"]
    # the desired velocity is not logged; rebuild it from the reference used by the run
    from lace import configs
    _, ref, _ = configs.twolink(R["family"], scenario=cfg.get("scenario"))
    vd = np.array([ref(x)[1] for x in t])
    r = (R["qd"] - vd) + cfg["alpha"] * e
    p1, p2, p3 = thM
    c2 = np.cos(R["q"][:, 1])
    M11, M12 = p1 + 2 * p3 * c2, p2 + p3 * c2
    rMr = M11 * r[:, 0] ** 2 + 2 * M12 * r[:, 0] * r[:, 1] + p2 * r[:, 1] ** 2
    return 0.5 * (e ** 2).sum(1) + 0.5 * mu * rMr


def check(path):
    R = pickle.load(open(path, "rb"))
    cfg = R["cfg"]
    name = os.path.basename(path)
    peak = float(np.max(R["Sb"]) / cfg["Smax"])
    if cfg["policy"] != "event":
        return name, True, f"comparator, no certificate   peak S/Smax {peak:.3f}"
    from lace import configs
    model = configs.twolink(R["family"])[0]                     # theta_M depends only on the family
    # labels
    Th = cfg["T_hist"]
    wrong, ncert = 0, 0
    if not cfg.get("single_expert"):
        for (_, i, s) in R["arch_log"]["certified"]:
            ncert += 1
            ts = round((i + 1) * Th / cfg["Ts"]) * cfg["Ts"]       # sample i is taken at grid step (i+1) T_hist / T_s
            wrong += true_mode(R, ts) != s
    # barrier bound
    S = barrier(R, cfg["mu"], model.thM)
    under = float(np.max(S - R["Sb"]))                          # > 0 would mean the certified bound is not a bound
    # the guarantees hold on [t0, t_f); a lost certificate is reported by the controller (t_f) and is expected only
    # in the eta sweep (curve_* cases), whose losses the paper reports
    cert_t = R["t"] < (np.inf if R["tf"] is None else R["tf"])
    safe = bool(np.all(R["Sb"][cert_t] <= cfg["Smax"]))
    reserve = bool(np.all(R["B"][cert_t] >= 0))
    lost_ok = R["tf"] is None or str(R.get("case", "")).startswith("curve_")
    ok = wrong == 0 and under <= 1e-12 and safe and reserve and lost_ok
    msg = (f"labels {ncert - wrong}/{ncert} correct   max(S - Sb) {under:+.1e}   peak S/Smax before t_f "
           f"{np.max(R['Sb'][cert_t]) / cfg['Smax']:.3f}   t_f {R['tf']}{' (reported, eta sweep)' if R['tf'] is not None and lost_ok else ''}   "
           f"min B before t_f {np.min(R['B'][cert_t]):+.2e}   resets {len(R['arch_log']['violations'])}")
    return name, ok, msg


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(RES, "*.pkl")))
    bad = 0
    for f in files:
        name, ok, msg = check(f)
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name:44s} {msg}", flush=True)
    print(f"{len(files)} runs checked, {bad} failed")
    sys.exit(1 if bad else 0)
