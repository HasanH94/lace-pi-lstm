"""Every number quoted in the text of Section VII and the pick-and-place appendix, recomputed from the result files.

    python -m analysis.paper_numbers        (result files from $RESULTS, default results/)

Definitions follow the caption of Table I: updates = torque refreshes (incl. the initial torque) / 36 s,
median = temporal median of ||e(t)|| averaged over the 5 runs, max = max ||e(t)|| for t >= 1 s over the 5 runs,
rate = % of samples after 1 s with ||u(t_{k+1}) - u(t_k)|| / Ts > 500 N m/s, safe = runs with S <= Smax at every grid point.
"""
import os, glob, pickle
import numpy as np
from lace import configs

RES = os.environ.get("RESULTS", "results")
FAMS = ("inertia", "friction")


def L(prefix):
    fs = sorted(glob.glob(f"{RES}/{prefix}_s[0-9].pkl"))
    assert len(fs) == 5, (prefix, len(fs))
    return [pickle.load(open(f, "rb")) for f in fs]


ups = lambda Rs: np.mean([R["refresh"].sum() for R in Rs]) / 36.0
med = lambda Rs: 1e3 * np.mean([np.median(np.linalg.norm(R["e"], axis=1)) for R in Rs])
mx = lambda Rs: 1e3 * max(np.linalg.norm(R["e"], axis=1)[R["t"] >= 1.0].max() for R in Rs)
smax = lambda Rs: max(float((R["Sb"] / R["cfg"]["Smax"]).max()) for R in Rs)
nsafe = lambda Rs: sum(bool((R["Sb"] <= R["cfg"]["Smax"]).all()) for R in Rs)


def tcert(R):
    """end of certified operation: t_f, or the run length if the certificate was never lost"""
    return 36.0 if R["tf"] is None else R["tf"]


def rate(Rs):
    v = []
    for R in Rs:
        du = np.linalg.norm(np.diff(R["u"][1000:], axis=0), axis=1) / R["cfg"]["Ts"]
        v.append(100 * (du > 500).mean())
    return np.mean(v)


def exceed(R):
    over = np.where(R["Sb"] > R["cfg"]["Smax"])[0]
    return None if not len(over) else (round(float(R["t"][over[0]]), 3), round(float(R["t"][over[-1]]), 3))


def sec(s):
    print("\n## " + s)


sec("Table I quantities (sine benchmark)")
CASES = ["proposed_sens", "proposed_cons", "no_coupling_cons", "no_replay_cons", "no_online_lstm_cons",
         "single_expert_nocpl_cons", "static_et", "wang_etclrc", "pan_cel", "hart_pilstm"]
T = {}
for fam in FAMS:
    for c in CASES:
        Rs = L(f"{fam}_{c}")
        T[fam, c] = Rs
        tf = [R.get("tf") for R in Rs]
        print(f"{fam:8s} {c:20s} upd/s {ups(Rs):7.1f}  med {med(Rs):6.2f}  max {mx(Rs):7.1f} mrad  rate {rate(Rs):5.1f}%  "
              f"safe {nsafe(Rs)}/5  S/Smax {smax(Rs):.3f}  cert-fail {sum(x is not None for x in tf)}  "
              f"jump-rej {sum(int(R.get('n_jump_rejected', 0)) for R in Rs)}")

sec("Certified learning (l.1006)")
for fam in FAMS:
    for c in ("proposed_cons", "proposed_sens"):
        Rs = T[fam, c]
        ncert = [int(R["ncert"][-1].sum()) for R in Rs]
        th0 = np.array([R["theta_err"][0] for R in Rs]); th1 = np.array([R["theta_err"][-1] for R in Rs])
        print(f"{fam:8s} {c:14s} certified/run mean {np.mean(ncert):.0f} (min {min(ncert)})  violations "
              f"{sum(len(R['arch_log']['violations']) for R in Rs)}  readout err start {th0.mean(0).round(2)} "
              f"end (mean over runs) {th1.mean(0).round(3)}  end per run min/max {th1.min():.3f}/{th1.max():.3f}")
for fam in FAMS:
    b = ups(T[fam, "proposed_cons"])
    print(f"{fam:8s} updates vs proposed_cons: no certified learning {100*(ups(T[fam,'no_replay_cons'])/b-1):+.1f}%  "
          f"single expert (no deposit) vs no_coupling_cons {100*(ups(T[fam,'single_expert_nocpl_cons'])/ups(T[fam,'no_coupling_cons'])-1):+.1f}% "
          f"max err x{mx(T[fam,'single_expert_nocpl_cons'])/mx(T[fam,'no_coupling_cons']):.2f} "
          f"median x{med(T[fam,'single_expert_nocpl_cons'])/med(T[fam,'no_coupling_cons']):.2f}  no recurrent learning median x"
          f"{med(T[fam,'no_online_lstm_cons'])/med(T[fam,'proposed_cons']):.2f}")

sec("Reserve coupling (l.1029)")
for fam in FAMS:
    for st in ("cons", "sens"):
        a, b = T[fam, f"proposed_{st}"] if st == "cons" else L(f"{fam}_proposed_sens"), L(f"{fam}_no_coupling_{st}")
        print(f"{fam:8s} eta=0.05 {st}: deposit changes updates by {100*(ups(a)/ups(b)-1):+.1f}%")
    for eta in (0.005, 0.01, 0.02):
        c, u = L(f"curve_{fam}_eta{eta}_coupled"), L(f"curve_{fam}_eta{eta}_uncoupled")
        cr = lambda Rs: np.mean([R["refresh"][R["t"] < tcert(R)].sum() / tcert(R) for R in Rs])
        htf = lambda Rs: np.mean([tcert(R) for R in Rs])
        post = [float((R["Sb"][R["t"] >= R["tf"]] / R["cfg"]["Smax"]).max()) for R in c + u if R["tf"] is not None]
        print(f"{fam:8s} eta={eta:<5}: [counted up to t_f] deposit removes {100*(1-cr(c)/cr(u)):5.1f}% of updates/s "
              f"(whole run, not used: {100*(1-ups(c)/ups(u)):.1f}%); mean certified horizon with/without {htf(c):.1f}/{htf(u):.1f} s; "
              f"max S/Smax after t_f {max(post) if post else float('nan'):.2f}")
        print(f"{fam:8s} eta={eta:<5}: cert. failures "
              f"with/without deposit {sum(R['tf'] is not None for R in c)}/{sum(R['tf'] is not None for R in u)}; "
              f"median with/without {med(c):.2f}/{med(u):.2f} mrad (diff {med(c)-med(u):+.2f})")

sec("Comparison paragraph (l.1033)")
for fam in FAMS:
    p = T[fam, "proposed_cons"]
    print(f"{fam:8s} Wang/proposed_cons updates x{ups(T[fam,'wang_etclrc'])/ups(p):.2f}; Pan x{ups(T[fam,'pan_cel'])/ups(p):.1f}; "
          f"Wang max {mx(T[fam,'wang_etclrc']):.1f} vs proposed {mx(p):.1f} mrad")
    print(f"{fam:8s} Hart exceedance windows [s]: {[exceed(R) for R in T[fam,'hart_pilstm']]}")
    print(f"{fam:8s} static_et vs proposed_cons: updates {100*(ups(T[fam,'static_et'])/ups(p)-1):+.1f}%  median "
          f"{med(T[fam,'static_et']):.2f} vs {med(p):.2f}; exceedances {[exceed(R) for R in T[fam,'static_et']]}; "
          f"max err per run {[round(1e3*np.linalg.norm(R['e'],axis=1).max(),1) for R in T[fam,'static_et']]}")

sec("Guarantees (l.1035)")
SUP = ["proposed_sens", "proposed_cons", "no_coupling_cons", "no_replay_cons", "no_online_lstm_cons", "single_expert_nocpl_cons",
       "no_coupling_sens", "no_replay_sens"]
allsup = [R for fam in FAMS for c in SUP for R in L(f"{fam}_{c}")]
pps = [R for fam in FAMS for c in ("proposed_cons", "no_coupling_cons") for R in L(f"pp_{fam}_{c}")]
print("supervised runs (sine):", len(allsup), " cert failures", sum(R["tf"] is not None for R in allsup),
      " min B %.3g" % min(R["B"].min() for R in allsup), " LOST steps", sum(int((R["kind"] == "LOST").sum()) for R in allsup))
print("max S/Smax: proposed sine %.3f | all supervised sine %.3f | proposed pick-and-place %.3f" % (
    max(smax(T[f, c]) for f in FAMS for c in ("proposed_cons", "proposed_sens")), max(smax([R]) for R in allsup),
    max(smax([R]) for R in pps)))
print("pick-and-place supervised: cert failures", sum(R["tf"] is not None for R in pps), " min B %.3g" % min(R["B"].min() for R in pps))
print("strict-jump rejections: sine", sum(int(R.get("n_jump_rejected", 0)) for R in allsup), " pp",
      sum(int(R.get("n_jump_rejected", 0)) for R in pps))
for fam in FAMS:
    model, ref, cfg = configs.twolink(fam)
    m0 = min(np.linalg.eigvalsh(model.M0(np.array([0.0, q2]))).min() for q2 in np.linspace(-np.pi, np.pi, 20001))
    fr, av = [], []
    for c in ("proposed_cons", "proposed_sens"):
        for R in T[fam, c]:
            cfg = R["cfg"]                          # the run's own configuration (not the defaults)
            sure = 2 * cfg["Smax"] / min(1.0, cfg["mu"] * m0)
            lvl = cfg["eta"] / (cfg["rho"] * min(cfg["alpha"], cfg["k"]))     # eta / (rho c_W), c_W = min{alpha, k}
            t = R["t"]; vd = np.array([ref(x)[1] for x in t]); qdes = np.array([ref(x)[0] for x in t])
            e = R["q"] - qdes; r = (R["qd"] - vd) + cfg["alpha"] * e
            n2 = (e ** 2).sum(1) + (r ** 2).sum(1)
            fr.append(n2.max() / sure); av.append(n2.mean() / lvl)
    print(f"{fam:8s} sure bound used at most {100*max(fr):.2f}%; time-avg second moment {100*min(av):.2f}-{100*max(av):.2f}% of eta/(rho c_W)")

sec("Pick-and-place (appendix)")
for fam in FAMS:
    P = {c: L(f"pp_{fam}_{c}") for c in ("proposed_cons", "no_coupling_cons", "static_et", "wang_etclrc", "pan_cel", "hart_pilstm")}
    for c, Rs in P.items():
        print(f"{fam:8s} {c:18s} upd/s {ups(Rs):7.1f} med {med(Rs):5.2f} max {mx(Rs):6.1f} rate {rate(Rs):5.1f}% safe {nsafe(Rs)}/5 "
              f"S/Smax {smax(Rs):.3f} cert-fail {sum(R.get('tf') is not None for R in Rs)}")
    print(f"{fam:8s} Wang/proposed x{ups(P['wang_etclrc'])/ups(P['proposed_cons']):.2f}")
