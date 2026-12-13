"""Every simulated configuration of the paper.

A case is a set of keyword overrides of ``lace.configs.twolink``. Each case is run on two
mode families (inertia, friction) and on five test sequences k = 0..4, whose random seeds
are given by ``seeds(k)``. The development sequence ``DEV`` was used only to choose the
comparator settings (see dev_select_*.py), never the test sequences.
"""
from lace import configs

FAMILIES = ("inertia", "friction")
SEEDS = range(5)
# development sequence: its own mode path, disturbance, observations, noise and initial network weights
# (test sequence k uses weight seeds 2404 + 100k and 2403 + 100k, k = 0..4)
DEV = dict(ctmc_seed=999, dist_seed=998, obs_seed=997, acc_seed=996, weight_seed=1999)
DEV_HART_SEED = 1998


def seeds(k):
    """Random seeds of test sequence k (mode path, disturbance, mode observations, acceleration noise)."""
    return dict(ctmc_seed=20261119 + 101 * k, dist_seed=20261120 + 7 * k, obs_seed=112026 + 13 * k, acc_seed=7 + k)


# performance-trigger settings: sensitive / conservative
SENS = dict(perf_M=10.0, perf_N=0.01)
CONS = dict(perf_M=10.0, perf_N=0.09)
OURS = dict(eta=0.05, B0=0.05)
# comparators: learning only, no certified archive or online LSTM of the proposed method
COMP = dict(replay=False, online_lstm=False)
# Pan et al. (composite learning) and Wang et al. (event-triggered composite learning): gains chosen on DEV
CEL = dict(L1=4.0, L2=60.0, gamma=5.0, kappa=5.0, taud=1.0, sigma_e=0.1)
WANG = dict(K=60.0, Lam=4.0, Gamma=5.0)
# Hart et al. (PI-LSTM): the published gains. dev_select_hart.py shows that, at alpha = 7, the median error on DEV
# varies by less than 4% over k1 in {0.8, ..., 10}
HART = dict(alpha=7.0, k1=0.8)

CASES = {
    # proposed method (LACE-PI-LSTM) and its ablations
    "proposed_cons": dict(**OURS, **CONS),
    "proposed_sens": dict(**OURS, **SENS),
    "no_coupling_cons": dict(**OURS, **CONS, couple=False),
    "no_coupling_sens": dict(**OURS, **SENS, couple=False),
    "no_replay_cons": dict(**OURS, **CONS, replay=False),
    "no_replay_sens": dict(**OURS, **SENS, replay=False),
    "no_online_lstm_cons": dict(**OURS, **CONS, online_lstm=False),
    "single_expert_cons": dict(**OURS, **CONS, single_expert=True),
    # one archive over all modes has no fixed true parameter, so its credit is not certified: compare with
    # no_coupling_cons
    "single_expert_nocpl_cons": dict(**OURS, **CONS, single_expert=True, couple=False),
    # experts without the certified supervisor (static threshold chosen on DEV by dev_select_static.py)
    "static_et": dict(**OURS, policy="static_et", et_c1=0.0, et_c0=0.3),
    # comparators
    "hart_pilstm": dict(policy="hart", **COMP),
    "pan_cel": dict(policy="cel", cel_kw=CEL, **COMP),
    "wang_etclrc": dict(policy="wang", wang_kw=WANG, **COMP),
}
# pick-and-place scenario
for _c in ("proposed_cons", "no_coupling_cons", "static_et", "hart_pilstm", "pan_cel", "wang_etclrc"):
    CASES["pp_" + _c] = dict(CASES[_c], scenario="pickplace")
# guaranteed tracking level eta, with and without the learning credit
for _eta in (0.005, 0.01, 0.02, 0.05):
    for _cpl in (True, False):
        CASES[f"curve_eta{_eta}_{'coupled' if _cpl else 'uncoupled'}"] = dict(
            eta=_eta, h=min(0.003, 0.6 * 0.1 * _eta), B0=0.05, **CONS, couple=_cpl)


def kwargs(case, k):
    """Overrides of case on test sequence k, including the per-sequence initial network weights."""
    kw = dict(CASES[case])
    if kw.get("policy") == "hart":
        kw["hart_kw"] = dict(HART, seed=2403 + 100 * k)
    elif kw.get("policy") not in ("cel", "wang"):
        kw["weight_seed"] = 2404 + 100 * k
    return kw


def build(case, family, k, **extra):
    return configs.twolink(family, **kwargs(case, k), **seeds(k), **extra)


def result_name(case, family, k):
    if case.startswith("pp_"):
        return f"pp_{family}_{case[3:]}_s{k}.pkl"
    if case.startswith("curve_"):
        return f"curve_{family}_{case[6:]}_s{k}.pkl"
    return f"{family}_{case}_s{k}.pkl"
