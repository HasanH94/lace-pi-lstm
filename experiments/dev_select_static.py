"""Select the static-rule threshold of the 'experts without supervisor' ablation on the DEVELOPMENT sequence:
the threshold whose torque-update rate is closest to the proposed conservative controller's.

    python -m experiments.dev_select_static
"""
import numpy as np
from lace import configs, supervisor as SV
from experiments.cases import DEV
from concurrent.futures import ProcessPoolExecutor
JOBS = [("proposed_cons", dict(eta=0.05, B0=0.05, perf_M=10.0, perf_N=0.09))] + \
       [(f"static c0={c0}", dict(eta=0.05, B0=0.05, policy="static_et", et_c1=0.0, et_c0=c0)) for c0 in (0.1, 0.2, 0.3, 0.5, 1.0)]
def one(a):
    name, kw = a
    model, ref, cfg = configs.twolink("inertia", **kw, **DEV)
    o = SV.Supervisor(model, ref, cfg).run(verbose=False)
    en = np.linalg.norm(o["e"], axis=1)
    return name, o["refresh"].sum() / 36.0, 1e3 * np.median(en), (o["Sb"] / cfg["Smax"]).max()
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(one, JOBS))
    for r in res:
        print("dev %-16s updates/s %6.1f  median %.2f mrad  max S/Smax %.2f" % r, flush=True)
    ref = res[0][1]
    best = min(res[1:], key=lambda r: abs(r[1] - ref))
    print("chosen:", best[0], "(closest update rate to proposed_cons: %.1f vs %.1f /s)" % (best[1], ref))
