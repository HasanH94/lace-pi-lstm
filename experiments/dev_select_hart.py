"""Sensitivity of the PI-LSTM of Hart et al. to its gains (alpha, k1) on the development sequence (full 36 s,
inertia family; the published values of Table 2-1 for everything else). The paper uses the published alpha = 7,
k1 = 0.8; at alpha = 7 the median error varies by less than 4% over k1 in {0.8, ..., 10}.

    python -m experiments.dev_select_hart
"""
import itertools
import numpy as np
from lace import configs, supervisor as SV
from experiments.cases import DEV, DEV_HART_SEED
from concurrent.futures import ProcessPoolExecutor
GRID = list(itertools.product((2.0, 7.0), (0.8, 2.0, 5.0, 10.0, 20.0, 50.0)))
def one(a):
    al, k1 = a
    model, ref, cfg = configs.twolink("inertia", policy="hart", replay=False, online_lstm=False,
                                      hart_kw=dict(alpha=al, k1=k1, seed=DEV_HART_SEED),
                                      **{k: v for k, v in DEV.items() if k != "weight_seed"})
    o = SV.Supervisor(model, ref, cfg).run(verbose=False)
    en = np.linalg.norm(o["e"], axis=1)
    return al, k1, 1e3 * np.median(en), 1e3 * en[1000:].max(), (o["Sb"] / cfg["Smax"]).max()
if __name__ == "__main__":
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(one, GRID))
    for r in res:
        print("dev hart alpha=%g k1=%g  median %.3f mrad  max %.1f mrad  S/Smax %.2f" % r, flush=True)
    best = min(res, key=lambda r: r[2])
    print("chosen (min median): alpha=%g k1=%g" % best[:2])
