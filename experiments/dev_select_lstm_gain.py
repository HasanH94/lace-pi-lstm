"""Gain gamma_w of the recurrent (LSTM) learning law on the development sequence (inertia family, 24 s,
conservative trigger), compared with no recurrent learning.

    python -m experiments.dev_select_lstm_gain

The paper uses gamma_w = 1000.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from lace import configs, supervisor as SV
from experiments.cases import DEV, CONS

JOBS = [("no recurrent learning", dict(online_lstm=False))] + [(f"gamma_w={g:g}", dict(gamma_w=g)) for g in (300.0, 1000.0, 3000.0)]


def one(a, dev=DEV):
    name, kw = a
    model, ref, cfg = configs.twolink("inertia", T=24.0, eta=0.05, B0=0.05, **CONS, **kw, **dev)
    o = SV.Supervisor(model, ref, cfg).run(verbose=False)
    en = np.linalg.norm(o["e"], axis=1)
    lo = np.array(o["lstm_out"])
    return (f"{name:22s} updates/s {o['refresh'].sum() / 24.0:6.1f}  median {1e3 * np.median(en):.2f} mrad  "
            f"p95 {1e3 * np.percentile(en, 95):.2f} mrad  mean |LSTM output| {lo.mean():.3f}  "
            f"recurrent steps accepted {o['lstm_acc'].mean():.2f}  t_f {o['tf']}")


if __name__ == "__main__":
    with ProcessPoolExecutor(len(JOBS)) as ex:
        for r in ex.map(one, JOBS):
            print(r, flush=True)
