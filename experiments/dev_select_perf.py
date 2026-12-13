"""Performance-trigger thresholds (M_p, N_p) of LACE-PI-LSTM on the development sequence (inertia family, 12 s).

    python -m experiments.dev_select_perf

Prints updates and tracking error for each pair. The paper uses M_p = 10 with N_p = 0.01 (sensitive) and
N_p = 0.09 (conservative).
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from lace import configs, supervisor as SV
from experiments.cases import DEV

GRID = [(M, N) for M in (0.0, 10.0, 100.0) for N in (0.01, 0.04, 0.09, 0.25)]


def one(a, dev=DEV):
    M, N = a
    model, ref, cfg = configs.twolink("inertia", T=12.0, eta=0.05, B0=0.05, perf_M=M, perf_N=N, **dev)
    o = SV.Supervisor(model, ref, cfg).run(verbose=False)
    en = np.linalg.norm(o["e"], axis=1)
    return (f"M={M:5.1f} N={N:.2f}  updates/s {o['refresh'].sum() / 12.0:6.1f}  median {1e3 * np.median(en):.2f} mrad  "
            f"p95 {1e3 * np.percentile(en, 95):.2f} mrad  max S/Smax {o['Sb'].max() / cfg['Smax']:.2f}  t_f {o['tf']}")


if __name__ == "__main__":
    with ProcessPoolExecutor(len(GRID)) as ex:
        for r in ex.map(one, GRID):
            print(r, flush=True)
