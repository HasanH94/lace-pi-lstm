"""Run the simulations of the paper.

    python -m experiments.run                 # every case, both families, test sequences 0..4
    python -m experiments.run proposed_cons   # selected cases (comma separated)
    python -m experiments.run all 0           # selected test sequences (comma separated)
    python -m experiments.run --stress        # stress test (Sec. VII), written to results_stress/

Each run is saved as one pickle in results/ (results_stress/), with the full logged trajectory and its
configuration. Finished runs are skipped. A run takes 5-90 min on one CPU core; runs execute in parallel.

Stress test, fixed before it was run: four times the disturbance bound (the supervisor is told the new bound)
and a mode-switching generator three times faster, with the Table I parameters of proposed_cons and static_et.
"""
import os
import sys
import time
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lace import supervisor as SV
from experiments.cases import CASES, FAMILIES, SEEDS, build, result_name

STRESS = dict(dbar=0.2, q_scale=3.0)
STRESS_CASES = ("proposed_cons", "static_et")


def one(job):
    case, family, k, root, extra = job
    path = os.path.join(root, result_name(case, family, k))
    if os.path.exists(path):
        return f"{path}: exists, skipped"
    model, ref, cfg = build(case, family, k, **extra)
    t0 = time.time()
    out = SV.Supervisor(model, ref, cfg).run(verbose=False)
    out.update(cfg=cfg, case=case, family=family, seed=k, wall=time.time() - t0)
    with open(path + ".tmp", "wb") as f:
        pickle.dump(out, f)
    os.replace(path + ".tmp", path)
    en = np.linalg.norm(out["e"], axis=1)
    return (f"{case:26s} {family:8s} s{k}  median |e| {1e3 * np.median(en):7.3f} mrad  "
            f"updates {int(np.sum(out['refresh'])):6d}  max S/Smax {np.max(out['Sb']) / cfg['Smax']:.3f}  "
            f"certificate lost at {out['tf']}  {out['wall']:.0f} s")


def main(argv):
    stress = "--stress" in argv
    argv = [a for a in argv if a != "--stress"]
    if stress:
        cases, root, extra = list(STRESS_CASES), "results_stress", STRESS
    else:
        cases, root, extra = list(CASES), "results", {}
    if argv and argv[0] != "all":
        cases = argv[0].split(",")
    ks = [int(x) for x in argv[1].split(",")] if len(argv) > 1 else list(SEEDS)
    os.makedirs(root, exist_ok=True)
    jobs = [(c, f, k, root, extra) for c in cases for f in FAMILIES for k in ks]
    print(f"{len(jobs)} runs -> {root}/", flush=True)
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count() or 1)) as ex:
        for line in ex.map(one, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
