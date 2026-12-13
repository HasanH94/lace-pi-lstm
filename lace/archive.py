"""Recursive falsification archive (Sec. III, Lemma 1, sound recursive archive) and the certified
readout update (Sec. IV-C, Theorem 1)."""
from collections import deque
import numpy as np
from . import certify as CF


class Archive:
    def __init__(self, lo, hi, capacity=40):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)   # (N,p)
        self.N, self.p = self.lo.shape
        self.capacity = capacity
        self.samples = {}                 # id -> dict(A, y, eps (N, n))
        self.next_id = 0
        self.reset()
        self.log = dict(certified=[], violations=[], lps=0)

    def reset(self):
        self.H = [[] for _ in range(self.N)]            # certified ids per mode
        self.G = [np.zeros((0, self.p)) for _ in range(self.N)]
        self.h = [np.zeros(0) for _ in range(self.N)]
        self.version = [0] * self.N
        self.bbox = [(self.lo[s].copy(), self.hi[s].copy()) for s in range(self.N)]
        self.pool = deque()
        self.fals = {}                    # (id, mode) -> True when certified falsified
        self.tested = {}                  # (id, mode) -> version at last test

    # constraints of F_{i,s}:  A z <= y + eps,  -A z <= -y + eps
    def _rows(self, i, s):
        smp = self.samples[i]
        A, y, eps = smp["A"], smp["y"], smp["eps"][s]
        return np.vstack([A, -A]), np.concatenate([y + eps, -y + eps])

    def _quick_falsified(self, i, s):
        """certified quick test against the certified outer box of C_s."""
        from .iv import I
        smp = self.samples[i]
        A, y, eps = smp["A"], smp["y"], smp["eps"][s]
        blo, bhi = self.bbox[s]
        for row in range(A.shape[0]):
            acc = I(0.0)
            for j in range(self.p):
                acc = acc + I(A[row, j]) * I(blo[j], bhi[j])
            lo_b = np.nextafter(y[row] - eps[row], -np.inf)
            hi_b = np.nextafter(y[row] + eps[row], np.inf)
            if float(acc.hi) < lo_b or float(acc.lo) > hi_b:
                return True
        return False

    def _test(self, i, s):
        key = (i, s)
        if self.fals.get(key, False):
            return True
        if self.tested.get(key, -1) == self.version[s]:
            return False
        self.tested[key] = self.version[s]
        if self._quick_falsified(i, s):
            self.fals[key] = True
            return True
        Gi, hi_ = self._rows(i, s)
        G = np.vstack([self.G[s], Gi])
        h = np.concatenate([self.h[s], hi_])
        self.log["lps"] += 1
        ok, _ = CF.infeasibility_certificate(G, h, self.lo[s], self.hi[s])
        if ok:
            self.fals[key] = True
        return ok

    def _certify(self, i, s, t):
        Gi, hi_ = self._rows(i, s)
        self.H[s].append(i)
        self.G[s] = np.vstack([self.G[s], Gi])
        self.h[s] = np.concatenate([self.h[s], hi_])
        self.version[s] += 1
        self.bbox[s] = CF.certified_bounding_box(self.G[s], self.h[s], self.lo[s], self.hi[s])
        self.log["certified"].append((t, i, s))

    def add(self, A, y, eps, t):
        i = self.next_id
        self.next_id += 1
        self.samples[i] = dict(A=np.asarray(A, float), y=np.asarray(y, float), eps=np.asarray(eps, float), t=t)
        self.pool.append(i)
        while len(self.pool) > self.capacity:
            old = self.pool.popleft()
            if all(old not in Hs for Hs in self.H):
                del self.samples[old]
        return i

    def recursive_pass(self, t):
        """Repeat the falsification test over the pool until no sample is
        certified.  Returns the list of modes whose sets changed."""
        changed = set()
        while True:
            progress = False
            for i in list(self.pool):
                alive = [s for s in range(self.N) if not self._test(i, s)]
                if len(alive) == 0:
                    # Lemma 1(ii): Assumption 2 or 4 violated -> discard, reset, rerun
                    self.log["violations"].append((t, i))
                    archived = [j for Hs in self.H for j in Hs]
                    pool = [j for j in self.pool if j != i]
                    del self.samples[i]
                    self.reset()
                    for j in sorted(set(archived + pool)):
                        self.pool.append(j)
                    changed = set(range(self.N))
                    progress = True
                    break
                if len(alive) == 1:
                    s = alive[0]
                    self.pool.remove(i)
                    self._certify(i, s, t)
                    changed.add(s)
                    progress = True
                    break
            if not progress:
                return sorted(changed)

    def gram(self, s, theta):
        if not self.H[s]:
            return None, None, 0
        A = np.vstack([self.samples[i]["A"] for i in self.H[s]])
        y = np.concatenate([self.samples[i]["y"] for i in self.H[s]])
        n = A.shape[0]
        G = A.T @ A / n
        b = A.T @ (y - A @ theta) / n
        return G, b, n


def readout_update(arch, s, theta, gamma, kcl, taus, eig_rel=1e-9):
    """Certified readout update of Theorem 1 for expert s.
    Returns (theta_plus, J_hat, info)."""
    lo, hi = arch.lo[s], arch.hi[s]
    G, h = arch.G[s], arch.h[s]
    cands = [np.zeros_like(theta)]
    Gm, b, n = arch.gram(s, theta)
    if Gm is not None:
        w, V = np.linalg.eigh(Gm)
        for lam, v in zip(w, V.T):
            if lam > eig_rel * max(w.max(), 1e-300):
                for tau in taus:
                    y = np.clip(theta + tau * kcl * gamma * v * (v @ b), lo, hi)   # Pi_Theta
                    cands.append(y - theta)
    best = (0.0, theta.copy(), "none")
    seen = []
    for k, d in enumerate(cands):
        tp = CF.project_polytope(theta + d, G, h, lo, hi)                # completion
        dp = tp - theta
        if any(np.allclose(dp, z, atol=1e-14) for z in seen):
            continue
        seen.append(dp)
        if np.linalg.norm(dp) == 0.0:
            continue
        J = CF.certified_J(theta, dp, gamma, G, h, lo, hi)
        if J < best[0]:
            best = (J, tp, "set" if k == 0 else "grad")
    J, tp, kind = best
    return tp, J, dict(kind=kind, ncand=len(cands), n=n)
