"""Certified polyhedral computations for the recursive archive (Lemma 1)
and the certified readout update (Theorem 1).

Polytopes are   C = { z in [lo, hi] : G z <= h }.
* Infeasibility is declared only on a Farkas-type certificate y >= 0 with
      min_{z in box} (G^T y)^T z  -  y^T h  > 0,
  verified in exact rational arithmetic (Python Fractions represent every
  float exactly).  Any z in C would give y^T(Gz - h) <= 0, a contradiction.
* Lower bounds on min_{z in C} c^T z use weak LP duality: for any y >= 0,
      c^T z >= (c + G^T y)^T z - y^T h >= min_box (c + G^T y)^T z - y^T h,
  again evaluated exactly, so an inexact LP solver affects only tightness.
"""
from fractions import Fraction
import math
import numpy as np
from scipy.optimize import linprog
import quadprog

_F = Fraction


def _box_min_exact(c, lo, hi):
    """exact min_{lo<=z<=hi} c^T z with c a list of Fractions."""
    tot = _F(0)
    for cj, l, u in zip(c, lo, hi):
        tot += cj * (_F(float(l)) if cj >= 0 else _F(float(u)))
    return tot


def _comb_exact(y, G, h, c0=None):
    """returns (c0 + G^T y) as Fractions and y^T h as Fraction (y sparse)."""
    n = G.shape[1]
    cc = [_F(float(v)) for v in c0] if c0 is not None else [_F(0)] * n
    yh = _F(0)
    for i in np.nonzero(y)[0]:
        yi = _F(float(y[i]))
        row = G[i]
        for j in range(n):
            if row[j] != 0.0:
                cc[j] += yi * _F(float(row[j]))
        yh += yi * _F(float(h[i]))
    return cc, yh


def _clean_dual(y):
    y = np.asarray(y, float).copy()
    y[~np.isfinite(y)] = 0.0
    y[y < 0] = 0.0
    y[y < 1e-14 * max(1.0, y.max(initial=0.0))] = 0.0
    return y


def frac_floor(x: Fraction) -> float:
    f = float(x)
    if _F(f) > x:
        f = math.nextafter(f, -math.inf)
    return f


def frac_ceil(x: Fraction) -> float:
    f = float(x)
    if _F(f) < x:
        f = math.nextafter(f, math.inf)
    return f


def infeasibility_certificate(G, h, lo, hi):
    """Try to certify {z in [lo,hi]: Gz <= h} = empty.

    Returns (True, witness=None) only with an exactly verified certificate,
    (False, z) with an approximate feasible point when the LP finds one, or
    (False, None) when inconclusive.
    """
    m, n = G.shape
    if m == 0:
        return False, 0.5 * (lo + hi)
    # phase-1 LP:  min t  s.t.  G z - t <= h,  lo <= z <= hi
    c = np.zeros(n + 1)
    c[-1] = 1.0
    A = np.hstack([G, -np.ones((m, 1))])
    bounds = [(l, u) for l, u in zip(lo, hi)] + [(None, None)]
    res = linprog(c, A_ub=A, b_ub=h, bounds=bounds, method="highs")
    if res.status != 0:
        return False, None
    t = res.x[-1]
    z = res.x[:n]
    if t <= 0:
        return False, z
    y = _clean_dual(-res.ineqlin.marginals)
    if not np.any(y):
        return False, None
    cc, yh = _comb_exact(y, G, h)
    gap = _box_min_exact(cc, lo, hi) - yh
    if gap > 0:
        return True, None
    return False, None


def certified_min(cvec, G, h, lo, hi):
    """Certified lower bound (float, rounded down) on min_{z in C} c^T z,
    plus the approximate minimiser.  Returns (lb, z) or (None, None) if the
    LP fails (caller then uses the box bound, which is always valid)."""
    m, n = G.shape
    if m == 0:
        lb = _box_min_exact([_F(float(v)) for v in cvec], lo, hi)
        return frac_floor(lb), None
    res = linprog(cvec, A_ub=G, b_ub=h, bounds=list(zip(lo, hi)), method="highs")
    if res.status != 0:
        lb = _box_min_exact([_F(float(v)) for v in cvec], lo, hi)
        return frac_floor(lb), None
    y = _clean_dual(-res.ineqlin.marginals)
    cc, yh = _comb_exact(y, G, h, c0=cvec)
    lb = _box_min_exact(cc, lo, hi) - yh
    # the box-only bound is also valid; keep the better one
    lb_box = _box_min_exact([_F(float(v)) for v in cvec], lo, hi)
    return frac_floor(max(lb, lb_box)), res.x


def certified_bounding_box(G, h, lo, hi):
    """Certified outer box of C (each coordinate via certified_min)."""
    n = len(lo)
    blo, bhi = lo.copy(), hi.copy()
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        l, _ = certified_min(e, G, h, lo, hi)
        u, _ = certified_min(-e, G, h, lo, hi)
        blo[j] = max(lo[j], l)
        bhi[j] = min(hi[j], -u)
    return blo, bhi


def project_polytope(y, G, h, lo, hi):
    """Euclidean projection onto C by quadprog (dual active set), then
    clipped to the box.  Inexactness only reduces credit (Theorem 1)."""
    n = len(y)
    # quadprog: min 1/2 x^T x - y^T x  s.t.  Cq^T x >= b
    Cq = np.vstack([-G, np.eye(n), -np.eye(n)]).T if G.shape[0] else np.vstack([np.eye(n), -np.eye(n)]).T
    b = np.concatenate([-h, lo, -hi]) if G.shape[0] else np.concatenate([lo, -hi])
    try:
        x = quadprog.solve_qp(np.eye(n), np.asarray(y, float), Cq, b, 0)[0]
    except ValueError:
        x = np.clip(y, lo, hi)
    return np.clip(x, lo, hi)


def certified_J(theta, delta, gamma, G, h, lo, hi):
    """Certified upper bound J_hat >= J(delta) of eq. (25):
       J = (1/gamma) [theta^T d - min_{z in C} z^T d + 1/2 |d|^2]."""
    lb, _ = certified_min(delta, G, h, lo, hi)
    th = [_F(float(v)) for v in theta]
    d = [_F(float(v)) for v in delta]
    val = sum(a * b for a, b in zip(th, d)) - _F(lb) + _F(1, 2) * sum(b * b for b in d)
    return frac_ceil(val / _F(float(gamma)))
