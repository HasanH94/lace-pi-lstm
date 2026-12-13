"""Minimal outward-rounded interval arithmetic on numpy arrays.

Every operation rounds the lower end down and the upper end up by one ulp
(np.nextafter), so each result encloses the exact real result of the same
operation on the exact real endpoints.  This is used for the certified
bounds that enter the safety and reserve guards.
"""
import numpy as np

_INF = np.inf


def _dn(x):
    return np.nextafter(x, -_INF)


def _up(x):
    return np.nextafter(x, _INF)


class I:
    __slots__ = ("lo", "hi")
    __array_priority__ = 1000

    def __init__(self, lo, hi=None):
        lo = np.asarray(lo, dtype=float)
        hi = lo if hi is None else np.asarray(hi, dtype=float)
        self.lo, self.hi = lo, hi

    # construction helpers -------------------------------------------------
    @staticmethod
    def pm(c, r):
        c = np.asarray(c, float)
        r = np.asarray(r, float)
        return I(_dn(c - r), _up(c + r))

    def __repr__(self):
        return f"I({self.lo}, {self.hi})"

    def __getitem__(self, k):
        return I(self.lo[k], self.hi[k])

    @property
    def mag(self):
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    @property
    def mid(self):
        return 0.5 * (self.lo + self.hi)

    # arithmetic -----------------------------------------------------------
    @staticmethod
    def _c(x):
        return x if isinstance(x, I) else I(x)

    def __add__(self, o):
        o = I._c(o)
        return I(_dn(self.lo + o.lo), _up(self.hi + o.hi))

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, o):
        o = I._c(o)
        return I(_dn(self.lo - o.hi), _up(self.hi - o.lo))

    def __rsub__(self, o):
        return I._c(o) - self

    def __mul__(self, o):
        o = I._c(o)
        p = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi]
        lo = np.minimum.reduce(p)
        hi = np.maximum.reduce(p)
        return I(_dn(lo), _up(hi))

    __rmul__ = __mul__

    def recip_pos(self):
        assert np.all(self.lo > 0), "division by interval not bounded away from 0"
        return I(_dn(1.0 / self.hi), _up(1.0 / self.lo))

    def __truediv__(self, o):
        o = I._c(o)
        return self * o.recip_pos()

    def sq(self):
        m = self * self
        lo = np.where((self.lo <= 0) & (self.hi >= 0), 0.0, m.lo)
        return I(np.maximum(lo, 0.0), m.hi)

    def sum(self):
        lo = self.lo.sum()
        hi = self.hi.sum()
        n = self.lo.size
        # summation error bound: n ulps of the largest partial magnitude
        err = n * np.finfo(float).eps * max(np.abs(self.lo).sum(), np.abs(self.hi).sum())
        return I(_dn(lo - err), _up(hi + err))


def iv_sin(x: I) -> I:
    """Enclosure of sin over an interval (vectorised, conservative)."""
    lo, hi = x.lo, x.hi
    wide = (hi - lo) >= 2 * np.pi
    s_lo = np.minimum(np.sin(lo), np.sin(hi))
    s_hi = np.maximum(np.sin(lo), np.sin(hi))
    # contains a maximum pi/2 + 2k pi ?
    k_max = np.ceil((lo - np.pi / 2) / (2 * np.pi))
    has_max = (np.pi / 2 + 2 * np.pi * k_max) <= hi
    k_min = np.ceil((lo + np.pi / 2) / (2 * np.pi))
    has_min = (-np.pi / 2 + 2 * np.pi * k_min) <= hi
    s_hi = np.where(has_max | wide, 1.0, s_hi)
    s_lo = np.where(has_min | wide, -1.0, s_lo)
    # libm sin is accurate to < 1 ulp; widen by 2 ulps and clip to [-1, 1]
    return I(np.maximum(_dn(_dn(s_lo)), -1.0), np.minimum(_up(_up(s_hi)), 1.0))


def iv_cos(x: I) -> I:
    return iv_sin(x + np.pi / 2)


def norm_upper(x: I) -> float:
    """Certified upper bound on the Euclidean norm of any vector in the box."""
    m = x.mag
    return float(_up(_up(np.sqrt(_up(np.sum(m * m) * (1 + 4 * np.finfo(float).eps))))))
