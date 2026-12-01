"""Exact arithmetic in Q(c), c = cos(pi/7), root of 8c^3 - 4c^2 - 4c + 1.
An element is a tuple of 3 Fractions (a0, a1, a2) = a0 + a1 c + a2 c^2. Own implementation. to_iv gives a rational interval that contains the value."""
from fractions import Fraction as F

ZERO, ONE = (F(0), F(0), F(0)), (F(1), F(0), F(0))
C = (F(0), F(1), F(0))


def q(x):
    return (F(x), F(0), F(0))


def add(a, b):
    return tuple(u + v for u, v in zip(a, b))


def sub(a, b):
    return tuple(u - v for u, v in zip(a, b))


def neg(a):
    return tuple(-u for u in a)


def mul(a, b):
    r = [F(0)] * 5
    for i in range(3):
        for j in range(3):
            r[i + j] += a[i] * b[j]
    for k in (4, 3):                      # c^3 = (4c^2 + 4c - 1) / 8
        t, r[k] = r[k], F(0)
        r[k - 1] += t / 2
        r[k - 2] += t / 2
        r[k - 3] -= t / 8
    return tuple(r[:3])


def smul(s, a):
    s = F(s)
    return tuple(s * u for u in a)


def inv(a):
    if a == ZERO:
        raise ZeroDivisionError("Q(c) zero")
    cols = [mul(a, e) for e in (ONE, C, mul(C, C))]
    M = [[cols[k][i] for k in range(3)] + [F(int(i == 0))] for i in range(3)]
    for i in range(3):
        p = next(r for r in range(i, 3) if M[r][i] != 0)
        M[i], M[p] = M[p], M[i]
        M[i] = [v / M[i][i] for v in M[i]]
        for r in range(3):
            if r != i and M[r][i] != 0:
                M[r] = [u - M[r][i] * v for u, v in zip(M[r], M[i])]
    return tuple(M[i][3] for i in range(3))


def div(a, b):
    return mul(a, inv(b))


# c enclosure by exact bisection on the minimal polynomial (one root in [0.9, 0.91])
def _p(x):
    return 8 * x ** 3 - 4 * x ** 2 - 4 * x + 1


_lo, _hi = F(9, 10), F(91, 100)
assert _p(_lo) < 0 < _p(_hi)
for _ in range(230):
    _m = (_lo + _hi) / 2
    if _p(_m) < 0:
        _lo = _m
    else:
        _hi = _m
C_LO, C_HI = _lo, _hi                      # width 2^-230 * 0.01


def check_c(lo=None, hi=None):
    """Exact enclosure check: [lo, hi] brackets the root of 8c^3 - 4c^2 - 4c + 1 and holds
    no other root. p(lo) < 0 < p(hi) gives a root inside; p'(x) = 24x^2 - 8x - 4 is increasing for x > 1/6 and
    p'(lo) > 0, so p is strictly increasing on [lo, hi] and the root there is unique. lo >= 9/10 keeps it the root
    cos(pi/7) (the cubic's other roots are cos(3pi/7) ~ .2225 and cos(5pi/7) ~ -.6235). Returns True or False."""
    lo, hi = (C_LO if lo is None else lo), (C_HI if hi is None else hi)
    return bool(F(9, 10) <= lo < hi and _p(lo) < 0 < _p(hi) and 24 * lo * lo - 8 * lo - 4 > 0)


def plant_c():
    """PLANT: the half of [C_LO, C_HI] that does not hold the root, a shrunken c-interval. check_c must refuse it."""
    m = (C_LO + C_HI) / 2
    return (C_LO, m) if _p(m) < 0 else (m, C_HI)


def to_iv(a):
    """Rational [lo, hi] containing a0 + a1 c + a2 c^2 (c in [C_LO, C_HI], c > 0)."""
    vals = [a[0] + a[1] * x + a[2] * x * x for x in (C_LO, C_HI)]
    # a2 c^2 + a1 c is monotone on an interval this narrow unless its vertex lies inside; widen by the exact bound
    lo, hi = min(vals), max(vals)
    w = (abs(a[1]) + 2 * abs(a[2])) * (C_HI - C_LO)
    return lo - w, hi + w


def to_f(a):
    lo, hi = to_iv(a)
    return float((lo + hi) / 2)


def sign(a):
    lo, hi = to_iv(a)
    if lo > 0:
        return 1
    if hi < 0:
        return -1
    if a == ZERO:
        return 0
    raise ArithmeticError("sign undecided at 2^-230: %r" % (a,))


def solve(A, b):
    """Exact Gaussian elimination over Q(c) for a consistent (possibly overdetermined) system; returns x or None."""
    m, n = len(A), len(A[0])
    M = [list(A[i]) + [b[i]] for i in range(m)]
    piv, r = [], 0
    for col in range(n):
        p = next((i for i in range(r, m) if M[i][col] != ZERO), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        iv = inv(M[r][col])
        M[r] = [mul(v, iv) for v in M[r]]
        for i in range(m):
            if i != r and M[i][col] != ZERO:
                f = M[i][col]
                M[i] = [sub(u, mul(f, v)) for u, v in zip(M[i], M[r])]
        piv.append(col)
        r += 1
    if any(M[i][n] != ZERO for i in range(r, m)):
        return None                                   # inconsistent
    if r < n:
        raise ArithmeticError("underdetermined: rank %d of %d" % (r, n))
    x = [ZERO] * n
    for i, col in enumerate(piv):
        x[col] = M[i][n]
    return x
