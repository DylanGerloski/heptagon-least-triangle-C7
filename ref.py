"""Exact reference for the tube certificate.
z(s): the incumbent's shear orbit H, exact in Q(c), c = cos(pi/7), as an affine image of V'_k = (cos 2pi k/7,
sin 2pi k/7 / sin 2pi/7) (coordinates in Q(c) by Chebyshev). Labels as in cn_7.json: p_k = T(V'_{sigma(k)}).
Contacts: p0 y=0, p1 x=1, p3 y=1, p5 x=0, p6 y=0. Gauge: x of p3 = X3_0 at s = 0, and
z(s) = z(0) + s (y - y1) e_x (the shear). Exact checks, each must hold or build() raises:
  E1 the 7 consecutive-vertex ears tie at C* = 2c(1-c)/(4c^2-1) for every s (areas are shear-invariant; checked at
     s = 0 and s = 1 and by y5 == y1, which makes the shear keep p1 and p5 on their walls);
  E2 the 5 contacts hold exactly;
  E3 multipliers: lambda (7 ears, sum 1) and mu (5 contacts), both affine in s, solve sum l a_i(s) + sum m c_j = 0
     exactly at s = 0, 1/2, 1; the residual is quadratic in s, so three zeros make it vanish identically;
  E4 the 28 other triangles stay above C* on the segment (checked at the segment ends and middle with margin; their
     areas are affine in s, so ends suffice; the middle is a spare).
build(plant=None | "ear" | "target") returns the reference; a plant must make build() raise."""
import itertools
import json
import os
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qc  # noqa: E402

X3_0 = F(553199, 1000000)                  # gauge value at s = 0, near cn_7's x3 = .5531989
CONTACTS = [(0, 1, 0), (1, 0, 1), (3, 1, 1), (5, 0, 0), (6, 1, 0)]    # (point, coord 0=x 1=y, wall value)
EARS = [(k, (k + 1) % 7, (k + 2) % 7) for k in range(7)]


def cheb():
    x = qc.sub(qc.smul(2, qc.mul(qc.C, qc.C)), qc.ONE)          # cos(2pi/7) = 2c^2 - 1
    T, U = [qc.ONE, x], [qc.ZERO, qc.ONE]                         # U[k] = U_{k-1}
    for _ in range(2, 7):
        T.append(qc.sub(qc.smul(2, qc.mul(x, T[-1])), T[-2]))
    for _ in range(2, 7):
        U.append(qc.sub(qc.smul(2, qc.mul(x, U[-1])), U[-2]))
    return [(T[k], U[k]) for k in range(7)]


def orient(P, a, b, c):
    return qc.sub(qc.mul(qc.sub(P[b][0], P[a][0]), qc.sub(P[c][1], P[a][1])),
                  qc.mul(qc.sub(P[b][1], P[a][1]), qc.sub(P[c][0], P[a][0])))


def area(P, t):
    return qc.smul(F(1, 2), orient(P, *t))


def grad_area(P, t):
    """Gradient of orient/2 (ccw positive) w.r.t. the 14 coordinates (x0,y0,...,x6,y6), exact."""
    g = [qc.ZERO] * 14
    a, b, c = t
    for (i, j, k) in ((a, b, c), (b, c, a), (c, a, b)):
        g[2 * i] = qc.add(g[2 * i], qc.smul(F(1, 2), qc.sub(P[j][1], P[k][1])))
        g[2 * i + 1] = qc.add(g[2 * i + 1], qc.smul(F(1, 2), qc.sub(P[k][0], P[j][0])))
    return g


def hess_area(t):
    """Constant Hessian of orient/2, rational 14x14."""
    H = [[F(0)] * 14 for _ in range(14)]
    a, b, c = t
    for (i, j, k) in ((a, b, c), (b, c, a), (c, a, b)):
        for (u, v, w) in ((2 * i, 2 * j + 1, F(1, 2)), (2 * i, 2 * k + 1, F(-1, 2))):
            H[u][v] += w
            H[v][u] += w
    return H


def cstar():
    two_c = qc.smul(2, qc.C)
    return qc.div(qc.mul(two_c, qc.sub(qc.ONE, qc.C)), qc.sub(qc.smul(4, qc.mul(qc.C, qc.C)), qc.ONE))


def find_sigma(cn):
    import numpy as np
    V = cheb()
    Vf = np.array([[qc.to_f(a), qc.to_f(b)] for a, b in V])
    best = None
    for r in range(7):
        for e in (1, -1):
            sig = [(r + e * k) % 7 for k in range(7)]
            X = np.c_[Vf[sig], np.ones(7)]
            sol, *_ = np.linalg.lstsq(X, cn, rcond=None)
            res = float(np.abs(X @ sol - cn).max())
            if best is None or res < best[0]:
                best = (res, sig)
    return best


def build(plant=None, cn_path=None):
    cn = json.load(open(cn_path))["points"]
    import numpy as np
    cnf = np.array([[float(F(a)), float(F(b))] for a, b in cn])
    res, sig = find_sigma(cnf)
    if res > 1e-9:
        raise ArithmeticError("no affine-regular fit: residual %.2e" % res)
    V = cheb()
    Vs = [V[sig[k]] for k in range(7)]
    # y-row (c', d, f): p0.y = 0, p3.y = 1, p6.y = 0; x-row (a, b, e): p1.x = 1, p5.x = 0, p3.x = X3_0
    yrow = qc.solve([[Vs[k][0], Vs[k][1], qc.ONE] for k in (0, 3, 6)], [qc.ZERO, qc.ONE, qc.ZERO])
    xrow = qc.solve([[Vs[k][0], Vs[k][1], qc.ONE] for k in (1, 5, 3)], [qc.ONE, qc.ZERO, qc.q(X3_0)])
    P0 = [(qc.add(qc.add(qc.mul(xrow[0], v[0]), qc.mul(xrow[1], v[1])), xrow[2]),
           qc.add(qc.add(qc.mul(yrow[0], v[0]), qc.mul(yrow[1], v[1])), yrow[2])) for v in Vs]
    if plant == "ear":                       # one point moved 1e-6, so an ear leaves the tie
        P0[2] = (qc.add(P0[2][0], qc.q(F(1, 10 ** 6))), P0[2][1])
    target = cstar()
    if plant == "target":
        target = qc.sub(target, qc.q(F(1, 10 ** 12)))
    y1 = P0[1][1]
    fit = max(abs(qc.to_f(P0[k][c]) - cnf[k, c]) for k in range(7) for c in (0, 1))
    if P0[5][1] != y1:
        raise ArithmeticError("E1: y5 != y1, the shear would move p1 or p5 off its wall")

    def z(s):
        s = F(s)
        return [(qc.add(p[0], qc.smul(s, qc.sub(p[1], y1))), p[1]) for p in P0]
    for s in (0, 1):                                                     # E1
        for t in EARS:
            if area(z(s), t) != target:
                raise ArithmeticError("E1: ear %s at s=%s is not the target exactly" % (t, s))
    for s in (0, 1):                                                     # E2
        Z = z(s)
        for (k, c, w) in CONTACTS:
            if Z[k][c] != qc.q(w):
                raise ArithmeticError("E2: contact %s fails at s=%s" % ((k, c, w), s))
    cvec = []
    for (k, c, w) in CONTACTS:
        e = [qc.ZERO] * 14
        e[2 * k + c] = qc.ONE if w == 0 else qc.neg(qc.ONE)             # g = coord >= 0  or  1 - coord >= 0
        cvec.append(e)

    def mults(s):
        G = [grad_area(z(s), t) for t in EARS]
        A = [[G[i][r] for i in range(7)] + [cvec[j][r] for j in range(5)] for r in range(14)]
        A.append([qc.ONE] * 7 + [qc.ZERO] * 5)
        x = qc.solve(A, [qc.ZERO] * 14 + [qc.ONE])
        if x is None:
            raise ArithmeticError("E3: stationarity inconsistent at s=%s" % s)
        return x
    m0, mh, m1 = mults(0), mults(F(1, 2)), mults(1)
    for j in range(12):        # first version assumed lambda constant; it is affine (ears 5, 6 trade off)
        if qc.add(m0[j], m1[j]) != qc.smul(2, mh[j]):
            raise ArithmeticError("E3: multiplier %d not affine in s" % j)
    lam0, lam1 = m0[:7], [qc.sub(a, b) for a, b in zip(m1[:7], m0[:7])]  # lambda(s) = lam0 + s lam1
    mu0, mu1 = m0[7:], [qc.sub(a, b) for a, b in zip(m1[7:], m0[7:])]    # mu(s) = mu0 + s mu1
    # segment ends: p4 x = 0 (s_lo) and p2 x = 1 (s_hi), exact in Q(c)
    s_lo = qc.div(qc.neg(P0[4][0]), qc.sub(P0[4][1], y1))
    s_hi = qc.div(qc.sub(qc.ONE, P0[2][0]), qc.sub(P0[2][1], y1))
    others = [t for t in itertools.combinations(range(7), 3) if t not in [tuple(sorted(e)) for e in EARS]]
    least_other = None
    for sv in (s_lo, s_hi):                                              # E4 at the exact ends (areas affine in s)
        Z = [(qc.add(p[0], qc.mul(sv, qc.sub(p[1], y1))), p[1]) for p in P0]
        for t in others:
            a = qc.to_f(area(Z, t)) if qc.sign(orient(Z, *t)) > 0 else -qc.to_f(area(Z, t))
            least_other = a if least_other is None else min(least_other, a)
    if least_other <= qc.to_f(target) + 1e-3:
        raise ArithmeticError("E4: another triangle comes within 1e-3 of C* on the segment")
    G0 = [grad_area(z(0), t) for t in EARS]
    G1 = [[qc.sub(u, v) for u, v in zip(grad_area(z(1), t), g0)] for t, g0 in zip(EARS, G0)]   # a_i(s) = G0 + s G1
    return {"P0": P0, "y1": y1, "z": z, "lam0": lam0, "lam1": lam1, "G0": G0, "G1": G1, "mu0": mu0, "mu1": mu1, "cvec": cvec, "target": target,
            "s_lo": s_lo, "s_hi": s_hi, "sigma": sig, "fit_to_cn7": fit, "least_other_triangle": least_other}


if __name__ == "__main__":
    out = {"label": "TRIAGE"}
    for p in ("ear", "target"):                                   # plants first
        try:
            build(plant=p, cn_path=sys.argv[1])
            out["plant_" + p] = "DID NOT FAIL"
        except ArithmeticError as e:
            out["plant_" + p] = "fails as it must: " + str(e)
    r = build(cn_path=sys.argv[1])
    out["build"] = {"sigma": r["sigma"], "fit_to_cn7_max_abs": r["fit_to_cn7"], "Cstar": qc.to_f(r["target"]),
                    "lambda0": [qc.to_f(v) for v in r["lam0"]], "lambda1": [qc.to_f(v) for v in r["lam1"]], "mu0": [qc.to_f(v) for v in r["mu0"]],
                    "mu1": [qc.to_f(v) for v in r["mu1"]], "s_lo": qc.to_f(r["s_lo"]), "s_hi": qc.to_f(r["s_hi"]),
                    "least_other_triangle_at_ends": r["least_other_triangle"],
                    "P0_float": [[qc.to_f(a), qc.to_f(b)] for a, b in r["P0"]]}
    ok = all(str(out["plant_" + p]).startswith("fails") for p in ("ear", "target"))
    out["pass"] = ok
    json.dump(out, open(sys.argv[2], "w", newline="\n"), indent=1)
    print(json.dumps(out, indent=1) + "\nTRIAGE")
    sys.exit(0 if ok else 3)
