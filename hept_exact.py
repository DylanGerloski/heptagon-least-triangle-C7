"""Exact attainment of C* by the affine-regular heptagon in the unit square. python -I hept_exact.py
All arithmetic in Q(c), c = cos(pi/7) (basis 1, c, c^2; 8c^3 = 4c^2 + 4c - 1), no floats in any verdict. Signs by
interval on c bracketed to 2^-200 from its cubic; equality by exact coefficients (the cubic is irreducible).
Regular heptagon, an edge flush at the bottom: vertex k at angle -pi/2 + (2k+1)pi/7. Its bounding rectangle is
2R sin(3pi/7) wide (vertices 1, 5) and R(1 + c) high. Scaled to the unit square:
x_k = (U_2k + U_2)/(2 U_2), y_k = (c - T_(2k+1))/(1 + c), Chebyshev U and T in c.
Checks: inside [0,1]^2; strict convex position (all 35 triples positively oriented in cyclic order); the least of the 35
areas equals C* = 2c(1-c)/(4c^2-1) exactly; which triples attain it.
Exit code: 0 only if the real points pass every
check and both plants fail, else 3.
Plants, each must fail: (1) p3 moved down by 1/1000 (least must drop below C*); (2) p2 and p4 swapped (convex must fail)."""
import itertools, json, sys
from fractions import Fraction as F
def red(a):
    a = list(a) + [F(0)] * 3
    for k in range(len(a) - 1, 2, -1):
        t = a[k]; a[k] = F(0)
        a[k-1] += t * F(4, 8); a[k-2] += t * F(4, 8); a[k-3] -= t * F(1, 8)
    return tuple(a[:3])
def add(a, b): return tuple(u + v for u, v in zip(a, b))
def sub(a, b): return tuple(u - v for u, v in zip(a, b))
def mul(a, b):
    r = [F(0)] * 5
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            r[i+j] += u * v
    return red(r)
def inv(a):
    cols = [mul(a, tuple(F(int(i == k)) for i in range(3))) for k in range(3)]
    M = [[cols[k][i] for k in range(3)] + [F(int(i == 0))] for i in range(3)]
    for i in range(3):
        piv = next(r for r in range(i, 3) if M[r][i] != 0); M[i], M[piv] = M[piv], M[i]
        M[i] = [v / M[i][i] for v in M[i]]
        for r in range(3):
            if r != i:
                M[r] = [u - M[r][i] * v for u, v in zip(M[r], M[i])]
    return tuple(M[i][3] for i in range(3))
def k(q): return (F(q), F(0), F(0))
C1 = (F(0), F(1), F(0))
cub = lambda x: 8*x**3 - 4*x**2 - 4*x + 1
lo, hi = F(9, 10), F(901, 1000)
assert cub(lo) * cub(hi) < 0
for _ in range(200):
    m = (lo + hi) / 2
    if cub(lo) * cub(m) <= 0: hi = m
    else: lo = m
def sign(a):
    if all(v == 0 for v in a): return 0
    l = h = F(0)
    for i, v in enumerate(a):  # c > 0, so c^i is increasing on [lo, hi]
        p, q = v * lo**i, v * hi**i
        l += min(p, q); h += max(p, q)
    assert l > 0 or h < 0, "bracket too wide"
    return 1 if l > 0 else -1
def lt(a, b): return sign(sub(b, a)) > 0
U = [k(1), mul(k(2), C1)]; T = [k(1), C1]
for n in range(2, 16):
    U.append(sub(mul(mul(k(2), C1), U[-1]), U[-2])); T.append(sub(mul(mul(k(2), C1), T[-1]), T[-2]))
i2u2 = inv(mul(k(2), U[2])); i1c = inv(add(k(1), C1))
P = [(mul(add(U[2*j], U[2]), i2u2), mul(sub(C1, T[2*j+1]), i1c)) for j in range(7)]
Cs = mul(mul(mul(k(2), C1), sub(k(1), C1)), inv(sub(mul(k(4), mul(C1, C1)), k(1))))
def area2(Q, a, b, c):
    return sub(mul(sub(Q[b][0], Q[a][0]), sub(Q[c][1], Q[a][1])), mul(sub(Q[b][1], Q[a][1]), sub(Q[c][0], Q[a][0])))
def judge(Q):
    inside = all(sign(v) >= 0 and sign(sub(k(1), v)) >= 0 for p in Q for v in p)
    A = {t: mul(k(F(1, 2)), area2(Q, *t)) for t in itertools.combinations(range(7), 3)}
    convex = all(sign(a) > 0 for a in A.values())
    m = min(A.values(), key=lambda a: [sign(sub(a, b)) for b in A.values()].count(1))  # fewest larger-than relations
    assert all(not lt(b, m) for b in A.values())
    return {"inside": inside, "strict_convex": convex, "least_equals_Cstar": m == Cs, "least_below_Cstar": lt(m, Cs),
            "argmin": [list(t) for t, a in A.items() if a == m],
            "contacts": [[j, q, b] for j, p in enumerate(P) for q in range(2) for b in (0, 1) if Q[j][q] == k(b)]}
out = {"label": "TRIAGE", "c_bracket_width_log2": -200, "real": judge(P)}
P1 = list(P); P1[3] = (P[3][0], sub(P[3][1], k(F(1, 1000)))); out["plant_p3_down"] = judge(P1)
P2 = list(P); P2[2], P2[4] = P[4], P[2]; out["plant_swap"] = judge(P2)
out["plants_fail"] = (not out["plant_p3_down"]["least_equals_Cstar"]) and out["plant_p3_down"]["least_below_Cstar"] and not out["plant_swap"]["strict_convex"]
out["points_float"] = [[float(sum(v * F(0.9009688679024191)**i for i, v in enumerate(x))) for x in p] for p in P]
print(json.dumps(out, indent=1))
r = out["real"]
sys.exit(0 if (r["inside"] and r["strict_convex"] and r["least_equals_Cstar"] and out["plants_fail"]) else 3)
