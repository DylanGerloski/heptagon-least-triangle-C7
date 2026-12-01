"""The corner, stage 1 item (ii): the EXACT checker.

CLAIM. Let X* = z(s_hi) be the hi corner of the exact orbit (ref.py, Q(c), c = cos(pi/7)), and let Q be the
sup-norm box of radius rho around X* meet the cube [0,1]^14. Then every configuration in Q has least triangle area <= C*.

PROOF PATH. Each line is checked exactly here: Q(c) equality, or rational outward bounds. Floats only choose the
weights m, n and kappa.
 P1. X* ties: all 7 ears have signed area C* exactly. The six walls hold exactly: BOX5 plus cb = p2 x = 1.
 P2. v = horizontal shear, v_x = -(y - y1); w = vertical shear, w_y = x - x0. Both are oriented into the cube:
     c_b.v > 0 and c_a.w > 0, with ca = p6 y = 0. The following hold exactly: c_a.v = c_b.w = 0, c_P.v = c_P.w = 0
     (P = the other 4 walls), a_i.v = a_i.w = 0, and v'H_i v = w'H_i w = 0 for each ear. So every ear stays at C*
     along X* + s v and X* + t w.
 P3. Multipliers at X*, solved exactly with qc.solve (consistent, full rank): sum l a_i + sum_P u c_j = 0 and
     sum l = 1. Slopes: sum lam1 a_i + sum l_i H_i v + sum_P mu1 c_j + mu1a c_a = 0 with sum lam1 = 0, and the same
     for (lam2, mu2, mu2b) with w and c_b. Also H1 v = 0 and H2 w = 0 exactly, where H1 = sum lam1 H_i and
     H2 = sum lam2 H_i.
 P4. Gauge: s = c_b.x / c_b.v, t = c_a.x / c_a.w, d = x - s v - t w. So d_a = d_b = 0, and the map is a linear
     bijection.
     nu_i = l_i + s lam1_i + t lam2_i - m_i a_i.d;  sg_j = u_j + s mu1_j + t mu2_j - n_j c_j.d (j in P).
     IDENTITY: F := sum nu_i E_i + sum sg_j c_j.d
                  = d'N d + gamma s t + s t g.d + s d'H1 d/2 + t d'H2 d/2 - (1/2) sum m_i (a_i.d)(x'H_i x),
     where N = H/2 - sum m a a' - sum n c c', g = H1 w + H2 v and gamma = v'H w.
     Both sides are polynomials of degree <= 3 in x. Their difference is checked to be exactly 0 on the 680 points of
     the principal lattice {x in N^14, sum x <= 3}. A polynomial of degree <= 3 that vanishes on that lattice is the
     zero polynomial (the lattice is unisolvent for P_3 in 14 variables). So the identity carries every term.
 P5. Bounds over Q itself. Q enters as per-coordinate displacement bounds [lo_k, hi_k]: the sup
     box, clipped by the cube faces Q includes. From those bounds alone:
     - c_j.x >= 0 for j in P, c_b.x >= 0 and c_a.x >= 0. This is read from lo/hi; a Q missing a face fails here.
     - 0 <= s <= S and 0 <= t <= T.
     - |d_k| <= max|x_k| + S|v_k| + T|w_k|, with d_a = d_b = 0, so |d| <= dmax.
     - |x| <= xmax.
 P6. kappa: -(M + kappa I) - 12 e I is positive definite by exact LDL' on the 12 kept coordinates, where M is N
     rounded to 2^-60 with entry error e. So d'N d <= -kappa |d|^2.
 P7. x'H_i x = 2 s t v'H_i w + 2 s v'H_i d + 2 t w'H_i d + d'H_i d, by P2. Hence on Q:
     F <= -s t * ST - |d|^2 * DG, where
       ST = |gamma| - dmax (|g| + sum m |a_i| |v'H_i w|)
       DG = kappa - (S ||H1|| + T ||H2||)/2 - sum m |a_i| (S |H_i v| + T |H_i w|) - dmax h sum m |a_i| / 2.
     Both are checked > 0 (gamma < 0 is checked exactly).
 P8. nu_i >= l_i - |lam1_i| S - |lam2_i| T - m_i |a_i| dmax > 0, and
     sg_j >= u_j - |mu1_j| S - |mu2_j| T - n_j max|c_j.x| > 0.
 P9. Every ear is positively oriented on Q: C*_lo - max|a_i| xmax - h xmax^2 / 2 > 0. So signed area = area.
 CONCLUSION. Take x in Q. If d != 0 or s t != 0, then F < 0 (P7). If every E_i >= 0, then F >= 0 (P5, P8), which is a
 contradiction. So some ear has area < C*. Otherwise d = 0 and s t = 0, so x = X* + s v or X* + t w, and every ear is
 exactly C* (P2). Either way, least area <= C*.
PLANTS, each must be refused: radius 5r; the centre's p3 y moved by r; Q without p1's x <= 1 face; Q without p2's
x <= 1 face; and qc.plant_c.
WITNESSES, each must be accepted: exact points on both rays inside Q have F = 0, d = 0 and s t = 0. A strict control:
X* + s v + t w with s, t > 0 has its least ear exactly below C*.
  python -I cert_exact.py [WITNESS_JSON]   (WITNESS_JSON: a list of configs, 14 coords each as [a0, a1, a2] strings)"""
import itertools
import json
import os
import sys
import time
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
TC = HERE  # repo copy: qc, ref, cert sit beside this file
sys.path.insert(0, TC)
import qc  # noqa: E402
import ref  # noqa: E402
import cert  # noqa: E402

CN = os.path.join(HERE, "cn_7.json")
OUT = os.path.join(HERE, "cert_exact.json")
FLT = json.load(open(os.path.join(HERE, "cert_float.json")))
R0 = F(3.175494926394232e-4)                        # the aperture r, exact as the float's binary value
CA, CB = (6, 1, 0), (2, 0, 1)
PACT = [(0, 1, 0), (1, 0, 1), (3, 1, 1), (5, 0, 0)]
WALLS = PACT + [CA, CB]
iA, iB = 2 * CA[0] + CA[1], 2 * CB[0] + CB[1]
KEEP = [k for k in range(14) if k not in (iA, iB)]
Z, ONE = qc.ZERO, qc.ONE
T0 = time.process_time()
OUTD = {"label": "TRIAGE", "items": {}}


def put(k, v):
    OUTD["items"][k] = v
    OUTD["cpu_s"] = round(time.process_time() - T0, 1)
    json.dump(OUTD, open(OUT, "w", newline="\n"), indent=1, default=str)
    print(k, json.dumps(v, default=str)[:400], flush=True)


def dot(a, b):
    r = Z
    for u, w in zip(a, b):
        if u != Z and w != Z:
            r = qc.add(r, qc.mul(u, w))
    return r


def ab(a):                                           # rational upper bound on |a|
    lo, hi = qc.to_iv(a)
    return max(abs(lo), abs(hi))


def lo_of(a):
    return qc.to_iv(a)[0]


def norm_up(vec):
    return cert.sqrt_up(sum(ab(a) ** 2 for a in vec))


def matvec(Hr, x):                                   # Hr rational 14x14 (sparse), x Q(c)
    return [dot([qc.q(h) if h else Z for h in row], x) for row in Hr]


def qform(Hr, x, y):
    r = Z
    for i in range(14):
        if x[i] == Z:
            continue
        for j in range(14):
            if Hr[i][j] and y[j] != Z:
                r = qc.add(r, qc.smul(Hr[i][j], qc.mul(x[i], y[j])))
    return r


def cvec(wall):
    k, c, wv = wall
    e = [Z] * 14
    e[2 * k + c] = ONE if wv == 0 else qc.neg(ONE)
    return e


def build(plant=None):
    """Exact objects at the centre. plant="centre" moves p3's y by r; P1 must then raise."""
    R = ref.build(cn_path=CN)
    y1, s_hi = R["y1"], R["s_hi"]
    P = [(qc.add(p[0], qc.mul(s_hi, qc.sub(p[1], y1))), p[1]) for p in R["P0"]]
    if plant == "centre":
        P[3] = (P[3][0], qc.sub(P[3][1], qc.q(R0)))
    Cs = R["target"]
    for t in ref.EARS:                                                           # P1
        if ref.area(P, t) != Cs:
            raise ArithmeticError("P1: ear %s is not C* exactly at the centre" % (t,))
    for (k, c, wv) in WALLS:
        if P[k][c] != qc.q(wv):
            raise ArithmeticError("P1: wall %s does not hold at the centre" % ((k, c, wv),))
    X = [P[k][c] for k in range(7) for c in (0, 1)]
    v = [Z] * 14
    w = [Z] * 14
    for k in range(7):
        v[2 * k] = qc.neg(qc.sub(P[k][1], y1))
        w[2 * k + 1] = qc.sub(P[k][0], P[0][0])
    ca, cb = cvec(CA), cvec(CB)
    if qc.sign(dot(cb, v)) < 0:
        v = [qc.neg(a) for a in v]
    if qc.sign(dot(ca, w)) < 0:
        w = [qc.neg(a) for a in w]
    G = [ref.grad_area(P, t) for t in ref.EARS]
    HE = [ref.hess_area(t) for t in ref.EARS]
    CP = [cvec(j) for j in PACT]
    facts = {"cb.v>0": qc.sign(dot(cb, v)) > 0, "ca.w>0": qc.sign(dot(ca, w)) > 0,
             "ca.v=0": dot(ca, v) == Z, "cb.w=0": dot(cb, w) == Z,
             "cP.v=0": all(dot(c, v) == Z for c in CP), "cP.w=0": all(dot(c, w) == Z for c in CP),
             "a.v=0": all(dot(a, v) == Z for a in G), "a.w=0": all(dot(a, w) == Z for a in G),
             "vHiv=0": all(qform(H, v, v) == Z for H in HE), "wHiw=0": all(qform(H, w, w) == Z for H in HE)}
    if not all(facts.values()):                                                  # P2
        raise ArithmeticError("P2: %s" % [k for k, b in facts.items() if not b])
    A = [[G[i][r] for i in range(7)] + [CP[j][r] for j in range(4)] for r in range(14)] + [[ONE] * 7 + [Z] * 4]
    sol = qc.solve(A, [Z] * 14 + [ONE])                                          # P3
    if sol is None:
        raise ArithmeticError("P3: stationarity at the centre is inconsistent")
    l, u = sol[:7], sol[7:]

    def slope(dv, extra):
        Hd = [qc.ZERO] * 14
        for li, H in zip(l, HE):
            Hd = [qc.add(a, qc.mul(li, b)) for a, b in zip(Hd, matvec(H, dv))]
        ce = cvec(extra)
        B = [[G[i][r] for i in range(7)] + [CP[j][r] for j in range(4)] + [ce[r]] for r in range(14)]
        B.append([ONE] * 7 + [Z] * 5)
        x = qc.solve(B, [qc.neg(a) for a in Hd] + [Z])
        if x is None:
            raise ArithmeticError("P3: slope system inconsistent")
        return x[:7], x[7:11], x[11]
    lam1, mu1, mu1a = slope(v, CA)
    lam2, mu2, mu2b = slope(w, CB)
    def comb(coef):
        M = [[Z] * 14 for _ in range(14)]
        for cf, Hi in zip(coef, HE):
            for i in range(14):
                for j in range(14):
                    if Hi[i][j]:
                        M[i][j] = qc.add(M[i][j], qc.smul(Hi[i][j], cf))
        return M
    H, H1, H2 = comb(l), comb(lam1), comb(lam2)

    def mv(M, x):
        return [dot(row, x) for row in M]
    if not (all(a == Z for a in mv(H1, v)) and all(a == Z for a in mv(H2, w))):
        raise ArithmeticError("P3: H1 v or H2 w is not 0")
    gamma = dot(v, mv(H, w))
    if qc.sign(gamma) >= 0:
        raise ArithmeticError("P3: gamma is not negative")
    g = [qc.add(a, b) for a, b in zip(mv(H1, w), mv(H2, v))]
    return dict(P=P, X=X, v=v, w=w, ca=ca, cb=cb, CP=CP, G=G, HE=HE, l=l, u=u, lam1=lam1, mu1=mu1, mu1a=mu1a,
                lam2=lam2, mu2=mu2, mu2b=mu2b, H=H, H1=H1, H2=H2, gamma=gamma, g=g, Cs=Cs, facts=facts, mv=mv)


def weights():
    """The float file indexes ears as kkt.json's sorted list; map each weight to ref.EARS by its sorted triple."""
    fe = [tuple(e) for e in json.load(open(os.path.join(HERE, "kkt.json")))["ears"]]
    mf = dict(zip(fe, FLT["opt"]["m"]))
    m = [F(round(mf[tuple(sorted(t))] * 2 ** 20), 2 ** 20) for t in ref.EARS]
    n = [F(round(a * 2 ** 20), 2 ** 20) for a in FLT["opt"]["n"]]
    return m, n


def Nmat(B, m, n):
    N = [[qc.smul(F(1, 2), B["H"][i][j]) for j in range(14)] for i in range(14)]
    for mi, a in zip(m, B["G"]):
        for i in range(14):
            for j in range(14):
                if a[i] != Z and a[j] != Z:
                    N[i][j] = qc.sub(N[i][j], qc.smul(mi, qc.mul(a[i], a[j])))
    for nj, c in zip(n, B["CP"]):
        for i in range(14):
            if c[i] != Z:
                N[i][i] = qc.sub(N[i][i], qc.smul(nj, qc.mul(c[i], c[i])))
    return N


def gauge(B, x):
    s = qc.div(dot(B["cb"], x), dot(B["cb"], B["v"]))
    t = qc.div(dot(B["ca"], x), dot(B["ca"], B["w"]))
    d = [qc.sub(qc.sub(xk, qc.mul(s, vk)), qc.mul(t, wk)) for xk, vk, wk in zip(x, B["v"], B["w"])]
    return s, t, d


def ears_at(B, x):
    Pm = [(qc.add(B["X"][2 * k], x[2 * k]), qc.add(B["X"][2 * k + 1], x[2 * k + 1])) for k in range(7)]
    return [qc.sub(ref.area(Pm, t), B["Cs"]) for t in ref.EARS]


def F_direct(B, x, m, n):
    s, t, d = gauge(B, x)
    E = ears_at(B, x)
    r = Z
    for i in range(7):
        nu = qc.sub(qc.add(qc.add(B["l"][i], qc.mul(s, B["lam1"][i])), qc.mul(t, B["lam2"][i])),
                    qc.smul(m[i], dot(B["G"][i], d)))
        r = qc.add(r, qc.mul(nu, E[i]))
    for j in range(4):
        cd = dot(B["CP"][j], d)
        sg = qc.sub(qc.add(qc.add(B["u"][j], qc.mul(s, B["mu1"][j])), qc.mul(t, B["mu2"][j])), qc.smul(n[j], cd))
        r = qc.add(r, qc.mul(sg, cd))
    return r


def F_formula(B, x, m, n, N):
    s, t, d = gauge(B, x)
    st = qc.mul(s, t)
    r = dot(d, B["mv"](N, d))
    r = qc.add(r, qc.mul(B["gamma"], st))
    r = qc.add(r, qc.mul(st, dot(B["g"], d)))
    r = qc.add(r, qc.smul(F(1, 2), qc.mul(s, dot(d, B["mv"](B["H1"], d)))))
    r = qc.add(r, qc.smul(F(1, 2), qc.mul(t, dot(d, B["mv"](B["H2"], d)))))
    for mi, a, Hi in zip(m, B["G"], B["HE"]):
        r = qc.sub(r, qc.smul(mi / 2, qc.mul(dot(a, d), qform(Hi, x, x))))
    return r


def lattice():
    for tot in range(4):
        for combo in itertools.combinations_with_replacement(range(14), tot):
            x = [0] * 14
            for k in combo:
                x[k] += 1
            yield [qc.q(a) for a in x]


def qbox(B, rho, drop=()):
    """Q as displacement bounds: [-rho, rho] per coordinate, clipped by each included cube face that X* sits on."""
    lo, hi = [-rho] * 14, [rho] * 14
    for (k, c, wv) in WALLS:
        if (k, c, wv) in drop:
            continue
        if wv == 0:
            lo[2 * k + c] = F(0)
        else:
            hi[2 * k + c] = F(0)
    for k in range(14):                     # a coordinate off the walls must be inside (0, 1) by more than rho
        xl, xh = qc.to_iv(B["X"][k])
        if B["X"][k] not in (Z, ONE) and not (xl - rho > 0 and xh + rho < 1):
            raise ArithmeticError("Q: coordinate %d meets a cube face it does not sit on" % k)
    return lo, hi


def certify(B, rho, m, n, kappa, Mr, emax, drop=()):
    """Returns (ok, margins dict). Every inequality is in rationals."""
    if any(x < 0 for x in m) or any(x < 0 for x in n):    # P7 and P8 need m, n >= 0
        raise ArithmeticError("weights m, n must be >= 0")
    lo, hi = qbox(B, rho, drop)
    xm = [max(abs(a), abs(b)) for a, b in zip(lo, hi)]
    why = []
    for c in B["CP"] + [B["ca"], B["cb"]]:                          # P5 signs, read from Q's bounds
        k = next(i for i in range(14) if c[i] != Z)
        if not ((c[k] == ONE and lo[k] >= 0) or (c[k] != ONE and hi[k] <= 0)):
            why.append("contact sign c.x >= 0 not implied by Q at coordinate %d" % k)
    if why:
        return False, {"why": why}
    vb, wa = lo_of(dot(B["cb"], B["v"])), lo_of(dot(B["ca"], B["w"]))
    S, T = -lo[iB] / vb, hi[iA] / wa
    dk = [F(0) if k in (iA, iB) else xm[k] + S * ab(B["v"][k]) + T * ab(B["w"][k]) for k in range(14)]
    dmax = cert.sqrt_up(sum(a * a for a in dk))
    xmax = cert.sqrt_up(sum(a * a for a in xm))
    an = [norm_up(a) for a in B["G"]]
    h = F(8661, 10000)
    gn = norm_up([B["g"][k] for k in KEEP])
    n1 = cert.sqrt_up(sum(ab(B["H1"][i][j]) ** 2 for i in KEEP for j in KEEP))
    n2 = cert.sqrt_up(sum(ab(B["H2"][i][j]) ** 2 for i in KEEP for j in KEEP))
    Hv = [norm_up(B["mv"]([[qc.q(e) for e in row] for row in Hi], B["v"])) for Hi in B["HE"]]
    Hw = [norm_up(B["mv"]([[qc.q(e) for e in row] for row in Hi], B["w"])) for Hi in B["HE"]]
    vHw = [ab(qform(Hi, B["v"], B["w"])) for Hi in B["HE"]]
    gam = -qc.to_iv(B["gamma"])[1]                                   # |gamma| lower (gamma < 0)
    ST = gam - dmax * (gn + sum(mi * a * q for mi, a, q in zip(m, an, vHw)))
    DG = (kappa - (S * n1 + T * n2) / 2 - sum(mi * a * (S * p + T * q) for mi, a, p, q in zip(m, an, Hv, Hw))
          - dmax * h * sum(mi * a for mi, a in zip(m, an)) / 2)
    nu = [lo_of(B["l"][i]) - ab(B["lam1"][i]) * S - ab(B["lam2"][i]) * T - m[i] * an[i] * dmax for i in range(7)]
    sg = []
    for j, c in enumerate(B["CP"]):
        k = next(i for i in range(14) if c[i] != Z)
        sg.append(lo_of(B["u"][j]) - ab(B["mu1"][j]) * S - ab(B["mu2"][j]) * T - n[j] * xm[k])
    ear = qc.to_iv(B["Cs"])[0] - max(an) * xmax - h * xmax * xmax / 2
    marg = {"S": S, "T": T, "dmax": dmax, "xmax": xmax, "ST": ST, "DG": DG, "nu_min": min(nu), "sg_min": min(sg),
            "ear_pos": ear}
    ok = ST > 0 and DG > 0 and min(nu) > 0 and min(sg) > 0 and ear > 0
    if not ok:
        marg["why"] = [k for k in ("ST", "DG", "nu_min", "sg_min", "ear_pos") if not marg[k] > 0]
    return ok, {k: (float(v) if isinstance(v, F) else v) for k, v in marg.items()}


def kappa_ldl(B, N, kappa):
    ivs = [[cert.rnd(qc.to_iv(N[i][j])) for j in KEEP] for i in KEEP]
    Mr = [[r for r, e in row] for row in ivs]
    emax = max(e for row in ivs for r, e in row)
    A = [[-(Mr[i][j]) - (kappa + 12 * emax) * (i == j) for j in range(12)] for i in range(12)]
    return cert.ldl_pd(A), Mr, emax


def h_check():
    h = F(8661, 10000)
    for t in ref.EARS:
        Hi = ref.hess_area(t)
        H2 = [[sum(Hi[i][k] * Hi[k][j] for k in range(14)) for j in range(14)] for i in range(14)]
        if not cert.ldl_pd([[h * h * (i == j) - H2[i][j] for j in range(14)] for i in range(14)]):
            return False
    return True


def witness(B, cfg, rho, m, n, N, drop=()):
    """cfg: 14 Q(c) coords. Accepted iff in Q, least ear <= C*, and on the branch lines the certificate is tight."""
    x = [qc.sub(a, b) for a, b in zip(cfg, B["X"])]
    lo, hi = qbox(B, rho, drop)
    inQ = all(qc.sign(qc.sub(x[k], qc.q(lo[k]))) >= 0 and qc.sign(qc.sub(qc.q(hi[k]), x[k])) >= 0 for k in range(14))
    if not inQ:
        return {"inQ": False}
    s, t, d = gauge(B, x)
    E = ears_at(B, x)
    least_sign = min(qc.sign(e) for e in E)
    Fd = F_direct(B, x, m, n)
    on_line = all(a == Z for a in d) and qc.mul(s, t) == Z
    tight = on_line and Fd == Z and all(e == Z for e in E)
    return {"inQ": True, "s": qc.to_f(s), "t": qc.to_f(t), "on_line": on_line, "least_ear_sign": least_sign,
            "F_sign": qc.sign(Fd), "accepted": least_sign <= 0 and (tight if on_line else qc.sign(Fd) < 0)}


def main():
    put("c_enclosure", {"check_c": qc.check_c(), "plant_c_refused": not qc.check_c(*qc.plant_c())})
    put("h_bound_8661e-4", h_check())
    B = build()
    put("P1_P2_P3", {"facts": B["facts"], "l": [qc.to_f(a) for a in B["l"]], "u": [qc.to_f(a) for a in B["u"]],
                     "mu1a": qc.to_f(B["mu1a"]), "mu2b": qc.to_f(B["mu2b"]), "gamma": qc.to_f(B["gamma"]),
                     "l_pos": all(qc.sign(a) > 0 for a in B["l"]), "u_pos": all(qc.sign(a) > 0 for a in B["u"])})
    try:
        build(plant="centre")
        put("plant_centre", "DID NOT FAIL")
    except ArithmeticError as e:
        put("plant_centre", "refused as it must: " + str(e))
    m, n = weights()
    N = Nmat(B, m, n)
    nbad, npts = 0, 0
    for x in lattice():
        npts += 1
        if F_direct(B, x, m, n) != F_formula(B, x, m, n, N):
            nbad += 1
    put("P4_identity_lattice", {"points": npts, "mismatches": nbad, "pass": npts == 680 and nbad == 0})
    kf = F(FLT["at_r"]["kappa"]) * F(999, 1000)
    okk, Mr, emax = kappa_ldl(B, N, kf)
    put("P6_kappa", {"kappa": float(kf), "ldl_pd": okk, "emax": float(emax)})
    kappa = kf if okk else F(0)
    best = None
    for mult in (F(4), F(7, 2), F(3), F(2), F(1)):
        ok, mg = certify(B, R0 * mult, m, n, kappa, Mr, emax)
        put("certify_%s_r" % mult, {"ok": ok, **mg})
        if ok and best is None:
            best = mult
    plants = {}
    ok5, mg5 = certify(B, R0 * 5, m, n, kappa, Mr, emax)
    plants["radius_5r"] = "DID NOT FAIL" if ok5 else "refused as it must: %s" % mg5.get("why")
    for face in ((1, 0, 1), (2, 0, 1)):
        okf, mgf = certify(B, R0, m, n, kappa, Mr, emax, drop=(face,))
        plants["drop_face_%s" % (face,)] = "DID NOT FAIL" if okf else "refused as it must: %s" % mgf.get("why")
    put("plants", plants)
    rho = R0 * (best or 1)
    wit = []
    for frac in (F(1), F(1, 2), F(1, 1000)):                         # exact ray points inside Q (sup step = frac rho)
        for name, dirv in (("H", B["v"]), ("V", B["w"])):
            sc = qc.div(qc.q(frac * rho), qc.q(max(ab(a) for a in dirv) * F(1000001, 1000000)))
            cfg = [qc.add(a, qc.mul(sc, b)) for a, b in zip(B["X"], dirv)]
            wit.append({"ray": name, "frac": str(frac), **witness(B, cfg, rho, m, n, N)})
    sc = qc.q(rho / 4 / max(ab(a) for a in B["v"]))
    tc = qc.q(rho / 4 / max(ab(a) for a in B["w"]))
    cfg = [qc.add(qc.add(a, qc.mul(sc, b)), qc.mul(tc, c)) for a, b, c in zip(B["X"], B["v"], B["w"])]
    wit.append({"ray": "mix s,t>0 (strict control)", **witness(B, cfg, rho, m, n, N)})
    if len(sys.argv) > 1:
        for cfg in json.load(open(sys.argv[1])):
            cq = [tuple(F(a) for a in e) for e in cfg]
            wit.append({"ray": "external", **witness(B, cq, rho, m, n, N)})
    put("witnesses", wit)
    allok = (OUTD["items"]["c_enclosure"]["check_c"] and OUTD["items"]["c_enclosure"]["plant_c_refused"]
             and OUTD["items"]["h_bound_8661e-4"] and OUTD["items"]["P1_P2_P3"]["l_pos"]
             and OUTD["items"]["P1_P2_P3"]["u_pos"] and str(OUTD["items"]["plant_centre"]).startswith("refused")
             and OUTD["items"]["P4_identity_lattice"]["pass"] and okk and best is not None
             and all(str(p).startswith("refused") for p in plants.values())
             and all(w.get("accepted") for w in wit if w.get("inQ")))
    put("verdict", {"pass": bool(allok), "certified_radius_over_r": str(best), "certified_radius": float(rho),
                    "r": float(R0)})
    print("TRIAGE")
    sys.exit(0 if allok else 3)


if __name__ == "__main__":
    main()
