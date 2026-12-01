"""The tube certificate.
CLAIM PER CERTIFIED BOX B (bnb's labelled space): every configuration in B has least triangle area <= C* exactly.
PROOF SHAPE, every inequality checked in exact rationals:
  For x in B (mapped to the base frame by a square symmetry and a relabelling), take the exact reference z(s) of
  ref.py with s = s(x) chosen so x3(z(s)) = x3 (gauge), d = x - z(s), so d_x3 = 0. Areas are quadratic, so for the
  7 ears E_i = A_i(x) - C* = a_i(s).d + d'H_i d/2 EXACTLY (A_i(z(s)) = C*, ref E1), and for the 5 contact walls
  c_j.d >= 0 because x lies in the square and z(s) on the wall (ref E2). With lambda(s), mu(s) > 0 on the piece and
  sum l a_i + sum m c_j = 0 (ref E3): if every E_i > 0 then (i) d'H(s)d > 0, H = sum l_i H_i, and (ii) each
  |a_k.d| <= h|d|^2 max(1, (1-l_k)/l_k)/2 and 0 <= c_j.d <= h|d|^2/(2 m_j), h >= ||H_i|| (on the gauge space).
  A Finsler certificate H(s) + kappa I - M P(s) <= 0 on the gauge space (P = sum a a' + sum c c') for all s in the
  piece gives d'Hd <= -kappa|d|^2 + M (h^2 |d|^4 / 4) S, S = sum of the squared factors; so |d|^2 <= rho^2 =
  4 kappa / (M h^2 S) contradicts (i). d = 0 contradicts E_i > 0 directly. Hence some ear <= C* on B.
  Matrix check per piece [sa, sb] (centre sc, half-width w): N(s) = N(sc) + (s-sc) N1 + (s-sc)^2 N2 with
  N2 = -M sum a1 a1' <= 0, so it suffices that -N(sc) - m I is positive definite (exact LDL' on the matrix rounded to
  2^-60, the rounding folded into m) with m >= 13 eps + w ||N1||_F.
CONTROLS THAT CAN FAIL: (1) ref.py's plants (ear-shifted reference; target C* - 1e-12) must raise; (2) the same
piece checked with kappa inflated 10x past the matrix's true margin must FAIL its LDL'. A sampling plant cannot fail
if C* is the true maximum, so none is offered as evidence.
  python -I cert.py CN7_JSON BOXES_NPZ OUT_JSON [--pieces K]"""
import json
import os
import sys
from fractions import Fraction as F

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qc  # noqa: E402
import ref  # noqa: E402

GAUGE = 6                                  # x of p3
KEEP = [k for k in range(14) if k != GAUGE]
GRID = F(1, 2 ** 60)


def _rnd_raw(iv):
    lo, hi = iv
    m = (lo + hi) / 2
    r = F(round(m / GRID)) * GRID
    return r, abs(r - m) + (hi - lo) / 2


RND = _rnd_raw                             # swapped only by the plant in cert2.enclosure_controls


def rnd(iv):
    """(r, e) with [r - e, r + e] containing iv, checked exactly on every call."""
    r, e = RND(iv)
    if not (e >= 0 and r - e <= iv[0] and iv[1] <= r + e):
        raise ArithmeticError("rnd does not round outward")
    return r, e


def ldl_pd(A):
    """True iff the symmetric rational matrix A is positive definite (exact LDL')."""
    n = len(A)
    A = [row[:] for row in A]
    for k in range(n):
        p = A[k][k]
        if p <= 0:
            return False
        for i in range(k + 1, n):
            f = A[i][k] / p
            if f:
                for j in range(k + 1, i + 1):
                    A[i][j] -= f * A[k][j]
                    A[j][i] = A[i][j]
    return True


def _sqrt_up_raw(x):
    r = F(float(x) ** 0.5 * (1 + 1e-9) + 1e-300)
    while r * r < x:
        r *= F(1000001, 1000000)
    return r


SQRT = _sqrt_up_raw                        # swapped only by the plant in cert2.enclosure_controls


def sqrt_up(x):
    """r >= sqrt(x), checked exactly on every call as r >= 0 and r*r >= x."""
    r = SQRT(x)
    if not (r >= 0 and r * r >= x):
        raise ArithmeticError("sqrt_up below the root")
    return r


R = None


def setup(cn):
    global R
    R = ref.build(cn_path=cn)
    Hs = [ref.hess_area(t) for t in ref.EARS]
    hr = F(8661, 10000)                                    # ||H_i|| = sqrt(3)/2 = .86603; checked exactly below
    for H in Hs:
        Hk = [[H[i][j] for j in KEEP] for i in KEEP]
        H2 = [[sum(Hk[i][k] * Hk[k][j] for k in range(13)) for j in range(13)] for i in range(13)]
        if not ldl_pd([[hr * hr * (i == j) - H2[i][j] for j in range(13)] for i in range(13)]):
            raise ArithmeticError("h bound fails")
    R["Hs"], R["h"] = Hs, hr
    cv = [[v for k, v in enumerate(c) if k != GAUGE] for c in R["cvec"]]
    y1 = qc.to_iv(R["y1"])
    R["one_m"] = (1 - y1[1], 1 - y1[0])
    R["X0iv"] = [qc.to_iv(R["P0"][k][0]) for k in range(7)]
    R["Yiv"] = [qc.to_iv(R["P0"][k][1]) for k in range(7)]
    R["beta"] = [qc.to_iv(qc.div(qc.sub(R["P0"][k][1], R["y1"]), qc.sub(qc.ONE, R["y1"]))) for k in range(7)]
    R["Cc"] = [[sum(qc.to_iv(c[i])[0] * qc.to_iv(c[j])[0] for c in cv) for j in range(13)] for i in range(13)]


def lam_mu(s):
    s = F(s)
    lam = [qc.add(a, qc.smul(s, b)) for a, b in zip(R["lam0"], R["lam1"])]
    mu = [qc.add(a, qc.smul(s, b)) for a, b in zip(R["mu0"], R["mu1"])]
    return lam, mu


def mats(sc):
    """Exact Q(c) pieces at s = sc, restricted to the gauge space: H(sc), H1, a(sc), a1."""
    lam, _ = lam_mu(sc)
    H = [[qc.ZERO] * 13 for _ in range(13)]
    H1 = [[qc.ZERO] * 13 for _ in range(13)]
    for l, l1, Hi in zip(lam, R["lam1"], R["Hs"]):
        for a, i in enumerate(KEEP):
            for b, j in enumerate(KEEP):
                if Hi[i][j]:
                    H[a][b] = qc.add(H[a][b], qc.smul(Hi[i][j], l))
                    H1[a][b] = qc.add(H1[a][b], qc.smul(Hi[i][j], l1))
    a_s = [[qc.add(g0[k], qc.smul(F(sc), g1[k])) for k in KEEP] for g0, g1 in zip(R["G0"], R["G1"])]
    a_1 = [[g1[k] for k in KEEP] for g1 in R["G1"]]
    return H, H1, a_s, a_1


def piece(sa, sb, inflate=1):
    """Certify [sa, sb]; returns dict with rho2 (Fraction) or a reason."""
    sc, w = (sa + sb) / 2, (sb - sa) / 2
    for s in (sa, sb):
        lam, mu = lam_mu(s)
        if any(qc.to_iv(v)[0] <= 0 for v in lam + mu):      # strict: a lower bound above 0
            return {"ok": False, "why": "multiplier <= 0 at an end"}
    H, H1, a_s, a_1 = mats(sc)
    Hr = [[rnd(qc.to_iv(H[i][j])) for j in range(13)] for i in range(13)]
    ar = [[rnd(qc.to_iv(v)) for v in a] for a in a_s]
    a1r = [[rnd(qc.to_iv(v)) for v in a] for a in a_1]
    H1r = [[rnd(qc.to_iv(H1[i][j])) for j in range(13)] for i in range(13)]
    Hf = np.array([[float(x[0]) for x in r] for r in Hr])
    Af = np.array([[float(x[0]) for x in r] for r in ar])
    Pf = Af.T @ Af + np.array([[float(x) for x in r] for r in R["Cc"]])
    best = None
    for M in np.geomspace(0.3, 30, 61):
        k = -np.linalg.eigvalsh(Hf - M * Pf).max()
        if k > 0 and (best is None or k / M > best[0]):
            best = (k / M, M, k)
    if best is None:
        return {"ok": False, "why": "no Finsler M"}
    M = F(best[1]).limit_denominator(1000)
    kap = F(0.8 * best[2]).limit_denominator(10 ** 6) * inflate
    # exact P(sc) entries from the rounded a's, and the error budget
    ea = max(e for r in ar for _, e in r)
    amax = max(abs(v) for r in ar for v, _ in r)
    P = [[sum(ar[t][i][0] * ar[t][j][0] for t in range(7)) + R["Cc"][i][j] for j in range(13)] for i in range(13)]
    eH = max(e for r in Hr for _, e in r)
    eps = eH + M * 7 * (2 * amax * ea + ea * ea)                     # per-entry error of N(sc) as built
    N1 = [[H1r[i][j][0] - M * sum(ar[t][i][0] * a1r[t][j][0] + a1r[t][i][0] * ar[t][j][0] for t in range(7))
           for j in range(13)] for i in range(13)]
    e1 = max(e for r in H1r for _, e in r) + M * 7 * 2 * (amax + 1) * max(ea, max(e for r in a1r for _, e in r)) * 2
    n1f = sqrt_up(sum(x * x for r in N1 for x in r)) + 13 * e1
    m = 13 * eps + w * n1f
    A = [[-(Hr[i][j][0] - M * P[i][j] + kap * (i == j)) - m * (i == j) for j in range(13)] for i in range(13)]
    if not ldl_pd(A):
        return {"ok": False, "why": "LDL fails", "M": float(M), "kappa": float(kap), "m": float(m)}
    S = F(0)
    for s in (sa, sb):
        lam, mu = lam_mu(s)
        Ss = F(0)
        for l in lam:
            lo = qc.to_iv(l)[0]
            Ss += max(F(1), (1 - lo) / lo) ** 2
        for u in mu:
            lo = qc.to_iv(u)[0]
            Ss += 1 / (lo * lo)
        S = max(S, Ss)
    rho2 = 4 * kap / (M * R["h"] ** 2 * S)
    return {"ok": True, "rho2": rho2, "M": float(M), "kappa": float(kap), "m": float(m), "S": float(S)}


# square group, as maps on points and their inverses (bnb's labelled space is built from the image)
G = {"id": (lambda x, y: (x, y)), "mx": (lambda x, y: (1 - x, y)), "my": (lambda x, y: (x, 1 - y)),
     "r180": (lambda x, y: (1 - x, 1 - y)), "d": (lambda x, y: (y, x)), "ad": (lambda x, y: (1 - y, 1 - x)),
     "r90": (lambda x, y: (1 - y, x)), "r270": (lambda x, y: (y, 1 - x))}
GINV = {"id": "id", "mx": "mx", "my": "my", "r180": "r180", "d": "d", "ad": "ad", "r90": "r270", "r270": "r90"}


def labellings(Pf):
    """Index sequences idx with labelled q_j = Pf[idx_j]: ccw, start at a lowest point, x_0 <= 1/2 (bnb's space)."""
    n = len(Pf)
    a = sum(Pf[i][0] * Pf[(i + 1) % n][1] - Pf[(i + 1) % n][0] * Pf[i][1] for i in range(n))
    order = list(range(n)) if a > 0 else list(range(n))[::-1]
    m = min(p[1] for p in Pf)
    out = []
    for k in range(n):
        idx = order[k:] + order[:k]
        if Pf[idx[0]][1] <= m + 1e-12 and Pf[idx[0]][0] <= .5 + 1e-12:
            out.append(idx)
    return out


def base_box(lo, hi, g, idx):
    """Labelled box (7x2 lo/hi) -> base-frame box (7x2) under g^{-1} and the labelling idx."""
    gi = G[GINV[g]]
    blo, bhi = [[None, None] for _ in range(7)], [[None, None] for _ in range(7)]
    for j in range(7):
        cs = [gi(F(x), F(y)) for x in (lo[j][0], hi[j][0]) for y in (lo[j][1], hi[j][1])]
        k = idx[j]
        blo[k] = [min(c[0] for c in cs), min(c[1] for c in cs)]
        bhi[k] = [max(c[0] for c in cs), max(c[1] for c in cs)]
    return blo, bhi


def box_R2(blo, bhi):
    """Exact upper bound on sup |d|^2 over the base box, and its s-interval."""
    one_m = R["one_m"]
    x3lo, x3hi = blo[3][0] - ref.X3_0, bhi[3][0] - ref.X3_0
    cand = [x3lo / one_m[0], x3lo / one_m[1], x3hi / one_m[0], x3hi / one_m[1]]
    s_iv = (min(cand), max(cand))
    R2 = F(0)
    for k in range(7):
        X0, Y = R["X0iv"][k], R["Yiv"][k]
        dl, dh = blo[k][1] - Y[1], bhi[k][1] - Y[0]          # y: d = y - Y; sup of d^2 is at an end
        R2 += max(dl * dl, dh * dh)
        if k == 3:
            continue
        beta = R["beta"][k]
        bx = [b * t for b in beta for t in (x3lo, x3hi)]
        dl = blo[k][0] - X0[1] - max(bx)
        dh = bhi[k][0] - X0[0] - min(bx)
        R2 += max(dl * dl, dh * dh)
    return R2, s_iv


def main():
    cn, boxes, out = sys.argv[1:4]
    K = int(sys.argv[sys.argv.index("--pieces") + 1]) if "--pieces" in sys.argv else 240
    res = {"label": "TRIAGE", "claim_per_certified_box": "least triangle area <= C* on the whole box"}
    # control 1: ref plants first
    for p in ("ear", "target"):
        try:
            ref.build(plant=p, cn_path=cn)
            res["plant_" + p] = "DID NOT FAIL"
        except ArithmeticError as e:
            res["plant_" + p] = "fails as it must: " + str(e)
    setup(cn)
    sl, sh = qc.to_iv(R["s_lo"])[1], qc.to_iv(R["s_hi"])[0]
    cuts = [sl + (sh - sl) * F(i, K) for i in range(K + 1)]
    cuts = [F(round(c * 2 ** 40)) / 2 ** 40 for c in cuts]
    cuts[0], cuts[-1] = max(cuts[0], sl), min(cuts[-1], sh)
    pieces = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        r = piece(a, b)
        pieces.append((a, b, r))
    # control 2: inflated kappa on the middle piece must fail
    mid = pieces[K // 2]
    r_inf = piece(mid[0], mid[1], inflate=10)
    res["control_kappa_x10_fails"] = not r_inf["ok"]
    okp = [p for p in pieces if p[2]["ok"]]
    res["pieces"] = K
    res["pieces_certified"] = len(okp)
    res["rho_by_piece"] = [{"s": [float(a), float(b)], "rho": float(r["rho2"]) ** .5 if r["ok"] else None,
                            "why": r.get("why"), "M": r.get("M"), "kappa": r.get("kappa")} for a, b, r in pieces]

    def rho2_on(s_iv):
        if s_iv[0] < cuts[0] or s_iv[1] > cuts[-1]:
            return None
        v = None
        for a, b, r in pieces:
            if b >= s_iv[0] and a <= s_iv[1]:
                if not r["ok"]:
                    return None
                v = r["rho2"] if v is None else min(v, r["rho2"])
        return v
    # real boxes: lp_cert3's live set
    z = np.load(boxes)
    lo, hi = z["lo"], z["hi"]
    zs = R["z"](F(0))
    P0f = [(qc.to_f(a), qc.to_f(b)) for a, b in zs]
    maps = []
    for g, f in G.items():
        Pg = [f(x, y) for x, y in P0f]
        for idx in labellings(Pg):
            maps.append((g, idx))
    rows, cert = [], 0
    for bi in range(len(lo)):
        best = None
        for g, idx in maps:
            blo, bhi = base_box(lo[bi].tolist(), hi[bi].tolist(), g, idx)
            R2, s_iv = box_R2(blo, bhi)
            if best is None or R2 < best[0]:
                best = (R2, s_iv, g)
        R2, s_iv, g = best
        r2 = rho2_on(s_iv)
        ok = r2 is not None and R2 <= r2
        cert += ok
        rows.append((float(R2) ** .5, None if r2 is None else float(r2) ** .5, ok, float(s_iv[0]), float(s_iv[1]), g))
    res["live_boxes"] = len(lo)
    res["live_boxes_certified"] = int(cert)
    Rs = np.array([r[0] for r in rows])
    res["live_R_sup_delta"] = {"min": float(Rs.min()), "median": float(np.median(Rs)), "max": float(Rs.max())}
    res["live_rows_sample"] = rows[:20]
    # synthetic: the widest cube (half-width hw, all 14 coords) centred on z(s) that certifies, along the segment
    syn = []
    for i in range(1, 40):
        s = sl + (sh - sl) * F(i, 40)
        s = F(round(s * 2 ** 40)) / 2 ** 40
        Z = R["z"](s)
        c = [(F(qc.to_f(a)), F(qc.to_f(b))) for a, b in Z]
        best_hw = None
        for e in range(4, 30):
            hw = F(1, 2 ** e) * 3
            blo = [[c[k][0] - hw, c[k][1] - hw] for k in range(7)]
            bhi = [[c[k][0] + hw, c[k][1] + hw] for k in range(7)]
            R2, s_iv = box_R2(blo, bhi)
            r2 = rho2_on(s_iv)
            if r2 is not None and R2 <= r2:
                best_hw = hw
                break
        syn.append({"s": float(s), "widest_cube_width": None if best_hw is None else float(2 * best_hw)})
    res["synthetic_widest_certified_cube_width_by_s"] = syn
    res["interior_plain_search_width_now"] = 2 ** -7
    ok = all(str(res["plant_" + p]).startswith("fails") for p in ("ear", "target")) and res["control_kappa_x10_fails"]
    res["controls_pass"] = bool(ok)
    json.dump(res, open(out, "w", newline="\n"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rho_by_piece", "live_rows_sample")}, default=str)
          + " TRIAGE")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
