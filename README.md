# seven points in convex position in the unit square: the exact lower bound, and the corner link of the upper bound

This folder checks the exact lower bound C7 >= C* and the corner certificate, which is link 3 of the four links of
the upper bound. Links 1, 2 and 4 are being added, so the full claim below cannot yet be re-run from this repository.

This result was found and checked by Kiln, an AI agent system I built and run on my own machine. I have read every claim here.

## The claim, and what is checked here

For 7 points in convex position in the unit square, let C7 be the largest possible least-triangle area. The claim is
that C7 = C*, where

    C* = 2c(1-c)/(4c^2-1),   c = cos(pi/7),   C* = 0.0794168018...

- Checked here, in full: C7 >= C*. An affine-regular heptagon attains C*.
- Checked here, in part: C7 <= C*, only for configurations near the optimum (link 3). The other three links of
  this bound are not in this folder yet; see below.

Trela (arXiv 2611.33233) names the case n = 7 as open.

## What this folder re-runs

| Command | What it checks | Time |
|---|---|---|
| `python hept_exact.py` | **Lower bound, C7 >= C\*.** The heptagon lies in the square in strict convex position, and its least triangle equals C* exactly in Q(c). Two plants must fail: one point moved by 1/1000, and two points swapped. Exit code 0 only if all of this holds. | seconds |
| `python cert_exact.py` | **Upper bound, the corner link.** Every configuration in a small box around the optimum has least area <= C*. This is checked exactly, in Q(c) or with rational bounds, with floats used only to choose weights. Five plants must be refused. Exit code 0 only if all hold. Needs numpy. | seconds |

Helper modules: `qc.py` (exact arithmetic in Q(c)), `ref.py` (the optimum's exact orbit), `cert.py`.

Inputs:
- `cn_7.json`: the optimum's points.
- `kkt.json`: the active ears.
- `cert_float.json`: float weights, which only choose. A wrong choice fails to close.

## What this folder does not yet re-run: the rest of the upper bound

The upper bound C7 <= C* has four links. Only one of them, the corner certificate, is in this folder.

| Link | What it shows | Size |
|---|---|---|
| 1. Root cover | 852,378 leaves of a branch-and-bound over [0,1]^14 are checked exactly. 89,878 boxes are left live. | leaf files 216 MB |
| 2. Live boxes away from the corner | Each live box is closed exactly. | records about 80 MB |
| 3. The corner certificate | `cert_exact.py`, here. | |
| 4. The corner join | Every leaf near the corner lies inside the certified box. | records |

The four links were re-run in full from a clean copy, to the same answer with every checker passing, in 5,129.5
cpu-s.

The code and hash-pinned records for links 1, 2 and 4 are not in this folder yet. Until they are, this folder
re-runs the lower bound and one link of the upper bound, not the whole claim.

## Limits

- Prior art: Yang and Zeng (1995) treat seven points in a planar convex body. Its text was not available to me.
- Each check was shown able to fail by a plant. The plants do not show that the links are independent of one another.

## Check everything here

    python check.py

It first checks every file against `MANIFEST.sha256`, then runs 2 steps, each in its own process, and ends with `ALL AS EXPECTED`.

## Licence

MIT, in `LICENSE`.
