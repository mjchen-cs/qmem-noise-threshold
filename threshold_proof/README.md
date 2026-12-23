# Computer-assisted part of the threshold theorems (common measurements, m = 3; Conjecture 1 for the five-qubit code)

This directory reproduces every computer-assisted step of the theorem in the proof draft (proof_draft.tex, Section
"Threshold theorem for the bit-flip code") and the certified non-multiplicativity example.

**Theorem.** For the three-qubit bit-flip repetition-code memory under any i.i.d. Pauli channel inside the threshold
ball (lambda_x^2 + lambda_y^2 + lambda_z^2 <= 1), any probe parameter r in [0,1], any Schmidt axis aligned with x, y
or z, and any number n of memories, K_c(n) <= 1.
The proof shows that one of two multiplicative per-site bounds is <= 1: the relaxed code bound U for r in [0.8,1]
(Inequality 2) and the Petz value for r in [0,0.8] (Inequality 1).

## Setup and run

```
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python run_all.py --procs 4                           # about 10 to 20 minutes on a laptop
```
`run_all.py` runs all modules in order, writes one JSON audit per module to `audit/`, the console log to
`audit/run_log.txt`, and the summary table to `AUDIT.md`. Exit code 0 means every proof module PASSED and both
negative controls failed as they should. `--skip-controls` omits the controls.
For a cross-machine check, run on a second machine (other OS or CPU) and compare the AUDIT.md tables: statuses must
agree; box counts are deterministic for a fixed python-flint version (bisection order and closure rules do not depend
on timing or on the number of processes).

## What each module proves

| module | statement (proof_draft.tex) | method |
|---|---|---|
| xcorner_sym.py | symbolic x-corner data (writes xcorner_sym.pkl; run_all checks it is identical to the shipped file) | SymPy |
| sympy_crosscheck.py | 35 exact identities: class formulas of the m=3 code from brute-force enumeration of all 64 Pauli errors; block parameters q_b, u_b, c'^2 built from the probe state; identities (id1), (id2), (K2); theta lemma; Petz block value; Delta F formula; Lemma A polynomials and the sign of their denominators; corner limits | SymPy |
| ia_lemma.py | Lemma A: u <= 2 on Omega' x [0.8,1] (two cases) | mpmath intervals, 80 bit, quadtree |
| xcorner_lemma.py 0.05 | Inequality 2, x corner (u <= 0.05, a+b <= 0.1), axis x | Arb |
| zcorner_lemma.py 0.25 | Inequality 2, z corner (s >= 0.75), axis z | Arb |
| verify_ineq2.py AX | Inequality 2 on the rest of the domain, axis AX = 0,1,2 (x,y,z) | Arb, depth-first |
| ineq1_r0_proof.py | Proposition (r = 0): F(0) >= 0 on the ball, every algebraic step checked | SymPy |
| ineq1_corner_lemmas.py | Inequality 1 on both corner regions (s <= 0.6 and alpha+beta >= 0.8; s >= 0.75), all three axes | Arb |
| verify_ineq1.py AX | Inequality 1 on the rest of the domain, axis AX | Arb, depth-first |
| verify_ineq*.py 1 --control | negative controls: the same code with a false target must leave boxes uncertified | Arb |
| certify_povm.py | K_c(4) > K_c(1)^4 for an explicit qubit-block instance (exact POVM, Gershgorin bound) | Arb |
| q513_classes.py, q513_sym513.py, q513_blowup513.py | exact syndrome classes of the [[5,1,3]] code; corner coordinates; weighted blow-up of F(0) at the dephasing corners | SymPy |
| q513_sym_check513.py | the cyclic X->Y->Z and Klein symmetries map the multiset of class polynomials onto itself (exact) | SymPy |
| q513_kcode_corner.py 0.02 0.3 | [[5,1,3]], r = 0: K_code <= 1 near the dephasing corners (two blow-up charts and the interior piece) | Arb |
| q513_kcode513.py 0.02 main | [[5,1,3]], r = 0: K_code <= 1 on the rest of the ball | Arb |

Helpers: `audit.py` (bookkeeping, exact coverage check, generic bisection), `block_letters.py` (qubit block of the
aligned probe), `ineq1_corners.py`, `ineq1_corners_cross.py` (corner criteria used by ineq1_corner_lemmas.py),
`data/ens_n4.npy` (the ensemble that defines the POVM of certify_povm.py; any vectors would do, since the script
certifies the POVM property itself).

## Audit fields

Every bisection run starts from one root box and every box ends as exactly one leaf: certified by a named closure
rule, discarded (outside the threshold ball or the tetrahedron, or outside the region of the lemma), or uncertified
(depth limit). `coverage_exact` checks with integer arithmetic that the leaf volumes 2^-depth sum to the root volume,
so no part of the root box is skipped, including the discarded parts. `min_margin` is, per closure rule, the smallest
certified lower bound of the deciding quantity (for example the Arb lower bound of F on a leaf). PASSED requires exact
coverage and zero uncertified leaves.

Root boxes and domains:
- Main runs: (alpha, beta, s) in [0,1] x [0,1/2] x [1/2,1] (symmetry-reduced, see the proof draft, "Symmetry
  coverage"), r in [0.8,1] (Inequality 2) or [0,0.8] (Inequality 1). Points with s < alpha, 1-s < beta or
  alpha^2 + beta^2 > 2s(1-s) are outside the domain and discarded. The corner regions are closed by the lemma modules.
- x corner: (sigma, mu, tau, r) with a+b = sigma^2, a = sigma^2 tau, u = sigma mu; the ball forces
  mu <= (sigma + sqrt(sigma^2+4))/4, which the root box contains.
- z corner: (phi, rho, kap, r) with f = phi^2, alpha = phi rho (rho <= sqrt 2 on the ball), beta = phi^2 kap (kap <= 1).

## Rounding

Arb (python-flint 0.9.0) ball arithmetic with 53-bit midpoints and rigorous radii; every float box endpoint enters as
a ball padded by 1e-14 (1 + |endpoint|), and Arb results converted to floats are padded outward. Rational polynomial
coefficients enter as exact quotients. mpmath interval arithmetic (ia_lemma.py) uses outward rounding at 80 bits.
