# Programs for "Research near a knowledge ceiling in a Ramsey model with rival research capital"

Python 3.11.0 with NumPy and SciPy (see `requirements.txt`). Each program runs from any folder in isolated mode
(`python3 -I code/<name>.py`, or the full path to the program) and writes its printed output to `results/`. No
data are read. The random plans of `plan_tests.py` use a fixed seed (default 1, or the first argument), so every
run gives the same output. Run times are wall times of one run on a desktop computer.

Sections, theorems, propositions and lemmas are those of the paper.

| Program | Time | Output | What it gives |
|---|---|---|---|
| `ceiling.py` | - | - | module imported by the other programs: the ordinary saddle path at fixed knowledge (policy function by integration away from the steady state), the ratio Q(0)/q(0) of equation (8), the index Gamma(K), the cutoff K_c, and the ordinary value |
| `examples.py` | 5 to 7 min | `results/examples.out` | the exact values Gamma(k*) = 3/4, 5/4, 1 of Examples 1-3; Table 1 (Gamma computed from equation (8) and, separately, from a finite difference of the ordinary value in a); the cutoffs 30.942 and 21.188; the decrease of M while positive for K0 = 35 and 50 (Proposition 2(b)), and, for reference, the range of stocks where the stronger condition delta - lambda + (1-alpha)|k'|/k < 0 holds; Table 2 and the purchase stock 23.0132 of Proposition 2(c); the capacity bound H^2 < 10/3 of Proposition 3 |
| `plan_tests.py` | 4 min | `results/plan_tests.out` | checks on explicit feasible plans: the support inequality (Lemma 2) and the first-order bound of Theorem 1 on random plans; convergence of (J - V_o)/h to the weighted mean of M for smooth research pulses (Theorem 1); losses of all plans tried below and at the cutoff and gains of a pulse above it (Theorem 2); postponed research in Example 2 (Proposition 2(c)); losses of all plans tried at the borderline (Proposition 3) |
| `comparative.py` | 20 s | `results/comparative.out` | Table 3: the cutoff K_c for six research productivities and four curvatures of utility |

## Notes

- All results are computed in double precision with SciPy's order-eight Runge-Kutta integrator at relative
  tolerance 1e-11 to 1e-12; they are not certified by interval arithmetic. The two computations of Gamma agree to
  at least nine digits.
- The plan checks evaluate utility by trapezoidal quadrature on a time grid of step 0.001; they test the
  statements on finite sets of plans. The proofs are in the paper.
- Each program was run twice; the outputs were identical.
