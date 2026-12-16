"""Numbers of the three examples of the paper (Section 6).

Run:  python3 -I examples.py        (writes ../results/examples.out)

Example 1: b = 0.0006, Gamma(k*) = 3/4 < 1: cutoff K_c above the rest; research only from K0 > K_c, at date 0.
Example 2: b = 0.001,  Gamma(k*) = 5/4 > 1: cutoff below the rest; from low K0 research waits until k(t) > K_c.
Example 3: b = 0.0008, Gamma(k*) = 1 (borderline) and the capacity test of Proposition 4.
Common: a = 1, rho = 0.04, delta = 0.06, theta = 2, alpha = 1/2, zeta = 1.
Gamma is computed in two ways: from the path integral Q(0)/q(0), and from a central finite difference of the
ordinary value in a (envelope formula dV/da = zeta a^(zeta-1) Q(0)).
"""
import math
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ceiling import Economy  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "examples.out")
BASE = dict(a=1.0, rho=0.04, delta=0.06, theta=2.0, Lcap=0.004)
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def econ(b, a=1.0):
    p = dict(BASE)
    p["a"] = a
    e = Economy(b=b, **p)
    e.build_policy(0.002 * e.kstar, 8 * e.kstar)
    return e


def gamma_fd(e, K, da=1e-5):
    vals = []
    for s in (+1, -1):
        ee = econ(e.b, a=e.a + s * da)
        vals.append(ee.value(K))
    dVda = (vals[0] - vals[1]) / (2 * da)
    q0 = e.c_of_k(K) ** (-e.theta)
    return e.B(e.a) * dVda / (q0 * e.lam(K))


def M_path(e, K0, T, n):
    """M(t) = e^{-rho t} q(t) lambda(t) [Gamma(k(t)) - 1] / B(a) on a grid, plus k(t)."""
    ts = np.linspace(0.0, T, n)
    sol = e.path(K0, T, t_eval=ts)
    ks = sol.y[0]
    Ms = []
    for t, k in zip(ts, ks):
        q = e.c_of_k(k) ** (-e.theta)
        Ms.append(math.exp(-e.rho * t) * q * e.lam(k) * (e.Gamma(k) - 1.0) / e.B(e.a))
    return ts, ks, np.array(Ms)


# exact steady-state numbers ------------------------------------------------------------
a, rho, delta = Fraction(1), Fraction(1, 25), Fraction(3, 50)
r = rho + delta
kstar = (a / (2 * r)) ** 2
out("Common parameters: a=1, rho=0.04, delta=0.06, theta=2, alpha=1/2, zeta=1, B(A)=b*sqrt(A), S(A)=0.004*A^1.5")
out(f"exact: r={r}, k*={kstar}, sqrt(k*)={Fraction(5)}, c*={a*5 - delta*kstar}")
for bq in (Fraction(3, 5000), Fraction(1, 1000), Fraction(1, 1250)):
    g = bq * a * 5 / (rho * r)   # B(a) sqrt(k*)/(rho r) with zeta=1, alpha=1/2
    out(f"exact: b={bq} ({float(bq)}): Gamma(k*) = {g}")
out()

# Example 1 ------------------------------------------------------------------------------
e1 = econ(0.0006)
out("Example 1 (b = 0.0006)")
out(f"  k* = {e1.kstar:.10f}, Gamma(k*) numerical = {e1.Gamma(e1.kstar):.12f}")
out("  K       Gamma(path)       Gamma(value FD)")
for K in (5.0, 10.0, 20.0, 25.0, 30.0, 35.0, 40.0, 60.0):
    out(f"  {K:6.2f}  {e1.Gamma(K):.10f}  {gamma_fd(e1, K):.10f}")
Kc1 = e1.cutoff(e1.kstar * 1.0001, 4 * e1.kstar)
out(f"  cutoff K_c = {Kc1:.8f}   (Gamma by FD at K_c: {gamma_fd(e1, Kc1):.10f})")
out(f"  K_c / k* = {Kc1 / e1.kstar:.6f}")
for K0 in (35.0, 50.0):
    ts, ks, Ms = M_path(e1, K0, 60.0, 601)
    i = int(np.argmax(Ms))
    dec = bool(np.all(np.diff(Ms[Ms > 0]) < 0))
    tpos = ts[Ms > 0].max()
    out(f"  K0={K0}: M(0)={Ms[0]:.6e}, argmax t={ts[i]:.2f}, M decreasing while positive: {dec}, "
        f"last grid date with M>0: {tpos:.1f}")
# date-0 concentration test of Proposition 3(a): sign of delta - lambda + (1-alpha)|k'|/k on [k*, K0]
ks_grid = np.linspace(e1.kstar * 1.000001, 8 * e1.kstar, 4000)
good = [K for K in ks_grid
        if e1.delta - e1.lam(K) + (1 - e1.alpha) * abs(e1.f(K) - e1.c_of_k(K)) / K < 0]
bad = [K for K in ks_grid if K not in good]
out(f"  condition delta - lambda + (1-alpha)|k'|/k < 0 holds on (k*, {min(bad) if bad else ks_grid[-1]:.3f}) of the grid up to 8k*")
out()

# Example 2 ------------------------------------------------------------------------------
e2 = econ(0.001)
out("Example 2 (b = 0.001)")
out(f"  Gamma(k*) numerical = {e2.Gamma(e2.kstar):.12f}")
Kc2 = e2.cutoff(0.01 * e2.kstar, e2.kstar * 0.9999)
out(f"  cutoff K_c = {Kc2:.8f}   (Gamma by FD at K_c: {gamma_fd(e2, Kc2):.10f}), K_c/k* = {Kc2 / e2.kstar:.6f}")
for K0 in (2.0, 5.0, 10.0):
    ts, ks, Ms = M_path(e2, K0, 120.0, 1201)
    i = int(np.argmax(Ms))
    j = int(np.argmax(ks > Kc2))
    out(f"  K0={K0}: Gamma(K0)={e2.Gamma(K0):.6f}, M(0)={Ms[0]:.4e}, first grid date with k(t)>K_c: "
        f"{ts[j]:.2f}, argmax of M on the grid: t={ts[i]:.2f} (k={ks[i]:.4f}), max M={Ms[i]:.6e}")
# purchase stock k_hat: maximizer over k in (K_c, k*) of log G(k) - rho * tau(k), where
# G(k) = q(k) lambda(k) (Gamma(k) - 1) / B(a) and tau(k) = int_{K_c}^k dx / (f(x) - c(x)) is the time to reach k.
from scipy.integrate import quad
from scipy.optimize import minimize_scalar


def logG(e, k):
    q = e.c_of_k(k) ** (-e.theta)
    return math.log(q * e.lam(k) * (e.Gamma(k) - 1.0) / e.B(e.a))


def tau_to(e, k0, k):
    return quad(lambda x: 1.0 / (e.f(x) - e.c_of_k(x)), k0, k, epsabs=1e-12, epsrel=1e-12, limit=200)[0]


res = minimize_scalar(lambda k: -(logG(e2, k) - e2.rho * tau_to(e2, Kc2 * 1.001, k)),
                      bounds=(Kc2 * 1.001, e2.kstar * 0.9999), method="bounded", options={"xatol": 1e-9})
out(f"  purchase stock k_hat (maximizer of M along any path from K0 < k_hat) = {res.x:.6f}")
out()

# Example 3 ------------------------------------------------------------------------------
e3 = econ(0.0008)
out("Example 3 (b = 0.0008, borderline)")
out(f"  Gamma(k*) numerical = {e3.Gamma(e3.kstar):.12f}")
Lq = Fraction(1, 250)
Hmax_sq = rho * a / (3 * Lq)
out(f"  capacity test 3 L H^2 / a < rho holds exactly for H^2 < {Hmax_sq} (H < {math.sqrt(Hmax_sq):.6f})")
out(f"  local test 2 S(a)(1/a + B'(a)/B(a)) = {2 * Lq * (1 + Fraction(1, 2))} < rho = {rho}: "
    f"{2 * Lq * (1 + Fraction(1, 2)) < rho}")
# full condition of Proposition 4 at a few H: 2 (B(H)/B(a)) S(H) (c_X + d_H) < rho B(a) * ... (harmonic form)
for H in (1.2, 1.5, 1.8, 1.82, 1.83):
    lhs = 2 * math.sqrt(H) * 0.004 * H**1.5 * (1.0 + 0.5)   # 2 (B(H)/B(a)) S(H) (1/a + 1/(2a)), a = 1
    out(f"  H={H}: 2 (B(H)/B(a)) S(H) (1/a + d_H) = {lhs:.6f}  < rho: {lhs < 0.04}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
