"""Tests of Theorems 1-2 and Proposition 4 on explicit feasible plans (Section 6 of the paper).

Run:  python3 -I plan_tests.py [seed]      (writes ../results/plan_tests.out; default seed 1)

For a plan (A, R, K, C) that differs from the ordinary path on [0, Tp] and keeps K = k afterwards,
the program computes the utility difference J - V_o by quadrature and compares it with
  (i)  the support bound  int e^{-rho t}[(A/a) Q(t) w - q(t) lambda(t) R] dt   (inequality (8) of the paper),
  (ii) the first-order bound  max(0, sup_t m_h(t)) * int w   (proof of Theorem 1).
Plans: random research schedules w >= 0 (several bumps, some concentrated on short intervals), research capital
R at or above the minimum lab requirement, and random smooth changes of the capital path.
It also checks, for short research pulses, that (J - V_o)/h approaches the average of M over the pulse, and it
checks the sign predictions of Theorem 2 below and above the cutoff and of Proposition 4 at the borderline.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ceiling import Economy  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "plan_tests.out")
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def cumtrapz_rev(y, x):
    """int_t^{x[-1]} y ds at every grid point."""
    seg = 0.5 * (y[1:] + y[:-1]) * np.diff(x)
    c = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    return c


class Reference:
    """Ordinary path from K0 on a fine grid [0, Tp] and a coarse grid [Tp, Tend]."""

    def __init__(self, e, K0, Tp=40.0, Tend=1500.0, nf=40001, nc=14601):
        self.e, self.Tp = e, Tp
        tf = np.linspace(0.0, Tp, nf)
        tc = np.linspace(Tp, Tend, nc)
        sol = e.path(K0, Tend, t_eval=np.concatenate([tf, tc[1:]]))
        k = sol.y[0]
        self.tf, self.kf = tf, k[:nf]
        self.tc, self.kc = tc, k[nf - 1:]
        cpol = np.vectorize(e.c_of_k)
        self.cf, self.cc = cpol(self.kf), cpol(self.kc)
        th = e.theta
        self.qf, self.qc = self.cf ** (-th), self.cc ** (-th)
        self.lf = e.alpha * e.a**e.zeta * self.kf ** (e.alpha - 1)
        # discounted credit: e^{-rho t} Q(t) = int_t^inf e^{-rho s} q k^alpha ds
        gc = np.exp(-e.rho * self.tc) * self.qc * self.kc**e.alpha
        tail_end = math.exp(-e.rho * Tend) * self.qc[-1] * self.kc[-1] ** e.alpha / e.rho
        tailP = trapz(gc, self.tc) + tail_end
        gf = np.exp(-e.rho * self.tf) * self.qf * self.kf**e.alpha
        self.EQf = cumtrapz_rev(gf, self.tf) + tailP   # e^{-rho t} Q(t) on the fine grid
        self.uf = np.array([e.u(c) for c in self.cf])
        self.kdot_f = e.f(self.kf) - self.cf

    def M(self):
        e = self.e
        return self.EQf * e.zeta * e.a ** (e.zeta - 1) - np.exp(-e.rho * self.tf) * self.qf * self.lf / e.B(e.a)

    def evaluate(self, w, waste, phi, dphi, eta=None):
        """Plan on the fine grid: knowledge growth w, R = lab(A,w)*(1+waste), K = k + phi, K' = k' + dphi.
        Returns (J - V_o, support bound, int w, feasible)."""
        e, t = self.e, self.tf
        if eta is None:
            seg = 0.5 * (w[1:] + w[:-1]) * np.diff(t)
            eta = np.concatenate([[0.0], np.cumsum(seg)])
        A = e.a + eta
        if np.any(w >= np.array([e.S(x) for x in A])):
            return None
        R = np.array([e.lab(x, y) for x, y in zip(A, w)]) * (1.0 + waste)
        K = self.kf + phi
        if np.any(K - R <= 0):
            return None
        C = A**e.zeta * (K - R) ** e.alpha - e.delta * K - (self.kdot_f + dphi)
        if np.any(C <= 0):
            return None
        disc = np.exp(-e.rho * t)
        uC = np.array([e.u(c) for c in C])
        dJ = trapz(disc * (uC - self.uf), t)
        # after Tp: K = k, R = 0, A = a + eta_end, C = c + (A^zeta - a^zeta) k^alpha
        Aend = A[-1]
        Ct = self.cc + (Aend**e.zeta - e.a**e.zeta) * self.kc**e.alpha
        dJ += trapz(np.exp(-e.rho * self.tc) * (np.array([e.u(c) for c in Ct]) - np.array([e.u(c) for c in self.cc])), self.tc)
        p = e.zeta / (1 - e.alpha) - 1
        credit = self.EQf * e.zeta * e.a ** (e.zeta - 1) * (A / e.a) ** p * w
        debit = disc * self.qf * self.lf * R
        bound = trapz(credit - debit, t)
        return dJ, bound, eta[-1], True


def bump(t, c, wdt):
    return np.exp(-0.5 * ((t - c) / wdt) ** 2)


def random_plan(ref, rng, h, kscale, Tw):
    t = ref.tf
    nb = rng.integers(1, 4)
    w = np.zeros_like(t)
    for _ in range(nb):
        w += rng.uniform(0.2, 1.0) * bump(t, rng.uniform(0, Tw), 10 ** rng.uniform(-1.5, 0.5))
    w *= rng.uniform(0.05, 1.0) * h / trapz(w, t)
    waste = rng.uniform(0, 0.5) if rng.random() < 0.3 else 0.0
    T = ref.Tp
    phi = np.zeros_like(t)
    dphi = np.zeros_like(t)
    for i in range(1, 4):
        amp = rng.normal() * kscale / i
        phi += amp * np.sin(math.pi * i * t / T)
        dphi += amp * (math.pi * i / T) * np.cos(math.pi * i * t / T)
    # make K - k vanish at T as well as at 0 (sin terms vanish at both ends)
    return w, waste, phi, dphi


def m_h_sup(ref, h):
    e = ref.e
    p = e.zeta / (1 - e.alpha) - 1
    fac = max(1.0, ((e.a + h) / e.a) ** p)
    Bbar = max(e.B(e.a), e.B(e.a + h))
    m = ref.EQf * e.zeta * e.a ** (e.zeta - 1) * fac - np.exp(-e.rho * ref.tf) * ref.qf * ref.lf / Bbar
    return max(0.0, float(m.max()))


def pulse(ref, h, tau, ell):
    t = ref.tf
    return ref.evaluate(pulse_shape(t, h, tau, ell), 0.0, np.zeros_like(t), np.zeros_like(t))


def pulse_shape(t, h, tau, ell):
    """Smooth research pulse on [tau, tau+ell] with total knowledge h: (h/ell)(1 - cos(2 pi (t-tau)/ell))."""
    s = (t - tau) / ell
    return np.where((s >= 0) & (s <= 1), (h / ell) * (1.0 - np.cos(2 * math.pi * s)), 0.0)


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    rng = np.random.default_rng(seed)
    base = dict(a=1.0, rho=0.04, delta=0.06, theta=2.0, Lcap=0.004)

    e1 = Economy(b=0.0006, **base)
    e1.build_policy(0.002 * e1.kstar, 8 * e1.kstar)
    Kc1 = e1.cutoff(e1.kstar * 1.0001, 4 * e1.kstar)
    out(f"Example 1: b=0.0006, k*={e1.kstar:.6f}, K_c={Kc1:.6f}  (seed {seed})")

    # (1) support bound and first-order bound on random plans, K0 = 40 (research valuable)
    ref = Reference(e1, 40.0)
    M = ref.M()
    out(f"  K0=40: M(0)={M[0]:.6e}, max M={M.max():.6e} at t={ref.tf[M.argmax()]:.3f}")
    viol1 = viol2 = n = 0
    worst = -1e9
    for h in (1e-3, 1e-2, 5e-2):
        msup = m_h_sup(ref, h)
        for _ in range(60):
            res = ref.evaluate(*random_plan(ref, rng, h, 1.0, 30.0))
            if res is None:
                continue
            dJ, bnd, mass, _ = res
            n += 1
            viol1 += dJ > bnd + 1e-12
            viol2 += dJ > msup * mass + 1e-12
            worst = max(worst, dJ - bnd)
    out(f"  random plans: {n} feasible; J-V_o > support bound: {viol1}; J-V_o > first-order bound: {viol2}; "
        f"max (J-V_o - support bound) = {worst:.3e}")

    # (2) pulse derivative: (J - V_o)/h -> average of M over the pulse
    for tau, ell in ((0.0, 1.0), (5.0, 1.0), (0.0, 0.1)):
        avgM = trapz(M * pulse_shape(ref.tf, 1.0, tau, ell), ref.tf)   # weighted mean of M over the pulse
        vals = []
        for h in (1e-5, 1e-6, 1e-7):
            res = pulse(ref, h, tau, ell)
            vals.append(float('nan') if res is None else res[0] / h)
        out(f"  pulse tau={tau}, ell={ell}: weighted mean of M = {avgM:.6e}; (J-V_o)/h at h=1e-5,1e-6,1e-7: "
            + ", ".join(f"{v:.6e}" for v in vals))

    # (3) Theorem 2 below and above the cutoff
    for K0 in (0.98 * Kc1, 0.995 * Kc1, Kc1, e1.kstar * 0.6):
        ref = Reference(e1, K0)
        best = -1e9
        n = 0
        for h in (1e-3, 3e-3):
            for _ in range(40):
                res = ref.evaluate(*random_plan(ref, rng, h, 0.5, 30.0))
                if res is None:
                    continue
                n += 1
                best = max(best, res[0])
            for tau in (0.0, 2.0, 10.0):
                res = pulse(ref, h * 1e-2, tau, 0.5)
                if res is None:
                    continue
                n += 1
                best = max(best, res[0])
        out(f"  K0={K0:.4f} (K0/K_c={K0 / Kc1:.4f}): {n} plans with research, max(J - V_o) = {best:.3e} "
            f"({'all lose' if best < 0 else 'SOME GAIN'})")
    for K0 in (1.005 * Kc1, 1.02 * Kc1):
        ref = Reference(e1, K0)
        M = ref.M()
        h = 1e-6
        dJ = pulse(ref, h, 0.0, 0.2)[0]
        out(f"  K0={K0:.4f} (K0/K_c={K0 / Kc1:.4f}): M(0)={M[0]:.4e}; pulse at t=0, h=1e-6: J - V_o = {dJ:.4e} "
            f"({'gain' if dJ > 0 else 'loss'})")

    # (4) Example 2: delayed research from a low stock
    e2 = Economy(b=0.001, **base)
    e2.build_policy(0.002 * e2.kstar, 8 * e2.kstar)
    Kc2 = e2.cutoff(0.01 * e2.kstar, e2.kstar * 0.9999)
    ref = Reference(e2, 5.0, Tp=100.0, nf=100001)
    M = ref.M()
    i = int(M.argmax())
    h = 1e-6
    early = pulse(ref, h, 0.0, 0.5)[0]
    late = pulse(ref, h, ref.tf[i], 0.5)[0]
    out(f"Example 2: b=0.001, K_c={Kc2:.6f}; K0=5: M(0)={M[0]:.4e}, argmax M at t={ref.tf[i]:.3f} "
        f"(k={ref.kf[i]:.4f}); pulse at 0: J-V_o={early:.4e}; pulse at argmax: J-V_o={late:.4e}")

    # (5) Example 3: borderline, capacity test, caps up to H = 1.8, K0 at or below k*
    e3 = Economy(b=0.0008, **base)
    e3.build_policy(0.002 * e3.kstar, 8 * e3.kstar)
    for K0 in (10.0, 20.0, 25.0):
        ref = Reference(e3, K0)
        best = -1e9
        n = 0
        for h in (1e-3, 1e-2, 0.05, 0.1):
            for _ in range(40):
                res = ref.evaluate(*random_plan(ref, rng, h, 0.5, 38.0))
                if res is None:
                    continue
                n += 1
                best = max(best, res[0])
        out(f"Example 3: K0={K0}: {n} feasible plans with research and caps up to 1.1, max(J - V_o) = {best:.3e} "
            f"({'all lose' if best < 0 else 'SOME GAIN'})")
    ref = Reference(e3, 26.0)
    dJ = pulse(ref, 1e-6, 0.0, 0.2)[0]
    out(f"Example 3: K0=26 > k*: pulse at t=0, h=1e-6: J - V_o = {dJ:.4e} ({'gain' if dJ > 0 else 'loss'})")

    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
