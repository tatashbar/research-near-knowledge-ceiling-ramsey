"""Ordinary Ramsey path at fixed knowledge and the research margin near a knowledge ceiling.

Model (see the paper, Section 2):
    output      Y = A**zeta * (K - R)**alpha
    capital     K' = Y - delta*K - C
    knowledge   A' = F(A, R) = B(A) R / (1 + B(A) R / S(A)),  B(A) = b*sqrt(A),  S(A) = Lcap*A**1.5
    utility     u(C) = C**(1-theta)/(1-theta), discount rho.

The ordinary (no-research) path at fixed knowledge a from capital K0 is the Ramsey saddle path.
This module computes its policy function c(k), its time path, the prices q = c**(-theta),
lambda = alpha*a**zeta*k**(alpha-1), the ratio Q(0)/q(0) and the stock index Gamma(K).
Standard library, numpy and scipy only.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


class Economy:
    def __init__(self, a, rho, delta, theta, b, Lcap=None, alpha=0.5, zeta=1.0):
        self.a, self.rho, self.delta, self.theta = a, rho, delta, theta
        self.b, self.Lcap, self.alpha, self.zeta = b, Lcap, alpha, zeta
        self.r = rho + delta
        al = alpha
        self.kstar = (al * a**zeta / self.r) ** (1.0 / (1.0 - al))
        self.cstar = a**zeta * self.kstar**al - delta * self.kstar
        self._policy = None

    # primitives -----------------------------------------------------------
    def B(self, A):
        return self.b * math.sqrt(A)

    def S(self, A):
        return self.Lcap * A**1.5

    def F(self, A, R):
        BR = self.B(A) * R
        return BR / (1.0 + BR / self.S(A))

    def lab(self, A, w):
        """Smallest research capital that produces knowledge growth w at knowledge A."""
        return w / (self.B(A) * (1.0 - w / self.S(A)))

    def f(self, k):
        return self.a**self.zeta * k**self.alpha - self.delta * k

    def lam(self, k):
        return self.alpha * self.a**self.zeta * k ** (self.alpha - 1.0)

    def u(self, c):
        th = self.theta
        return math.log(c) if th == 1 else c ** (1.0 - th) / (1.0 - th)

    # steady state numbers ---------------------------------------------------
    def gamma_star(self):
        """Gamma at the ordinary rest: B(a) zeta a^(zeta-1) k*^alpha / (rho r)."""
        return self.B(self.a) * self.zeta * self.a ** (self.zeta - 1) * self.kstar**self.alpha / (self.rho * self.r)

    # policy function ---------------------------------------------------------
    def _stable_slope(self):
        ks, cs, th, al = self.kstar, self.cstar, self.theta, self.alpha
        j11 = self.lam(ks) - self.delta          # = rho
        j21 = cs * al * (al - 1.0) * self.a**self.zeta * ks ** (al - 2.0) / th
        # characteristic polynomial mu^2 - j11 mu - j21*(-1)... J = [[j11,-1],[j21,0]]
        tr, det = j11, j21  # det = j11*0 - (-1)*j21 = j21 (negative)
        mu = 0.5 * (tr - math.sqrt(tr * tr - 4.0 * det))
        return j11 - mu, mu  # dc/dk along the stable eigenvector, stable eigenvalue

    def _dcdk(self, k, c):
        num = c * (self.lam(k) - self.r) / self.theta
        den = self.f(k) - c
        return num / den

    def build_policy(self, kmin, kmax, eps_rel=1e-7, rtol=1e-12, atol=1e-14):
        """Policy c(k) on [kmin, kmax], integrated away from the rest on both sides."""
        s, _ = self._stable_slope()
        ks, cs = self.kstar, self.cstar
        eps = eps_rel * ks
        pieces = []
        for sign, kend in ((-1, kmin), (+1, kmax)):
            k0 = ks + sign * eps
            c0 = cs + s * sign * eps
            sol = solve_ivp(lambda k, y: [self._dcdk(k, y[0])], (k0, kend), [c0],
                            method="DOP853", rtol=rtol, atol=atol, dense_output=True)
            if not sol.success:
                raise RuntimeError(sol.message)
            pieces.append((min(k0, kend), max(k0, kend), sol.sol))
        lo, hi = pieces
        def pol(k):
            if k <= ks - eps:
                return float(lo[2](k)[0])
            if k >= ks + eps:
                return float(hi[2](k)[0])
            return cs + s * (k - ks)
        self._policy = pol
        self._prange = (kmin, kmax)
        return pol

    def c_of_k(self, k):
        return self._policy(k)

    # time path from K0 -------------------------------------------------------
    def path(self, K0, T, t_eval=None, rtol=1e-11, atol=1e-13):
        """Ordinary path from K0: returns t, k, c, Lambda = int lambda, I = int e^{delta u - Lambda} k^alpha."""
        ks = self.kstar
        def rhs(t, y):
            k, Lam, I = y
            kk = k if abs(k - ks) > 1e-300 else ks
            return [self.f(kk) - self.c_of_k(kk), self.lam(kk),
                    math.exp(self.delta * t - Lam) * kk**self.alpha]
        sol = solve_ivp(rhs, (0.0, T), [K0, 0.0, 0.0], method="DOP853", rtol=rtol, atol=atol,
                        t_eval=t_eval, dense_output=t_eval is None)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol

    def ratio_Q_over_q(self, K0, T=None):
        """Q(0)/q(0) = int_0^inf e^{delta u - int_0^u lambda} k(u)^alpha du, with an analytic tail."""
        if T is None:
            T = 70.0 / self.rho
        sol = self.path(K0, T, t_eval=[T])
        k, Lam, I = sol.y[:, -1]
        # tail: beyond T the path is within a tiny distance of rest, lambda ~ r
        tail = math.exp(self.delta * T - Lam) * k**self.alpha / self.rho
        return I + tail

    def Gamma(self, K0):
        ratio = self.ratio_Q_over_q(K0)
        return self.B(self.a) * self.zeta * self.a ** (self.zeta - 1) * ratio / self.lam(K0)

    def cutoff(self, lo, hi):
        return brentq(lambda K: self.Gamma(K) - 1.0, lo, hi, xtol=1e-12, rtol=1e-13)

    # value at fixed knowledge (used for the finite-difference check) -------------------
    def value(self, K0, T=None):
        if T is None:
            T = 70.0 / self.rho
        def rhs(t, y):
            k = y[0]
            c = self.c_of_k(k)
            return [self.f(k) - c, math.exp(-self.rho * t) * self.u(c)]
        sol = solve_ivp(rhs, (0.0, T), [K0, 0.0], method="DOP853", rtol=1e-12, atol=1e-14,
                        t_eval=[T])
        k, V = sol.y[:, -1]
        return V + math.exp(-self.rho * T) * self.u(self.c_of_k(k)) / self.rho
