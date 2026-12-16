"""Cutoff stock K_c for several research productivities b and curvatures theta (Table 3 of the paper).

Run:  python3 -I comparative.py        (writes ../results/comparative.out)

Common: a = 1, rho = 0.04, delta = 0.06, alpha = 1/2, zeta = 1, B(A) = b*sqrt(A); k* = 25.
Gamma(k*) = 1250 b does not depend on theta; K_c does.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ceiling import Economy  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "comparative.out")
lines = []
bs = (0.0004, 0.0006, 0.0007, 0.0009, 0.001, 0.0012)
thetas = (0.5, 1.0, 2.0, 4.0)
lines.append("K_c by research productivity b (rows) and curvature theta (columns); k* = 25")
lines.append("b        Gamma(k*)  " + "  ".join(f"theta={t:<5}" for t in thetas))
for b in bs:
    row = []
    for th in thetas:
        e = Economy(a=1.0, rho=0.04, delta=0.06, theta=th, b=b, Lcap=0.004)
        e.build_policy(0.0005 * e.kstar, 40 * e.kstar)
        g = e.gamma_star()
        if g < 1:
            Kc = e.cutoff(e.kstar * 1.000001, 39 * e.kstar)
        else:
            Kc = e.cutoff(0.001 * e.kstar, e.kstar * 0.999999)
        row.append(Kc)
    lines.append(f"{b:<8} {g:<10.4f} " + "  ".join(f"{x:<11.4f}" for x in row))
print("\n".join(lines))
with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
