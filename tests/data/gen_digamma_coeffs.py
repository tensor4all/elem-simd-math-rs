#!/usr/bin/env python3
"""Generate the polynomial coefficients of the digamma kernel (src/digamma.rs).

Usage: python3 gen_digamma_coeffs.py      (needs mpmath; run with 1.4.1)

Prints the Rust constants that src/digamma.rs contains, each preceded by the largest error of
the approximation *in the result* (as log2 of an absolute error), measured on a 400-point grid.
The polynomials interpolate at Chebyshev nodes, which is within a small factor of minimax. The
leading terms that need more than 53 bits are exact expansion coefficients split into two f64.
Nothing here comes from another library.
"""

from mpmath import atanh, cos, cot, log, lu_solve, matrix, mp, mpf, pi, psi, sqrt, zeta

mp.dps = 80


def fit(f, b, n):
    """Coefficients (ascending) of the degree-n interpolant of f at Chebyshev nodes of [0, b]."""
    xs = [b / 2 + b / 2 * cos(pi * (2 * i + 1) / (2 * (n + 1))) for i in range(n + 1)]
    a, rhs = matrix(n + 1, n + 1), matrix(n + 1, 1)
    for i, x in enumerate(xs):
        rhs[i] = f(x)
        for j in range(n + 1):
            a[i, j] = (x / b) ** j
    c = lu_solve(a, rhs)
    return [float(c[j] / b**j) for j in range(n + 1)]


def horner(c, x):
    r = mpf(0)
    for k in reversed(c):
        r = r * x + k
    return r


def emit(name, doc, f, weight, b, n):
    c = fit(f, b, n)
    grid = [b * i / 400 for i in range(1, 401)]
    worst = max(abs((horner(c, x) - f(x)) * weight(x)) for x in grid)
    print(f"/// {doc}")
    print(f"/// Approximation error in the result: 2^{float(log(worst, 2)):.1f}.")
    print(f"pub(crate) const {name}: [f64; {n + 1}] = [")
    for k in reversed(c):
        print(f"    {k!r},")
    print("];")


def emit_dd(name, doc, v):
    hi = float(v)
    print(f"/// {doc}\npub(crate) const {name}: (f64, f64) = ({hi!r}, {float(v - hi)!r});")


# ln m = 2 s + s^3 (2/3 + w P(w)), w = s^2, s = (m - 1) / (m + 1), m in [sqrt(1/2), sqrt(2)].
s_max = (sqrt(2) - 1) / (sqrt(2) + 1)


def log_rest(w):
    s = sqrt(w)
    return ((2 * atanh(s) / s - 2) / w - mpf(2) / 3) / w


emit_dd("LOG_C0", "`2/3`.", mpf(2) / 3)
emit("LOG_P", "`P` in `ln m = 2 s + s^3 (2/3 + w P(w))`, highest degree first.",
     log_rest, lambda w: w**2 * sqrt(w), s_max**2, 7)

# psi(z + 1/2) = ln z + t (1/24 + t A(t)), t = 1 / z^2, z >= 7.5.


def tail_rest(t):
    z = 1 / sqrt(t)
    return ((psi(0, z + mpf(1) / 2) - log(z)) / t - mpf(1) / 24) / t


emit_dd("TAIL_C0", "`1/24`.", mpf(1) / 24)
emit("TAIL_P", "`A` in `psi(z + 1/2) = ln z + t (1/24 + t A(t))`, `t = 1/z^2`, highest degree first.",
     tail_rest, lambda t: t**2, 1 / mpf("7.5") ** 2, 8)

# pi cot(pi r) = 1/r + 2r/(r^2 - 1) + r H(p), p = r^2, H(p) = -2 sum_k (zeta(2k + 2) - 1) p^k.
h = [-2 * (zeta(2 * k + 2) - 1) for k in range(3)]


def cot_rest(p):
    r = sqrt(p)
    return ((pi * cot(pi * r) - 1 / r - 2 * r / (p - 1)) / r - h[0] - h[1] * p - h[2] * p**2) / p**3


for k in range(3):
    emit_dd(f"COT_C{k}", f"`-2 (zeta({2 * k + 2}) - 1)`.", h[k])
emit("COT_P", "Tail of `H` after `COT_C2 p^2`, highest degree first.",
     cot_rest, lambda p: p**3 * sqrt(p), mpf(1) / 4, 9)
