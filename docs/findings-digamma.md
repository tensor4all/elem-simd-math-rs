# Open finding: `digamma` needs a design decision before it can ship

Recorded 2026-12-02. Status: **open — not shipped**. Raised by `tensor4all/elem-simd-math-rs#17`,
which asked for `digamma`, `i0e`, `i1e` and `xlogy`; the last three are in the same change as this
file, `digamma` is not. Tracked in `tensor4all/elem-simd-math-rs#18`.

## Why it is held back

The issue asks for a port of xsf's `cephes/psi.h` with "a ULP bound against MPFR (`mpfr_digamma`)
... including near the poles at non-positive integers and near the positive root (x ≈ 1.4616)".
That algorithm (reflection for `x < 0`, recurrence into `[1, 2]`, a Boost rational approximation
on `[1, 2]`, and the asymptotic series for large `x`) has a ULP bound on the positive axis and
**no ULP bound on the negative axis**, for two separate reasons:

1. **Zeros.** `ψ(x)` has a zero in every interval `(-k-1, -k)`, and the reflection
   `ψ(x) = ψ(1-x) - π / tan(π x)` is a difference of two terms of size `ln|x|` that cancel at the
   zero. The absolute error is a few `2^-53` times that size; the relative error is that divided
   by `|ψ|`, which goes to zero.
2. **Poles at negative integers, from above.** xsf reduces with `modf`, so for `x = -k + d` the
   argument it hands to `tan` is `π · (d - 1)`, rounded near `π` with absolute error `~2^-52`,
   while the quantity that matters is the distance `π d` to the pole of `tan`. The relative error
   of the result is therefore `~2^-52 / d`: 878 ULP at `d = 1e-3` and 8·10^8 ULP at `d = 1e-9`
   (table below). From below (`x = -k - d`) the same reduction is fine. This one is **not**
   intrinsic: reducing about the nearest integer (`r = x - round(x)`) removes it, at the price of
   no longer being a transcription of xsf.

The family's rule is that a function is asserted to a ULP bound, so shipping this algorithm would
mean asserting a bound that is false, or one that is not a ULP bound.

## Measurements

The algorithm to be ported is exactly what SciPy 1.18.1 runs for `scipy.special.psi` (xsf is
SciPy's special-function library), so the measurements below are of that code against mpmath
`digamma` at 80 digits, 4000 uniform or log-uniform samples per row. They are **not** measurements
of a kernel in this crate; no `digamma` kernel was written, because a kernel that cannot be
asserted is not worth the review.

| x range | max ULP | p99 | median | worst x |
|---|---|---|---|---|
| (1e-8, 1) log | 2.26 | 0.94 | 0.30 | 0.8358706985466592 |
| [1, 1.3] | 1.58 | 1.30 | 0.38 | 1.0735402520998973 |
| [1.3, 1.6] (positive root 1.4616) | 2.39 | 1.41 | 0.35 | 1.5885766390499492 |
| [1.6, 2] | 1.93 | 1.44 | 0.41 | 1.7264391427980188 |
| [2, 10] | 2.22 | 1.47 | 0.38 | 7.231546601959496 |
| [10, 1e3] log | 1.27 | 0.92 | 0.30 | 10.00695992168618 |
| [1e3, 1e17] log | 0.98 | 0.82 | 0.21 | 139563.18622372713 |
| [-1e-3, -1e-8] (near the pole at 0) | 2.13 | 1.49 | 0.40 | -3.9771331738634265e-08 |
| [-0.45, -0.001] | 9.34 | 6.15 | 0.88 | -0.2460947267766058 |
| [-0.6, -0.45] (root -0.5041) | 7.43 | 5.10 | 1.92 | -0.45251217225386153 |
| [-2, -0.6] (root -1.5735) | 1082.75 | 77.40 | 1.59 | -1.573699154209252 |
| [-10, -2] (roots -2.61 … -9.65) | 1678.84 | 64.20 | 1.04 | -8.999770125148803 |
| [-1000, -10] (a root in every unit interval) | 7198.09 | 106.17 | 0.64 | -195.8290977468855 |

Error against distance `d` from the root at -1.5734984…: 2.0 ULP at `d = 0.1`, 26 at `1e-2`,
47 at `1e-3`, 302 at `1e-4`, 3.0e5 at `1e-6`, 2.6e7 at `1e-8`, 6.3e8 at `1e-10`.

Approaching negative-integer poles (worst of 300 samples at `x = -k + d·u`, `u` in `[1, 1.5)`, and
at `x = -k - d·u`):

| pole | `d` | ULP from above | ULP from below |
|---|---|---|---|
| -1 | 1e-1 | 8.87 | |
| -1 | 1e-3 | 878 | 2.01 |
| -1 | 1e-6 | 9.3e5 | 1.99 |
| -1 | 1e-9 | 8.2e8 | 1.05 |
| -3 | 1e-3 | 864 | 2.35 |
| -3 | 1e-6 | 8.5e5 | 2.97 |
| -3 | 1e-9 | 8.2e8 | 1.44 |
| -716 | 1e-3 | 942 | 1.92 |
| -716 | 1e-6 | 7.9e5 | 1.90 |
| -716 | 1e-9 | 8.6e8 | 1.49 |

So the positive axis, the pole at 0 and the positive root are fine (the Boost split of the root
into three doubles does its job: 2.39 ULP on `[1.3, 1.6]`), the negative-integer poles are fine
from below and not from above, and the negative zeros are not fine.

Special values of the xsf algorithm, for whoever picks this up: `ψ(+0) = -inf`, `ψ(-0) = +inf`,
`ψ(negative integer) = NaN`, `ψ(+inf) = +inf`, `ψ(-inf) = NaN`, `ψ(NaN) = NaN`.

## Options (a decision for the maintainers, not for the porting agent)

1. **Ship the xsf algorithm as is, with a stated accuracy that is not a ULP bound for `x < 0`.**
   This is what SciPy delivers (measured above); PyTorch and JAX were not measured. It cannot be stated as a fixed absolute bound
   either: near an upper pole the error scales with `1/d` (cause 2 above), so the statement would
   be "relative to the size of the reflection terms, with an unbounded constant near negative
   integers from above". Cheap, vectorizes directly, and is exactly the situation the family's
   rule is meant to keep out.
2. **Fix cause 2 by reducing about the nearest integer, keep the cancellation at the zeros as
   documented behaviour.** Small deviation from xsf. Restores a ULP bound at every pole and for
   `x >= 0`; the `x < 0` bound then holds away from the zeros (the data above: single digits of
   ULP for `x > -0.6`, but already ~10^2 at p99 on `[-2, -0.6]`, so "away from" would have to be
   measured and stated as a distance).
3. **A different algorithm for `x < 0`** accurate at the zeros too: evaluate the reflection with
   `tan(π r)` and `ψ(1-x)` in double-double (the crate already has `doubled`), or expand about each
   zero. A new algorithm rather than a port, with its own accuracy proof; the zeros are infinite in
   number, so expanding about each needs a cut-off plus a double-double fallback anyway.
4. **Restrict the domain**: ship `digamma` for `x >= 0` at its ULP bound (measured 2.4 ULP) and
   make `x < 0` return NaN, if tenferro's AD rule for `lgamma` only needs positive arguments.
   Changes what tenferro can differentiate.

No option is chosen here. What the data does support: 4 is shippable today with a true ULP bound;
2 is a small change with a partial bound; only 3 gives the family's bar for all real `x`.

## Provenance

xsf `include/xsf/cephes/psi.h` at commit `39019a470a208221d55a587f0baa329c3d1054c5` (BSD-3-Clause;
the rational approximation on `[1, 2]` is Copyright John Maddock 2006, Boost Software License 1.0,
which this crate already carries for SLEEF). Measurement script: SciPy 1.18.1, mpmath 1.4.1,
`numpy.random.default_rng` seeds 7 (range sweeps) and 3 (pole table).
