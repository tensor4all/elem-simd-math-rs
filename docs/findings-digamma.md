# `digamma`: why it is not a port, and how its bound holds for `x < 0`

Opened 2026-12-02 by `tensor4all/elem-simd-math-rs#17`, resolved 2026-12-28 by
`tensor4all/elem-simd-math-rs#18`. Status: **shipped with option 3 below**, a different algorithm on
the negative axis, by maintainer decision of 2026-12-17. The second half of this file is the original
finding about the xsf algorithm, kept because it is the reason for the choice.

## The algorithm

Source: `src/digamma.rs` (constants, scalar reference, near-zero evaluation) and
`src/f64x/digamma.rs` (kernel). With `y = |x|` and the exact `r = x - rint(x)`:

| part | formula | arithmetic |
|---|---|---|
| `y >= 8` | `ψ(z + 1/2) = ln z + 1/(24 z²) + ...`, `z = y - 1/2` | double-double, `f64` polynomial tails |
| `y < 8` | `ψ(y) = ψ(y + 8) - Σ_{i<8} 1/(y + i)`, the sum as one quotient with positive coefficients | double-double |
| `x < 0` | `ψ(-y) = ψ(y) + 1/y - π cot(π r)`, `π cot(π r) = (1 - 3r²)/(r(1 - r²)) + r H(r²)` | double-double |
| result below `2^-8` | the same reflection as `(ψ(1 + y) sin πr - π cos πr) / sin πr` | 128-bit fixed point, per lane |

* **Poles.** `r` is exact and the poles of the cotangent at `0` and `±1` are divided out exactly, so
  the relative error is the same at every distance from a negative integer and on both sides.
* **Zeros.** The first three rows have an absolute error of about `2^-65`, which is `0.03 ULP` at
  `|ψ| = 2^-8`. Below that the last row takes over, with an absolute error below `2^-114`.

Double-double alone does not reach the family's bar. An exhaustive search over the `f64` neighbours of
every negative zero with `|x| >= 16` (by zero up to `2^26`, by fractional part above, where there are
fewer of those than zeros) finds `|ψ| = 1.32e-16` at `x = -2977.8808777877402`. Of the 17 zeros nearest the
origin, the closest input is `4.19e-17` from zero, at the one near `-5.667`. With terms of size up to
`36`, a relative error of `2^-54` there needs them to an absolute `2^-113`. The fixed-point result still has a
relative error below `2^-59` at the worst of these inputs. The hard inputs of that search are in
`tests/digamma.rs`.

## Measured accuracy

Against `mpfr_digamma` at 96 bits or more. The asserted bounds are `0.53 ULP` (`f64`) and `0.5001 ULP` (`f32`).

| inputs | samples | `f64` max ULP |
|---|---:|---:|
| 16 ranges: `±10^[-20, 0]`, `[1, 1e308]`, `[-10^15.6, 0]` | 3.2e6 | 0.5044 |
| results in `[2^-8, 2^-6.8]` around zeros of every binade up to `2^41` (worst case of the double-double path) | 1.0e7 | 0.5198 |
| 2000 neighbours on both sides of the positive zero and the 16 negative zeros above `-16` | 6.8e4 | 0.5000 |
| up to 300 inputs closest to a negative zero in each binade from `2^4` | 1.0e4 | 0.5000 |
| 4 neighbours on both sides of negative integers up to `2^51` | 1.0e3 | 0.4995 |

`f32` was checked exhaustively: of the 3 388 997 631 finite inputs that are not poles, none is
rounded differently from the exact value (maximum `0.5000 ULP`).

Not executed: the AVX-512 level, for which no host was available. It runs the same operations and is
covered by the per-level bit-identity test wherever the tests run on such a CPU.

An informal timing on one core of an i9-13900HX (AVX2, not under the benchmark protocol): 11 to 26 ns
per element for uniform input of either sign, against 29 to 47 ns for `scipy.special.psi` on the same
ranges away from `[-8, 8]`, and about 0.7 µs per element when every lane is next to a zero.

# The original finding: the xsf algorithm has no ULP bound for `x < 0`

## Why it was held back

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

## Options that were considered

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

Option 3 was chosen: `lgamma` is defined for negative non-integers, so its derivative needs `digamma`
there, and only 3 gives the family's bar for all real `x`.

## Provenance

xsf `include/xsf/cephes/psi.h` at commit `39019a470a208221d55a587f0baa329c3d1054c5` (BSD-3-Clause;
the rational approximation on `[1, 2]` is Copyright John Maddock 2006, Boost Software License 1.0,
which this crate already carries for SLEEF). Measurement script: SciPy 1.18.1, mpmath 1.4.1,
`numpy.random.default_rng` seeds 7 (range sweeps) and 3 (pole table).
