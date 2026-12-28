//! `digamma` over native-width `f64` vectors.
//!
//! The algorithm, its error analysis and the scalar reference are in [`crate::digamma`]; the
//! functions here are its double-double part, written with [`crate::doubled::f64`].

use super::*;
use crate::digamma::{
    near_zero, COT_C0, COT_C1, COT_C2, COT_P, LOG_C0, LOG_P, NEAR_ZERO, RECURRENCE_BELOW, TAIL_C0,
    TAIL_P, TINY,
};
use crate::doubled::f64::square;

/// The digamma function `psi(x) = d/dx ln|Gamma(x)|`, on both half axes.
///
/// The error bound of the returned value is `0.53 ULP` for every `x`, including next to the poles
/// at the non-positive integers and next to the zeros (one at `1.4616...` and one between any two
/// negative integers).
///
/// `psi(+0) = -inf`, `psi(-0) = +inf`, `psi(+inf) = +inf`. The result is NaN for the negative
/// integers (which include every `x <= -2^52`), for `-inf` and for NaN.
///
/// Lanes whose result is below `2^-8` in magnitude are recomputed one by one with 128-bit
/// integers. They are rare on ordinary input, but an input made only of numbers next to zeros is
/// evaluated at scalar speed.
#[inline(always)]
pub fn digamma<S: Simd>(simd: S, x: F64s<S>) -> F64s<S> {
    let y = x.abs();
    let negative = x.simd_lt(splat(simd, 0.));

    let small = y.simd_lt(splat(simd, RECURRENCE_BELOW));
    let mut s = log_series(
        simd,
        add_as_doubled(y, select_splat(simd, small, 7.5, -0.5)),
    );
    if small.any_true() {
        // The lanes that do not need the sum evaluate it at a harmless argument.
        let sum = reciprocal_sum(simd, small.select(y, splat(simd, 1.)));
        s = select_doubled(simd, small, s + (-sum), s);
    }
    let mut pole = splat(simd, 0.).simd_eq(splat(simd, 1.));
    if negative.any_true() {
        let n = x.round_ties_even();
        pole = negative & n.simd_eq(x);
        let reflected = s + recip_as_doubled(y) + (-pi_cot_pi(simd, x - n));
        s = select_doubled(simd, negative, reflected, s);
    }

    let mut r = s.0 + s.1;
    let near = r.abs().simd_lt(splat(simd, NEAR_ZERO)) & y.simd_ge(splat(simd, 0.5));
    if near.any_true() {
        let args = near.select(x, splat(simd, 0.)).to_array();
        let mut out = r.to_array();
        for (slot, &arg) in out.as_mut().iter_mut().zip(args.as_ref()) {
            if arg != 0. {
                *slot = near_zero(arg);
            }
        }
        r = F64s::<S>::load_array(simd, out);
    }

    r = (pole | x.is_nan()).select(splat(simd, f64::NAN), r);
    r = x
        .simd_eq(splat(simd, f64::INFINITY))
        .select(splat(simd, f64::INFINITY), r);
    y.simd_lt(splat(simd, TINY)).select(splat(simd, -1.) / x, r)
}

/// Horner's rule over a coefficient table, highest degree first.
#[inline(always)]
fn horner<S: Simd>(simd: S, x: F64s<S>, coeffs: &[f64]) -> F64s<S> {
    let mut r = splat(simd, coeffs[0]);
    for &c in &coeffs[1..] {
        r = mla(simd, r, x, splat(simd, c));
    }
    r
}

/// `psi(z + 1/2)` for `z >= 7.5`.
#[inline(always)]
fn log_series<S: Simd>(simd: S, z: DD<S>) -> DD<S> {
    // The exponent of `z * sqrt(2)`, which leaves `m` in `[sqrt(1/2), sqrt(2)]`.
    let e = ilogb2k(simd, z.0 * splat(simd, core::f64::consts::SQRT_2));
    let m = ldexp3k(simd, z.0, -e);
    let one = splat(simd, 1.);
    let s = add_as_doubled(-one, m) / add_as_doubled(one, m);
    let s2 = square(s);
    // A quotient is not normalized, so `s2.0` alone is a few ULP away from `s^2`.
    let w = s2.0 + s2.1;
    let p = add_v(DD::splat(simd, LOG_C0), w * horner(simd, w, &LOG_P));
    let mut r = mul_v(DD::splat(simd, D_LN2), e.to_float::<F64s<S>>());
    r += scale(s, splat(simd, 2.));
    r += s2 * s * p;

    let q = recip_as_doubled(z.0);
    let t = square(q);
    r += t * add_v(DD::splat(simd, TAIL_C0), t.0 * horner(simd, t.0, &TAIL_P));
    // First order in the part of `z` that did not fit `z.0`.
    add_v(r, z.1 * q.0 * mla(simd, t.0, splat(simd, -1. / 12.), one))
}

/// `sum_{i<8} 1/(y + i)`, for `y > 0`: `(2y + 7) R'(u) / R(u)`, where
/// `R(u) = u (u + 6) (u + 10) (u + 12)` and `u = y (y + 7)`.
#[inline(always)]
fn reciprocal_sum<S: Simd>(simd: S, y: F64s<S>) -> DD<S> {
    let u = mul_v(add_as_doubled(y, splat(simd, 7.)), y);
    let den = add_v(u, splat(simd, 28.));
    let den = add_v(den * u, splat(simd, 252.));
    let den = add_v(den * u, splat(simd, 720.));
    let den = den * u;
    let num = add_v(scale(u, splat(simd, 4.)), splat(simd, 84.));
    let num = add_v(num * u, splat(simd, 504.));
    let num = add_v(num * u, splat(simd, 720.));
    num * add_as_doubled(splat(simd, 2.) * y, splat(simd, 7.)) / den
}

/// `pi cot(pi r)` for `0 < |r| <= 1/2`.
#[inline(always)]
fn pi_cot_pi<S: Simd>(simd: S, r: F64s<S>) -> DD<S> {
    let one = splat(simd, 1.);
    let p = mul_as_doubled(r, r);
    let num = add_v(mul_v(p, splat(simd, -3.)), one);
    let den = mul_v(add_v(-p, one), r);
    let h = add_v(DD::splat(simd, COT_C2), p.0 * horner(simd, p.0, &COT_P));
    let h = h * p + DD::splat(simd, COT_C1);
    let h = h * p + DD::splat(simd, COT_C0);
    num / den + mul_v(h, r)
}
