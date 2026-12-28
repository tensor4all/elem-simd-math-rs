//! `digamma` over native-width `f32` vectors.
//!
//! As for `i0e` and `i1e`, each lane is widened to `f64`, evaluated by
//! [`crate::f64x::digamma::digamma`] and narrowed. That kernel has a *relative* error bound over
//! the whole axis, so the narrowed result is correctly rounded except where the exact value lies
//! within about `2^-29` of an `f32` ULP of a rounding boundary.

use super::*;

/// The digamma function `psi(x) = d/dx ln|Gamma(x)|` for `f32`; `0.5001 ULP` for every `x`.
///
/// Special cases are those of [`crate::f64x::digamma::digamma`]; every `x <= -2^23` is an integer
/// and gives NaN.
#[inline(always)]
pub fn digamma<S: Simd>(simd: S, x: F32s<S>) -> F32s<S> {
    let (lo, hi) = x.widen();
    crate::f64x::digamma::digamma(simd, lo).narrow(crate::f64x::digamma::digamma(simd, hi))
}
