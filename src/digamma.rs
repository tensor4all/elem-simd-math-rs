//! `digamma`: constants, the scalar reference, and the evaluation next to the zeros.
//!
//! The vector kernel is [`crate::f64x::digamma`]; this module is its scalar half, as
//! [`crate::bessel`] is for `i0e`/`i1e`. The algorithm is this crate's own and not a port: the
//! reflection used by Cephes and xsf has no ULP bound for `x < 0` (`docs/findings-digamma.md`).
//! The polynomial coefficients come from `tests/data/gen_digamma_coeffs.py`, the integers of
//! `BERNOULLI` are the Bernoulli numbers, and every other constant is derived from those, `pi`
//! and `ln 2` at compile time.
//!
//! # Algorithm
//!
//! With `y = |x|` and `r = x - rint(x)` (exact), everything in double-double:
//!
//! ```text
//! psi(y)  = ln z + 1/(24 z^2) + ...                   z = y - 1/2          y >= 8
//! psi(y)  = psi(y + 8) - sum_{i<8} 1/(y + i)                               y < 8
//! psi(-y) = psi(y) + 1/y - pi cot(pi r)
//! ```
//!
//! * The sum of reciprocals is one quotient of polynomials with positive coefficients in
//!   `u = y (y + 7)`, so it does not cancel.
//! * `pi cot(pi r)` is `(1 - 3 r^2) / (r (1 - r^2)) + r H(r^2)`: its poles at `0` and `+-1` are
//!   exact, and `H` is a polynomial on `r^2 <= 1/4`. `r` is exact, so the relative error next to a
//!   negative integer does not grow, from either side.
//!
//! The absolute error of that sum is about `2^-65` (the polynomials' `f64` tails), which is
//! `0.03 ULP` of a result of size `2^-8`. A smaller result is discarded and recomputed by
//! `near_zero` in 128-bit fixed point, with an absolute error below `2^-114`. More double-double
//! terms would not be enough there: the smallest `|psi(x)|` over all `f64` is `4.2e-17`, about
//! `2^-54`, and for large `|x|` it is what remains of terms of size up to `36`, so a relative
//! error of `2^-54` needs them to `2^-113`.

/// Results smaller than this are recomputed by [`near_zero`].
pub(crate) const NEAR_ZERO: f64 = 1.0 / 256.0;

/// Below this magnitude `psi(x)` is `-1/x` to within `2^-70` relative.
pub(crate) const TINY: f64 = 1.0 / (1u128 << 70) as f64;

/// The recurrence is used for `|x|` below this.
pub(crate) const RECURRENCE_BELOW: f64 = 8.0;

/// `2/3`.
pub(crate) const LOG_C0: (f64, f64) = (0.6666666666666666, 3.700743415417188e-17);
/// `P` in `ln m = 2 s + s^3 (2/3 + w P(w))`, highest degree first.
/// Approximation error in the result: 2^-68.0.
pub(crate) const LOG_P: [f64; 8] = [
    0.11723051028097753,
    0.11706248540922386,
    0.13334804238225345,
    0.15384594970895457,
    0.18181818335314404,
    0.22222222221656232,
    0.28571428571429364,
    0.4,
];
/// `1/24`.
pub(crate) const TAIL_C0: (f64, f64) = (0.041666666666666664, 2.3129646346357427e-18);
/// `A` in `psi(z + 1/2) = ln z + t (1/24 + t A(t))`, `t = 1/z^2`, highest degree first.
/// Approximation error in the result: 2^-72.7.
pub(crate) const TAIL_P: [f64; 9] = [
    -12.644191093220323,
    2.669327553111857,
    -0.4369134304142748,
    0.083260032392245,
    -0.0210821200609445,
    0.007560959896526858,
    -0.004134114581146799,
    0.003844246031744583,
    -0.007291666666666667,
];
/// `-2 (zeta(2) - 1)`.
pub(crate) const COT_C0: (f64, f64) = (-1.2898681336964528, -6.081344700796952e-17);
/// `-2 (zeta(4) - 1)`.
pub(crate) const COT_C1: (f64, f64) = (-0.16464646742227637, -1.1703514010220556e-17);
/// `-2 (zeta(6) - 1)`.
pub(crate) const COT_C2: (f64, f64) = (-0.03468612396889828, 8.829540194282295e-19);
/// Tail of `H` after `COT_C2 p^2`, highest degree first.
/// Approximation error in the result: 2^-67.9.
pub(crate) const COT_P: [f64; 10] = [
    -4.104618303977403e-08,
    -1.1288153608909953e-07,
    -4.788185447749984e-07,
    -1.9075774887928197e-06,
    -7.634625063663267e-06,
    -3.056451621852495e-05,
    -0.00012249627021783648,
    -0.0004921731066141292,
    -0.0019891502556361857,
    -0.00815471239588868,
];

/// An unevaluated sum, leading part first.
type Dd = (f64, f64);

// Scalar counterparts of `crate::doubled::f64`, operation for operation.

#[inline]
fn two_sum(x: f64, y: f64) -> Dd {
    let r0 = x + y;
    let v = r0 - x;
    (r0, x - (r0 - v) + (y - v))
}

#[inline]
fn two_prod(x: f64, y: f64) -> Dd {
    let r0 = x * y;
    (r0, x.mul_add(y, -r0))
}

#[inline]
fn add(a: Dd, b: Dd) -> Dd {
    let r0 = a.0 + b.0;
    let v = r0 - a.0;
    (r0, a.0 - (r0 - v) + (b.0 - v) + (a.1 + b.1))
}

#[inline]
fn add_v(d: Dd, v: f64) -> Dd {
    let r0 = d.0 + v;
    let x = r0 - d.0;
    (r0, d.0 - (r0 - x) + (v - x) + d.1)
}

#[inline]
fn neg(d: Dd) -> Dd {
    (-d.0, -d.1)
}

#[inline]
fn mul(a: Dd, b: Dd) -> Dd {
    let r0 = a.0 * b.0;
    (
        r0,
        a.0.mul_add(b.1, a.1.mul_add(b.0, a.0.mul_add(b.0, -r0))),
    )
}

#[inline]
fn mul_v(d: Dd, v: f64) -> Dd {
    let r0 = d.0 * v;
    (r0, d.1.mul_add(v, d.0.mul_add(v, -r0)))
}

#[inline]
fn square(d: Dd) -> Dd {
    let r0 = d.0 * d.0;
    (r0, (d.0 + d.0).mul_add(d.1, d.0.mul_add(d.0, -r0)))
}

#[inline]
fn div(a: Dd, b: Dd) -> Dd {
    let t = 1.0 / b.0;
    let q0 = a.0 * t;
    let u = t.mul_add(a.0, -q0);
    let q1 = (-b.1).mul_add(t, (-b.0).mul_add(t, 1.0));
    (q0, q0.mul_add(q1, a.1.mul_add(t, u)))
}

#[inline]
fn recip(x: f64) -> Dd {
    let q0 = 1.0 / x;
    (q0, q0 * (-x).mul_add(q0, 1.0))
}

#[inline]
fn horner(x: f64, coeffs: &[f64]) -> f64 {
    let mut r = coeffs[0];
    for &c in &coeffs[1..] {
        r = r.mul_add(x, c);
    }
    r
}

/// The digamma function, `d/dx ln|Gamma(x)|`.
///
/// Bit-identical to the `f64` slice entry point on every SIMD level; the error bound and the
/// special values are those of [`crate::f64x::digamma::digamma`].
pub fn digamma(x: f64) -> f64 {
    let y = x.abs();
    if y < TINY {
        // Includes the zeros: psi(+0) = -inf, psi(-0) = +inf.
        return -1.0 / x;
    }
    if x == f64::INFINITY {
        return x;
    }
    let n = x.round_ties_even();
    if x.is_nan() || (x < 0.0 && n == x) {
        return f64::NAN;
    }
    let small = y < RECURRENCE_BELOW;
    let mut s = log_series(two_sum(y, if small { 7.5 } else { -0.5 }));
    if small {
        s = add(s, neg(reciprocal_sum(y)));
    }
    if x < 0.0 {
        s = add(add(s, recip(y)), neg(pi_cot_pi(x - n)));
    }
    let r = s.0 + s.1;
    if r.abs() < NEAR_ZERO {
        near_zero(x)
    } else {
        r
    }
}

/// `psi(z + 1/2)` for `z >= 7.5`.
fn log_series(z: Dd) -> Dd {
    // The exponent of `z * sqrt(2)`, which leaves `m` in `[sqrt(1/2), sqrt(2)]`.
    let e = ((z.0 * core::f64::consts::SQRT_2).to_bits() >> 52 & 0x7ff) as i64 - 0x3ff;
    let m = f64::from_bits(z.0.to_bits().wrapping_sub((e << 52) as u64));
    let s = div(two_sum(-1.0, m), two_sum(1.0, m));
    let s2 = square(s);
    // A quotient is not normalized, so `s2.0` alone is a few ULP away from `s^2`.
    let w = s2.0 + s2.1;
    let p = add_v(LOG_C0, w * horner(w, &LOG_P));
    let mut r = mul_v(crate::constants::D_LN2, e as f64);
    r = add(r, (s.0 * 2.0, s.1 * 2.0));
    r = add(r, mul(mul(s2, s), p));

    let q = recip(z.0);
    let t = square(q);
    r = add(r, mul(t, add_v(TAIL_C0, t.0 * horner(t.0, &TAIL_P))));
    // First order in the part of `z` that did not fit `z.0`.
    add_v(r, z.1 * q.0 * t.0.mul_add(-1.0 / 12.0, 1.0))
}

/// `sum_{i<8} 1/(y + i)`, for `y > 0`: `(2y + 7) R'(u) / R(u)`, where
/// `R(u) = u (u + 6) (u + 10) (u + 12)` and `u = y (y + 7)`.
fn reciprocal_sum(y: f64) -> Dd {
    let u = mul_v(two_sum(y, 7.0), y);
    let den = add_v(u, 28.0);
    let den = add_v(mul(den, u), 252.0);
    let den = add_v(mul(den, u), 720.0);
    let den = mul(den, u);
    let num = add_v((u.0 * 4.0, u.1 * 4.0), 84.0);
    let num = add_v(mul(num, u), 504.0);
    let num = add_v(mul(num, u), 720.0);
    div(mul(num, two_sum(2.0 * y, 7.0)), den)
}

/// `pi cot(pi r)` for `0 < |r| <= 1/2`.
fn pi_cot_pi(r: f64) -> Dd {
    let p = two_prod(r, r);
    let num = add_v(mul_v(p, -3.0), 1.0);
    let den = mul_v(add_v(neg(p), 1.0), r);
    let h = add_v(COT_C2, p.0 * horner(p.0, &COT_P));
    let h = add(mul(h, p), COT_C1);
    let h = add(mul(h, p), COT_C0);
    add(div(num, den), mul_v(h, r))
}

// 128-bit fixed point. `Qk` is a `u128` or `i128` in units of `2^-k`; the products and quotients
// below truncate, so each is low by less than one unit.

/// `floor(ln 2 * 2^128)`.
const LN2_Q128: u128 = 0xb172_17f7_d1cf_79ab_c9e3_b398_03f2_f6af;
/// `floor(pi * 2^126)`.
const PI_Q126: u128 = 0xc90f_daa2_2168_c234_c4c6_628b_80dc_1cd1;

/// The high and low halves of a 256-bit product.
const fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    const LOW: u128 = u64::MAX as u128;
    let (a1, a0, b1, b0) = (a >> 64, a & LOW, b >> 64, b & LOW);
    let low = a0 * b0;
    let mid = a1 * b0 + (low >> 64);
    let mid2 = a0 * b1 + (mid & LOW);
    (
        a1 * b1 + (mid >> 64) + (mid2 >> 64),
        (mid2 << 64) | (low & LOW),
    )
}

/// `a * b / 2^128`.
const fn mul_q128(a: u128, b: u128) -> u128 {
    mul_wide(a, b).0
}

/// `a * b / 2^126`, for a product that stays below `4` in Q126.
const fn mul_q126(a: u128, b: u128) -> u128 {
    let (hi, lo) = mul_wide(a, b);
    (hi << 2) | (lo >> 126)
}

/// `num / den` in Q128, for `num < den`.
const fn fraction(num: u64, den: u64) -> u128 {
    let den = den as u128;
    let first = (num as u128) << 64;
    let second = (first % den) << 64;
    ((first / den) << 64) | (second / den)
}

/// `|B_{2k}|` for `k = 1..=15`.
const BERNOULLI: [(u64, u64); 15] = [
    (1, 6),
    (1, 30),
    (1, 42),
    (1, 30),
    (5, 66),
    (691, 2730),
    (7, 6),
    (3617, 510),
    (43867, 798),
    (174611, 330),
    (854513, 138),
    (236364091, 2730),
    (8553103, 6),
    (23749461029, 870),
    (8615841276005, 14322),
];

/// `(1 - 2^(1 - 2k)) |B_{2k}| / (2k) / 256^k` in Q128 for `k = 1..=15`: the asymptotic series of
/// `psi(b + 1/2) - ln b` in powers of `256 / b^2`, whose signs alternate starting with `+`.
const SERIES_Q128: [u128; 15] = {
    let mut out = [0; 15];
    let mut i = 0;
    while i < 15 {
        let k = i as u32 + 1;
        let (num, den) = (BERNOULLI[i].0, BERNOULLI[i].1 * 2 * k as u64);
        let mut c = fraction(num % den, den) >> (8 * k);
        if num >= den {
            c += ((num / den) as u128) << (128 - 8 * k);
        }
        out[i] = c - (c >> (2 * k - 1));
        i += 1;
    }
    out
};

/// `1 / (2j + 1)` in Q128 for `j = 1..=24`, the series of `atanh(z) / z - 1` in powers of `z^2`.
const ATANH_Q128: [u128; 24] = {
    let mut out = [0; 24];
    let mut i = 0;
    while i < 24 {
        out[i] = fraction(1, 2 * i as u64 + 3);
        i += 1;
    }
    out
};

/// Magnitudes of the Taylor coefficients of `sin(pi s / 2)` (`first = pi / 2`, powers
/// `1, 3, 5, ...`) or `cos(pi s / 2)` (`first = 1`, powers `0, 2, 4, ...`) in Q126.
const fn taylor_q126(first: u128, first_power: u128) -> [u128; 21] {
    let half_pi_squared = mul_q126(PI_Q126 / 2, PI_Q126 / 2);
    let mut out = [first; 21];
    let mut i = 1;
    while i < 21 {
        let n = first_power + 2 * i as u128;
        out[i] = mul_q126(out[i - 1], half_pi_squared) / (n * (n - 1));
        i += 1;
    }
    out
}
const SIN_Q126: [u128; 21] = taylor_q126(PI_Q126 / 2, 1);
const COS_Q126: [u128; 21] = taylor_q126(1 << 126, 0);

/// `c[0] - x (c[1] - x (c[2] - ...))` with `x` in Q128, in the format of `c`.
fn alternating(x: u128, c: &[u128]) -> u128 {
    let mut r = 0;
    for &c in c.iter().rev() {
        r = c - mul_q128(x, r);
    }
    r
}

/// `psi(a / 2^q)` in Q121, for an argument in `[1, 2^53)` with `a < 2^55`.
fn psi_q121(mut a: u64, q: u32) -> i128 {
    let one = 1u64 << q;
    // psi(v) = psi(v + 1) - 1/v up to `v >= 32`, where 15 terms of the series are enough. The sum
    // is below `ln 33 + 1`.
    let mut reciprocals_q125 = 0u128;
    while a >> q < 32 {
        reciprocals_q125 += if a == one {
            1 << 125
        } else {
            fraction(one, a) >> 3
        };
        a += one;
    }
    // psi(v) = ln b + 1/(24 b^2) - ..., b = v - 1/2 = b_int / 2^(q + 1).
    let b_int = 2 * a - one;
    let t = fraction(16 << (q + 1), b_int);
    let t = mul_q128(t, t);
    let series_q128 = mul_q128(t, alternating(t, &SERIES_Q128));

    // b_int = 2^k (1 + z) / (1 - z), with 2^k the nearest power of two in ratio.
    let mut k = 63 - b_int.leading_zeros();
    if (b_int as u128 * b_int as u128) >> (2 * k + 1) != 0 {
        k += 1;
    }
    let pow = 1u64 << k;
    let z = fraction(b_int.abs_diff(pow), b_int + pow);
    let z2 = mul_q128(z, z);
    let mut p = 0;
    for &c in ATANH_Q128.iter().rev() {
        p = c + mul_q128(z2, p);
    }
    let atanh_q128 = z + mul_q128(mul_q128(z, z2), p);
    let e = (k - (q + 1)) as u128;
    let ln2_e = ((e * (LN2_Q128 >> 64)) << 57) + ((e * (LN2_Q128 & u64::MAX as u128)) >> 7);
    let two_atanh = (atanh_q128 >> 6) as i128;
    let ln_b = ln2_e as i128 + if b_int >= pow { two_atanh } else { -two_atanh };

    ln_b + (series_q128 >> 7) as i128 - (reciprocals_q125 >> 4) as i128
}

/// `digamma(x)` next to one of its zeros, where `|digamma(x)|` is below about [`NEAR_ZERO`].
///
/// Such an `x` is either near `1.4616` or in `(-2^52, -0.5)`. The absolute error is below
/// `2^-114` and does not depend on how close the zero is.
// Out of line and cold: about one lane in a few hundred gets here on ordinary input.
#[cold]
#[inline(never)]
pub(crate) fn near_zero(x: f64) -> f64 {
    const ULP_Q121: f64 = 1.0 / (1u128 << 121) as f64;
    let y = x.abs();
    // y = a / 2^q exactly.
    let exponent = (y.to_bits() >> 52) as i32 - 0x3ff;
    debug_assert!((-1..52).contains(&exponent), "{x:e} is not near a zero");
    let q = (52 - exponent) as u32;
    let a = (y.to_bits() & ((1 << 52) - 1)) | (1 << 52);
    if x > 0.0 {
        return psi_q121(a, q) as f64 * ULP_Q121;
    }
    // psi(-y) = psi(1 + y) - pi cot(pi r) = (psi(1 + y) sin(pi r) - pi cos(pi r)) / sin(pi r).
    // Both terms are positive next to a zero, so `0 < r < 1/2`.
    let psi = psi_q121(a + (1 << q), q);
    let r = (1u64 << q) - (a & ((1 << q) - 1));
    debug_assert!(psi > 0 && r < 1 << (q - 1), "{x:e} is not near a zero");
    let s = (r as u128) << (129 - q);
    let s2 = mul_q128(s, s);
    let sin_q126 = mul_q128(s, alternating(s2, &SIN_Q126));
    let cos_q126 = alternating(s2, &COS_Q126);
    let (hi, lo) = mul_wide(psi as u128, sin_q126);
    let left_q125 = (hi << 6) | (lo >> 122);
    let (hi, lo) = mul_wide(PI_Q126, cos_q126);
    let right_q125 = (hi << 1) | (lo >> 127);
    let num = left_q125 as i128 - right_q125 as i128;

    // The quotient of the two integers, rounded once up to a relative `2^-100`.
    let split = |v: i128| (v as f64, (v - v as f64 as i128) as f64);
    let ((n0, n1), (d0, d1)) = (split(num), split(sin_q126 as i128));
    let q0 = n0 / d0;
    let rest = (-q0).mul_add(d0, n0) + (n1 - q0 * d1);
    2.0 * (q0 + rest / d0)
}
