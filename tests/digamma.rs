//! Accuracy, special-case and bit-identity tests for `digamma`, against `mpfr_digamma`.
//!
//! One bound per dtype is asserted over the whole axis. There is no exempted neighbourhood: the
//! inputs below include the representable numbers next to negative poles and next to the zeros on
//! both sides, where the reflection used by Cephes and xsf loses all its digits.
//!
//! The slice entry points, the scalar reference `elem_simd_math::digamma::digamma` and the
//! kernels at every SIMD level are bit-identical, so a bound asserted on one holds for all.

mod common;

use common::{iterations, run1, Rng, UlpScalar, UnaryOp, LENS};
use elem_simd_math::{digamma::digamma, f32 as ops32, f64 as ops64};
use rug::Float;

/// Bounds stated in `src/f64x/digamma.rs`, `src/f32x/digamma.rs` and the README.
const F64_ULP: f64 = 0.53;
const F32_ULP: f64 = 0.5001;

/// The `f64` inputs closest to a zero of `psi`, relative to the size of the terms that cancel.
///
/// The first is the smallest `|psi(x)|` over every `f64` with `x < -16` (`1.32e-16`), the others
/// are the next ones, from an exhaustive search over all zeros (`docs/findings-digamma.md`).
const CLOSEST_TO_A_ZERO: [u64; 16] = [
    0xc0a7_43c3_0269_d43c, // -2977.88...
    0xc055_f38b_05d6_4d13,
    0xc1a8_548d_f7e5_7a67, // -2.04e8
    0xc157_24b9_fbf4_cada,
    0xc04e_656f_a818_bf41,
    0xc09e_b77f_fdf1_a4e8,
    0xc05d_3420_0d41_36f5,
    0xc1a9_cce3_5be5_8ecb,
    0xc2d0_32eb_b962_a4fe, // -7.12e13
    0xc142_51d9_f76a_af4e,
    0xc067_fa83_e3cf_82b0,
    0xc05e_3430_d66e_08e8,
    0xc2a3_99ec_1b10_47ef, // -1.08e13
    0xc290_8700_a4dc_0fdd,
    0xc278_023d_d6ba_4f6f,
    0xc227_f173_d295_eb5a,
];

fn oracle<T: UlpScalar>(x: T) -> Float {
    x.to_float().digamma()
}

/// Asserts `bound` on every input that has a finite value and prints the largest error.
fn check<T: UlpScalar>(what: &str, op: UnaryOp<T>, xs: &[T], bound: f64) {
    let mut worst = (0.0f64, 0.0f64);
    let mut start = 0;
    let mut round = 0;
    // Uneven slice lengths, so that vector bodies and tails both see every kind of input.
    while start < xs.len() {
        let len = LENS[round % LENS.len()].min(xs.len() - start);
        let chunk = &xs[start..start + len];
        for (&x, got) in chunk.iter().zip(run1(op, chunk)) {
            let want = oracle(x);
            let ulp = T::ulp(got, &want);
            assert!(
                ulp <= bound,
                "{what}: digamma({:e}) = {:e}, want {want}, {ulp} ULP > {bound}",
                x.widen(),
                got.widen()
            );
            if ulp > worst.0 {
                worst = (ulp, x.widen());
            }
        }
        start += len;
        round += 1;
    }
    println!(
        "{} {what}: {} inputs, max {:.4} ULP at {:e}",
        std::any::type_name::<T>(),
        xs.len(),
        worst.0,
        worst.1
    );
}

fn check_both(what: &str, xs: &[f64]) {
    check::<f64>(what, ops64::digamma, xs, F64_ULP);
    let xs: Vec<f32> = xs
        .iter()
        .map(|&x| x as f32)
        .filter(|x| x.is_finite() && !(*x <= 0.0 && x.fract() == 0.0))
        .collect();
    check::<f32>(what, ops32::digamma, &xs, F32_ULP);
}

fn is_pole(x: f64) -> bool {
    x <= 0.0 && x.fract() == 0.0
}

/// The largest `f64` below the zero of `psi` in `(lo, hi)`, where `psi` increases through it.
fn zero_between(mut lo: f64, mut hi: f64) -> f64 {
    loop {
        let mid = lo + (hi - lo) / 2.0;
        if mid <= lo || mid >= hi {
            return lo;
        }
        if oracle(mid).is_sign_negative() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
}

/// The positive zero and one negative zero in `(-n, -n + 1)` for each `n` of [`integers`].
fn zeros() -> Vec<f64> {
    let mut z = vec![zero_between(1.4, 1.5)];
    z.extend(
        integers()
            .iter()
            .filter(|&&n| n < 1e13)
            .map(|&n| zero_between(-n, -n + 1.0)),
    );
    z
}

/// The small integers, and two in each binade that still has fractions.
fn integers() -> Vec<f64> {
    let mut v: Vec<f64> = (1..=40).map(f64::from).collect();
    for e in 6..51 {
        let p = (1u64 << e) as f64;
        v.extend([p, (p * 1.37).floor()]);
    }
    v
}

fn neighbours64(x: f64, k: i64) -> impl Iterator<Item = f64> {
    let bits = x.to_bits() as i64;
    (-k..=k).map(move |d| f64::from_bits((bits + d) as u64))
}

fn neighbours32(x: f32, k: i32) -> impl Iterator<Item = f32> {
    let bits = x.to_bits() as i32;
    (-k..=k).map(move |d| f32::from_bits((bits + d) as u32))
}

#[test]
fn ranges_match_mpfr() {
    let n = iterations() * 3;
    let mut rng = Rng::new(0x1066_0018);
    for (lo, hi) in [
        (0.0, 1.0),
        (1.0, 2.0),
        (2.0, 8.0),
        (8.0, 1e3),
        (-1.0, 0.0),
        (-2.0, -1.0),
        (-10.0, -2.0),
        (-1e3, -10.0),
        (-1e6, -1e3),
    ] {
        let xs: Vec<f64> = (0..n)
            .map(|_| rng.range(lo, hi, 1e300))
            .filter(|&x| !is_pole(x))
            .collect();
        check_both(&format!("[{lo}, {hi}]"), &xs);
    }
    for (what, sign, lo, hi) in [
        ("+10^[-307, 0]", 1.0, -307.0, 0.0),
        ("-10^[-307, 0]", -1.0, -307.0, 0.0),
        ("+10^[-25, 0]", 1.0, -25.0, 0.0),
        ("-10^[-25, 0]", -1.0, -25.0, 0.0),
        ("+10^[0, 38]", 1.0, 0.0, 38.0),
        ("+10^[38, 308]", 1.0, 38.0, 308.0),
        ("-10^[0, 15.65]", -1.0, 0.0, 15.65),
    ] {
        let xs: Vec<f64> = (0..n)
            .map(|_| sign * 10f64.powf(rng.range(lo, hi, 1e300)))
            .filter(|&x| !is_pole(x))
            .collect();
        check_both(what, &xs);
    }
}

#[test]
fn neighbours_of_poles_match_mpfr() {
    let mut near = Vec::new();
    let mut near32 = Vec::new();
    for n in integers() {
        near.extend(neighbours64(-n, 4).filter(|&x| !is_pole(x)));
        if n < 8e6 {
            near32.extend(neighbours32(-n as f32, 4).filter(|&x| !is_pole(x as f64)));
        }
    }
    check::<f64>("poles, 4 neighbours", ops64::digamma, &near, F64_ULP);
    check::<f32>("poles, 4 neighbours", ops32::digamma, &near32, F32_ULP);

    // At every distance, from both sides. The xsf algorithm is wrong by 1/d ULP from above.
    let mut at_distance = Vec::new();
    for n in [0.0, 1.0, 2.0, 3.0, 7.0, 8.0, 9.0, 716.0, 65536.0] {
        for e in 1..=45 {
            for u in [1.0, 1.23, 1.77] {
                let d = u * 2f64.powi(-e) * 0.5;
                at_distance.extend([-n + d, -n - d]);
            }
        }
    }
    at_distance.retain(|&x| !is_pole(x));
    check_both("poles, all distances", &at_distance);
}

#[test]
fn neighbours_of_zeros_match_mpfr() {
    let zeros = zeros();
    let near: Vec<f64> = zeros.iter().flat_map(|&z| neighbours64(z, 8)).collect();
    check::<f64>("zeros, 8 neighbours", ops64::digamma, &near, F64_ULP);
    let near32: Vec<f32> = zeros
        .iter()
        .filter(|z| z.abs() < 4e6)
        .flat_map(|&z| neighbours32(z as f32, 8))
        .filter(|&x| !is_pole(x as f64))
        .collect();
    check::<f32>("zeros, 8 neighbours", ops32::digamma, &near32, F32_ULP);

    let mut at_distance = Vec::new();
    for &z in &zeros {
        for e in 2..=50 {
            for u in [1.0, 1.23, 1.77] {
                let d = u * 2f64.powi(-e) * 0.25;
                at_distance.extend([z + d, z - d]);
            }
        }
    }
    at_distance.retain(|&x| !is_pole(x));
    check_both("zeros, all distances", &at_distance);

    let hard: Vec<f64> = CLOSEST_TO_A_ZERO
        .iter()
        .flat_map(|&b| neighbours64(f64::from_bits(b), 1))
        .collect();
    check::<f64>("closest to a zero", ops64::digamma, &hard, F64_ULP);
    let smallest = run1(ops64::digamma, &[f64::from_bits(CLOSEST_TO_A_ZERO[0])])[0];
    assert!(
        smallest.abs() < 1.4e-16,
        "the hard case is not hard: {smallest:e}"
    );
}

/// The largest error of the double-double path is where its result is smallest: just above the
/// magnitude `2^-8` at which the near-zero path takes over.
#[test]
fn both_sides_of_the_near_zero_switch_match_mpfr() {
    let mut rng = Rng::new(0xd1ff);
    let zeros = zeros();
    let per_zero = iterations() * 15 / zeros.len();
    let mut xs = Vec::new();
    for &z in &zeros {
        // psi' at a zero of psi, to leading order.
        let slope = if z > 0.0 {
            0.9676
        } else {
            let l = (0.5 - z).ln();
            std::f64::consts::PI.powi(2) + l * l
        };
        for i in 0..per_zero {
            let d = rng.range(0.8, 1.6, 1e300) / 256.0 / slope;
            xs.push(if i % 2 == 0 { z + d } else { z - d });
        }
    }
    xs.retain(|&x| !is_pole(x));
    let (above, below): (Vec<f64>, Vec<f64>) = xs
        .iter()
        .partition(|&&x| oracle(x).to_f64().abs() >= 1.0 / 256.0);
    assert!(above.len() > xs.len() / 3 && below.len() > xs.len() / 10);
    check::<f64>("above the switch", ops64::digamma, &above, F64_ULP);
    check::<f64>("below the switch", ops64::digamma, &below, F64_ULP);
}

/// A sample of all `f32` bit patterns; `every_f32_matches_mpfr` is the exhaustive form.
#[test]
fn strided_f32_match_mpfr() {
    let stride = ((1 << 32) / (iterations() as u64 * 40)) | 1;
    let xs: Vec<f32> = (0..1u64 << 32)
        .step_by(stride as usize)
        .map(|b| f32::from_bits(b as u32))
        .filter(|x| x.is_finite() && !is_pole(*x as f64))
        .collect();
    check::<f32>("all exponents", ops32::digamma, &xs, F32_ULP);
}

fn assert_special(x: f64, got: f64, what: &str) {
    if x.is_nan() || x == f64::NEG_INFINITY || (x < 0.0 && x.fract() == 0.0) {
        assert!(got.is_nan(), "{what}: digamma({x:e}) = {got:e}, want NaN");
    } else {
        // psi(+0) = -inf, psi(-0) = +inf, psi(+inf) = +inf.
        let want = if x == 0.0 { -1.0 / x } else { x };
        assert_eq!(got, want, "{what}: digamma({x:e})");
    }
}

#[test]
fn special_values_in_every_lane() {
    let specials = [
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
        -1.0,
        -2.0,
        -3.0,
        -8.0,
        -716.0,
        -8388607.0,
        -8388608.0,
        -16777216.0,
        -4503599627370495.0,
        -4503599627370496.0,
        -9007199254740992.0,
        -1e300,
        -f64::MAX,
    ];
    let filler = [0.3, -0.3, 1.4616321449683622, -0.5040830082644554, 40.0];
    for &s in &specials {
        for lane in 0..17 {
            let mut xs: Vec<f64> = (0..17).map(|i| filler[i % filler.len()]).collect();
            xs[lane] = s;
            let got = run1(ops64::digamma, &xs);
            assert_special(s, got[lane], "f64");
            for (i, (&x, &g)) in xs.iter().zip(&got).enumerate() {
                assert!(i == lane || g.to_bits() == digamma(x).to_bits());
            }
            // -4503599627370495 rounds to an even f32 and -f64::MAX to -inf: still NaN.
            let xs32: Vec<f32> = xs.iter().map(|&x| x as f32).collect();
            assert_special(s, run1(ops32::digamma, &xs32)[lane] as f64, "f32");
        }
        assert_special(s, digamma(s), "scalar");
    }
}

/// `psi(x) ~ -1/x` at the bottom of the range, including where that overflows, and `ln x` at the
/// top.
#[test]
fn extreme_magnitudes_match_mpfr() {
    let mut xs = vec![
        f64::MAX,
        f64::MIN_POSITIVE,
        5e-324,
        2f64.powi(-1024),
        1e-310,
    ];
    xs.extend(neighbours64(2f64.powi(-70), 3));
    xs.extend(neighbours64(2f64.powi(52), 3));
    xs.extend(neighbours64(2f64.powi(53), 3));
    xs.extend(neighbours64(8.0, 3));
    xs.extend(neighbours64(0.5, 3));
    xs.extend(xs.clone().iter().filter(|x| !is_pole(-**x)).map(|x| -x));
    check::<f64>("extremes", ops64::digamma, &xs, F64_ULP);
    let mut xs = vec![f32::MAX, f32::MIN_POSITIVE, 1e-45, 2f32.powi(-128), 1e-40];
    xs.extend(neighbours32(8388608.0, 3));
    xs.extend(neighbours32(0.5, 3));
    xs.extend(
        xs.clone()
            .iter()
            .filter(|x| !is_pole(-**x as f64))
            .map(|x| -x),
    );
    check::<f32>("extremes", ops32::digamma, &xs, F32_ULP);
    assert_eq!(run1(ops64::digamma, &[5e-324]), [f64::NEG_INFINITY]);
    assert_eq!(run1(ops64::digamma, &[-5e-324]), [f64::INFINITY]);
}

/// The MPFR comparison distinguishes opposite-signed infinities, and `digamma` overflows with the
/// matching sign on both sides of zero in both dtypes.
#[test]
fn overflow_matches_mpfr_on_both_sides() {
    let pos64 = f64::INFINITY.to_float();
    let neg64 = f64::NEG_INFINITY.to_float();
    assert_eq!(<f64 as UlpScalar>::ulp(f64::INFINITY, &pos64), 0.0);
    assert_eq!(<f64 as UlpScalar>::ulp(f64::NEG_INFINITY, &neg64), 0.0);
    assert!(<f64 as UlpScalar>::ulp(f64::INFINITY, &neg64) > F64_ULP);
    assert!(<f64 as UlpScalar>::ulp(f64::NEG_INFINITY, &pos64) > F64_ULP);
    let pos32 = f32::INFINITY.to_float();
    let neg32 = f32::NEG_INFINITY.to_float();
    assert_eq!(<f32 as UlpScalar>::ulp(f32::INFINITY, &pos32), 0.0);
    assert_eq!(<f32 as UlpScalar>::ulp(f32::NEG_INFINITY, &neg32), 0.0);
    assert!(<f32 as UlpScalar>::ulp(f32::INFINITY, &neg32) > F32_ULP);
    assert!(<f32 as UlpScalar>::ulp(f32::NEG_INFINITY, &pos32) > F32_ULP);

    let xs64 = [1e-310, 5e-324, -1e-310, -5e-324];
    assert_eq!(
        run1(ops64::digamma, &xs64),
        [
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::INFINITY
        ]
    );
    check::<f64>("overflow", ops64::digamma, &xs64, F64_ULP);

    let xs32 = [1e-40, 1e-45, -1e-40, -1e-45];
    assert_eq!(
        run1(ops32::digamma, &xs32),
        [
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::INFINITY
        ]
    );
    check::<f32>("overflow", ops32::digamma, &xs32, F32_ULP);
}

/// Inputs that reach every path of the kernel in arbitrary lane combinations.
fn mixed_inputs() -> Vec<f64> {
    let mut rng = Rng::new(0xabcd);
    let zeros = zeros();
    let mut xs = Vec::new();
    for i in 0..6000 {
        xs.push(match i % 6 {
            0 => rng.range(-20.0, 20.0, 1e300),
            1 => zeros[i / 6 % zeros.len()],
            2 => 10f64.powf(rng.range(-20.0, 300.0, 1e300)),
            3 => zeros[i / 6 % zeros.len()] + rng.range(-1e-3, 1e-3, 1e300),
            4 => -10f64.powf(rng.range(-20.0, 16.0, 1e300)),
            _ => [
                0.0,
                -0.0,
                -4.0,
                f64::INFINITY,
                f64::NAN,
                -5e-324,
                f64::NEG_INFINITY,
            ][i / 6 % 7],
        });
    }
    // Break the period of six against the lane count.
    for i in (1..xs.len()).rev() {
        xs.swap(i, rng.range(0.0, i as f64, 1e300) as usize);
    }
    xs
}

fn assert_bits(xs: &[f64], got: &[f64], what: &str) {
    for (&x, &g) in xs.iter().zip(got) {
        let want = digamma(x);
        assert!(
            g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
            "{what}: digamma({x:e}) = {g:e}, the scalar reference gives {want:e}"
        );
    }
}

fn assert_bits32(xs: &[f32], got: &[f32], what: &str) {
    for (&x, &g) in xs.iter().zip(got) {
        let want = digamma(x as f64) as f32;
        assert!(
            g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
            "{what}: digamma({x:e}) = {g:e}, the scalar reference gives {want:e}"
        );
    }
}

#[test]
fn every_length_equals_the_scalar_reference() {
    let xs = mixed_inputs();
    let xs32: Vec<f32> = xs.iter().map(|&x| x as f32).collect();
    for n in (0..=33).chain([64, 257, xs.len()]) {
        for start in [0, 1000] {
            let end = (start + n).min(xs.len());
            let what = format!("length {n}");
            assert_bits(
                &xs[start..end],
                &run1(ops64::digamma, &xs[start..end]),
                &what,
            );
            assert_bits32(
                &xs32[start..end],
                &run1(ops32::digamma, &xs32[start..end]),
                &what,
            );
        }
    }
}

#[test]
fn length_mismatch_is_reported() {
    let mut out = vec![core::mem::MaybeUninit::<f64>::uninit(); 3];
    assert!(ops64::digamma(&[1.0, 2.0], &mut out).is_err());
}

#[cfg(feature = "simd")]
#[test]
fn every_level_equals_the_scalar_reference() {
    use common::levels::{apply32, apply64, levels};
    use elem_simd_math::{f32x, f64x};
    use fearless_simd::dispatch;

    let xs = mixed_inputs();
    let xs32: Vec<f32> = xs.iter().map(|&x| x as f32).collect();
    for (name, level) in levels() {
        let got = dispatch!(level, simd => apply64(simd, f64x::digamma::digamma, &xs));
        assert_bits(&xs, &got, name);
        let got = dispatch!(level, simd => apply32(simd, f32x::digamma::digamma, &xs32));
        assert_bits32(&xs32, &got, name);
        println!(
            "level {name}: {} inputs equal the scalar reference",
            xs.len()
        );
    }
}

/// The targeted pole, root and extreme cases checked against MPFR at every available SIMD level.
#[cfg(feature = "simd")]
#[test]
fn every_level_matches_mpfr_on_targeted_cases() {
    use common::levels::{apply32, apply64, levels};
    use elem_simd_math::{f32x, f64x};
    use fearless_simd::dispatch;

    let mut xs64 = vec![
        f64::from_bits(0xbfefffffffffffff),
        f64::MAX,
        f64::MIN,
        f64::MIN_POSITIVE,
        5e-324,
        1e-310,
        -5e-324,
        -1e-310,
        1.461_632_144_968_362_2,
        -0.504_083_008_264_455_4,
    ];
    for &b in &CLOSEST_TO_A_ZERO {
        let z = f64::from_bits(b);
        xs64.extend(neighbours64(z, 1));
    }
    for z in [1.461_632_144_968_362_2, -0.504_083_008_264_455_4] {
        xs64.extend(neighbours64(z, 2));
    }
    for n in [
        1.0,
        2.0,
        3.0,
        8.0,
        716.0,
        8_388_608.0,
        4_503_599_627_370_496.0,
    ] {
        xs64.extend(neighbours64(-n, 1));
    }
    xs64.retain(|&x| x.is_finite() && !is_pole(x));

    let mut xs32 = vec![
        f32::from_bits(0xbf7fffff),
        f32::from_bits(0xbf800001),
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        1e-45,
        1e-40,
        -1e-45,
        -1e-40,
        1.461_632_1,
        -0.504_083,
    ];
    for &b in &CLOSEST_TO_A_ZERO {
        xs32.push(f64::from_bits(b) as f32);
    }
    for z in [1.461_632_1_f32, -0.504_083_f32] {
        xs32.extend(neighbours32(z, 2));
    }
    for n in [1.0f32, 2.0, 3.0, 8.0, 716.0, 8_388_608.0] {
        xs32.extend(neighbours32(-n, 1));
    }
    xs32.retain(|&x| x.is_finite() && !is_pole(x as f64));

    let want64: Vec<Float> = xs64.iter().map(|&x| oracle(x)).collect();
    let want32: Vec<Float> = xs32.iter().map(|&x| oracle(x)).collect();
    for (name, level) in levels() {
        let got64 = dispatch!(level, simd => apply64(simd, f64x::digamma::digamma, &xs64));
        for (lane, ((&x, &got), want)) in xs64.iter().zip(&got64).zip(&want64).enumerate() {
            common::assert_close("targeted f64", 0, lane, x, got, want, F64_ULP);
        }
        let got32 = dispatch!(level, simd => apply32(simd, f32x::digamma::digamma, &xs32));
        for (lane, ((&x, &got), want)) in xs32.iter().zip(&got32).zip(&want32).enumerate() {
            common::assert_close("targeted f32", 0, lane, x, got, want, F32_ULP);
        }
        println!(
            "level {name}: {} f64 and {} f32 targeted MPFR cases within {F64_ULP}/{F32_ULP} ULP",
            xs64.len(),
            xs32.len()
        );
    }
}

/// Every `f32`: about ten CPU minutes in a release build, so not part of the gate.
///
/// The `f64` kernel decides the rounding unless its value is within 4 `f64` ULP of a rounding
/// boundary of `f32`, where MPFR does.
#[test]
#[ignore = "exhaustive; cargo test --release --test digamma -- --ignored --nocapture"]
fn every_f32_matches_mpfr() {
    use std::sync::atomic::{AtomicU64, Ordering};
    const CHUNK: u64 = 1 << 16;
    let next = AtomicU64::new(0);
    let decided = AtomicU64::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let first = next.fetch_add(1, Ordering::Relaxed) * CHUNK;
                if first >= 1 << 32 {
                    break;
                }
                let xs: Vec<f32> = (first..first + CHUNK)
                    .map(|b| f32::from_bits(b as u32))
                    .collect();
                let wide: Vec<f64> = xs.iter().map(|&x| x as f64).collect();
                let wide = run1(ops64::digamma, &wide);
                for ((&x, got), w) in xs.iter().zip(run1(ops32::digamma, &xs)).zip(wide) {
                    if !x.is_finite() || is_pole(x as f64) {
                        assert_special(x as f64, got as f64, "f32");
                        continue;
                    }
                    let mut around = neighbours64(w, 4).map(|v| v as f32);
                    let low = around.next();
                    if low == around.last() {
                        assert_eq!(Some(got), low, "digamma({x:e})");
                    } else {
                        decided.fetch_add(1, Ordering::Relaxed);
                        let want = oracle(x);
                        assert_eq!(
                            got,
                            want.to_f32(),
                            "digamma({x:e}) = {got:e}, MPFR-rounded f32 is {:e}",
                            want.to_f32()
                        );
                    }
                }
            });
        }
    });
    println!("{} inputs decided by MPFR", decided.into_inner());
}
