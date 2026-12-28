//! Running a kernel at every SIMD level the host supports.

use elem_simd_math::common::{F32s, F64s};
use fearless_simd::prelude::*;
use fearless_simd::{Level, Simd};

/// Every SIMD level the host supports, not only the one the slice API would pick.
pub fn levels() -> Vec<(&'static str, Level)> {
    let best = Level::new();
    let mut v: Vec<(&'static str, Level)> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = best.as_sse2() {
            v.push(("sse2", Level::Sse2(t)));
        }
        if let Some(t) = best.as_sse4_2() {
            v.push(("sse4.2", Level::Sse4_2(t)));
        }
        if let Some(t) = best.as_avx2() {
            v.push(("avx2", Level::Avx2(t)));
        }
        if let Some(t) = best.as_avx512() {
            v.push(("avx512", Level::Avx512(t)));
        }
    }
    if v.is_empty() {
        v.push(("native", best));
    }
    v
}

#[inline(always)]
pub fn apply64<S: Simd>(simd: S, k: fn(S, F64s<S>) -> F64s<S>, xs: &[f64]) -> Vec<f64> {
    let n = F64s::<S>::LEN;
    xs.chunks(n)
        .flat_map(|c| {
            let mut p = vec![1.0; n];
            p[..c.len()].copy_from_slice(c);
            let r = k(simd, F64s::<S>::from_slice(simd, &p)).to_array();
            r.as_ref()[..c.len()].to_vec()
        })
        .collect()
}

#[inline(always)]
pub fn apply32<S: Simd>(simd: S, k: fn(S, F32s<S>) -> F32s<S>, xs: &[f32]) -> Vec<f32> {
    let n = F32s::<S>::LEN;
    xs.chunks(n)
        .flat_map(|c| {
            let mut p = vec![1.0; n];
            p[..c.len()].copy_from_slice(c);
            let r = k(simd, F32s::<S>::from_slice(simd, &p)).to_array();
            r.as_ref()[..c.len()].to_vec()
        })
        .collect()
}
