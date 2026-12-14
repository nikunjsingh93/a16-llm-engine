//! The vision tower's kernels in AVX2. Packed rows lie as [column][row] in f16, and are widened a slice at a time.
use super::*;
use crate::kern::{exp8, halves, ld, st, sum4, to_f16};
use std::arch::x86_64::*;

/// the columns widened at once: both sides stay in the first-level cache
const CUT: usize = 64;

/// y[t][r] = the sum over c of a's row r by b's row t, for 32 r and 32 t. a and b are 32 rows of f16 as `pack` leaves
/// them, `pairs` pairs of columns long; y's rows are `stride` apart.
pub unsafe fn tile(a: *const u32, b: *const u32, pairs: usize, y: *mut f32, stride: usize) {
    #[repr(align(32))]
    struct Wide([f32; CUT * 32]);
    unsafe {
        let (a, b, cols) = (a as *const u16, b as *const u16, pairs * 2);
        let (mut wa, mut wb) = (std::mem::MaybeUninit::<Wide>::uninit(), std::mem::MaybeUninit::<Wide>::uninit());
        let (wa, wb) = (wa.as_mut_ptr() as *mut f32, wb.as_mut_ptr() as *mut f32);
        for c0 in (0..cols).step_by(CUT) {
            let n = (cols - c0).min(CUT);
            for i in (0..n * 32).step_by(8) {
                for (x, w) in [(a, wa), (b, wb)] {
                    st(w.add(i), _mm256_cvtph_ps(_mm_loadu_si128(x.add(c0 * 32 + i) as *const __m128i)));
                }
            }
            for t in (0..32).step_by(4) {
                for r in (0..32).step_by(16) {
                    let mut s = [[_mm256_setzero_ps(); 2]; 4];
                    for c in 0..n {
                        let x = [ld(wa.add(c * 32 + r)), ld(wa.add(c * 32 + r + 8))];
                        for i in 0..4 {
                            let k = _mm256_broadcast_ss(&*wb.add(c * 32 + t + i));
                            s[i][0] = _mm256_fmadd_ps(x[0], k, s[i][0]);
                            s[i][1] = _mm256_fmadd_ps(x[1], k, s[i][1]);
                        }
                    }
                    for i in 0..4 {
                        for j in 0..2 {
                            let o = y.add((t + i) * stride + r + j * 8);
                            st(o, if c0 == 0 { s[i][j] } else { _mm256_add_ps(ld(o), s[i][j]) });
                        }
                    }
                }
            }
        }
    }
}
/// 32 rows of `pairs` pairs of f16 (`stride` pairs apart) side by side: o[column][row]. Whole eights of columns.
pub unsafe fn pack(x: *const u32, stride: usize, pairs: usize, o: *mut u32) {
    unsafe {
        let (x, o) = (x as *const u16, o as *mut u16);
        for r in (0..32).step_by(8) {
            for c in (0..pairs * 2).step_by(8) {
                let v: [__m128i; 8] = std::array::from_fn(|i| _mm_loadu_si128(x.add((r + i) * stride * 2 + c) as *const __m128i));
                // three rounds of interleaving row i with row i + 4 turn the square over
                let turn = |v: [__m128i; 8]| -> [__m128i; 8] {
                    std::array::from_fn(|i| {
                        let (a, b) = (v[i / 2], v[i / 2 + 4]);
                        if i % 2 == 0 { _mm_unpacklo_epi16(a, b) } else { _mm_unpackhi_epi16(a, b) }
                    })
                };
                for (i, w) in turn(turn(turn(v))).into_iter().enumerate() {
                    _mm_storeu_si128(o.add((c + i) * 32 + r) as *mut __m128i, w);
                }
            }
        }
    }
}
/// Puts eight rows (r on) of columns t and t + 1 into packed rows.
pub unsafe fn put2(a: *const f32, b: *const f32, o: *mut u32, t: usize, r: usize) {
    unsafe {
        let o = (o as *mut u16).add(t * 32 + r);
        to_f16(o, a, 8);
        to_f16(o.add(32), b, 8);
    }
}
pub unsafe fn norm(x: *const f32, o: *mut f32, w: &[Vec<f32>; 2]) {
    unsafe {
        let mean = |f: &dyn Fn(__m256) -> __m256| {
            let (l, h) = halves((0..N).step_by(8).fold(_mm256_setzero_ps(), |s, i| _mm256_add_ps(s, f(ld(x.add(i))))));
            sum4(_mm_add_ps(l, h)) / N as f32
        };
        let m = _mm256_set1_ps(mean(&|v| v));
        let var = mean(&|v| {
            let d = _mm256_sub_ps(v, m);
            _mm256_mul_ps(d, d)
        });
        let inv = _mm256_set1_ps(1.0 / (var + 1e-6).sqrt());
        for i in (0..N).step_by(8) {
            let v = _mm256_mul_ps(_mm256_sub_ps(ld(x.add(i)), m), inv);
            st(o.add(i), _mm256_fmadd_ps(v, ld(w[0].as_ptr().add(i)), ld(w[1].as_ptr().add(i))));
        }
    }
}
/// x = gelu(x + b), by the usual tanh formula
pub unsafe fn gelu(x: *mut f32, b: &[f32]) {
    unsafe {
        let one = _mm256_set1_ps(1.0);
        for i in (0..b.len()).step_by(8) {
            let v = _mm256_add_ps(ld(x.add(i)), ld(b.as_ptr().add(i)));
            let c = _mm256_fmadd_ps(_mm256_mul_ps(v, v), _mm256_set1_ps(0.044_715), one);
            let t = _mm256_mul_ps(_mm256_mul_ps(v, _mm256_set1_ps(0.797_884_6)), c);
            // (1 + tanh t) / 2 = 1 / (1 + exp(-2t))
            let s = _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_mul_ps(t, _mm256_set1_ps(-2.0)))));
            st(x.add(i), _mm256_mul_ps(v, s));
        }
    }
}
/// A softmax down each of the 32 columns of s, n rows: packed into w but for the division by the sums, whose inverses go
/// to inv (the largest score of a column is 1 here, so f16 holds them well).
pub unsafe fn softmax(s: *mut f32, n: usize, scale: f32, inv: *mut f32, w: *mut u32) {
    unsafe {
        let k8 = _mm256_set1_ps(scale);
        for c in (0..32).step_by(8) {
            let at = |k: usize| s.add(k * 32 + c);
            let mut m = _mm256_set1_ps(f32::MIN);
            for k in 0..n {
                m = _mm256_max_ps(m, ld(at(k)));
            }
            let mut sum = _mm256_setzero_ps();
            for k in 0..n {
                let e = exp8(_mm256_mul_ps(_mm256_sub_ps(ld(at(k)), m), k8));
                st(at(k), e);
                sum = _mm256_add_ps(sum, e);
            }
            st(inv.add(c), _mm256_div_ps(_mm256_set1_ps(1.0), sum));
            for k in (0..n).step_by(2) {
                put2(at(k), at(k + 1), w, k, c);
            }
        }
    }
}
