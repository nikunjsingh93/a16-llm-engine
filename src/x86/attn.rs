//! The attention kernels in AVX2.
use super::*;
use crate::kern::{exp8, halves, ld, st};
use std::arch::x86_64::*;

#[inline(always)]
unsafe fn ld16(p: *const u16) -> __m256 { unsafe { _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i)) } }

/// w[i][head] = the product of the key at position pos[i] with each query.
pub unsafe fn scores(k: *const u16, pos: &[u32], q: *const f32, w: *mut f32) {
    unsafe {
        for (i, &p) in pos.iter().enumerate() {
            if let Some(&p) = pos.get(i + 12) {
                fetch(k.add(p as usize * HD), HD);
            }
            let k = k.add(p as usize * HD);
            let mut a = [_mm256_setzero_ps(); 8];
            for c in 0..HD / 8 {
                let (x, q) = (ld16(k.add(c * 8)), q.add(c * 64));
                for h in 0..8 {
                    a[h] = _mm256_fmadd_ps(x, ld(q.add(h * 8)), a[h]);
                }
            }
            for g in 0..2 {
                let s = |h: usize| {
                    let (l, h) = halves(a[g * 4 + h]);
                    _mm_add_ps(l, h)
                };
                _mm_storeu_ps(w.add(i * 8 + g * 4), _mm_hadd_ps(_mm_hadd_ps(s(0), s(1)), _mm_hadd_ps(s(2), s(3))));
            }
        }
    }
}
/// The eight heads' scores over n positions to weights: exp(s / 16), then divided by their sum.
pub unsafe fn softmax(w: *mut f32, n: usize) {
    unsafe {
        let mut m = _mm256_set1_ps(f32::MIN);
        for i in 0..n {
            m = _mm256_max_ps(m, ld(w.add(i * 8)));
        }
        let mut s = _mm256_setzero_ps();
        for i in 0..n {
            let e = exp8(_mm256_mul_ps(_mm256_sub_ps(ld(w.add(i * 8)), m), _mm256_set1_ps(1.0 / 16.0)));
            s = _mm256_add_ps(s, e);
            st(w.add(i * 8), e);
        }
        let s = _mm256_div_ps(_mm256_set1_ps(1.0), s);
        for i in 0..n {
            st(w.add(i * 8), _mm256_mul_ps(ld(w.add(i * 8)), s));
        }
    }
}
/// o[head][c0..c1] = the values at the positions, weighted (o's heads are HD apart).
pub unsafe fn values(v: *const u16, pos: &[u32], w: *const f32, c0: usize, c1: usize, o: *mut f32) {
    unsafe {
        for h in 0..8 {
            std::ptr::write_bytes(o.add(h * HD + c0), 0, c1 - c0);
        }
        let all = pos;
        for (b, pos) in pos.chunks(32).enumerate() {
            // (the next chunk's rows, while this one's are worked on)
            for &p in all.iter().skip(b * 32 + 32).take(32) {
                fetch(v.add(p as usize * HD + c0), c1 - c0);
            }
            let w = w.add(b * 256);
            for c in (c0..c1).step_by(8) {
                let mut a: [__m256; 8] = std::array::from_fn(|h| ld(o.add(h * HD + c)));
                for (i, &p) in pos.iter().enumerate() {
                    let x = ld16(v.add(p as usize * HD + c));
                    for h in 0..8 {
                        a[h] = _mm256_fmadd_ps(x, _mm256_broadcast_ss(&*w.add(i * 8 + h)), a[h]);
                    }
                }
                for h in 0..8 {
                    st(o.add(h * HD + c), a[h]);
                }
            }
        }
    }
}
/// o[i] = how well pool i suits a token: over the 4 index heads (q, 128 channels each), the sum of the positive products
/// with the pool's index key. Four heads share each load; the order of the sums is `dot`'s, so the bits are too.
pub unsafe fn pool_scores(q: *const f32, p: *const f32, o: &mut [f32]) {
    unsafe {
        for (i, o) in o.iter_mut().enumerate() {
            let p = p.add(i * 128);
            let mut t = [_mm_setzero_ps(); 4];
            for j in 0..4 {
                let x: [__m256; 4] = std::array::from_fn(|k| ld(p.add(j * 8 + k * 32)));
                for h in 0..4 {
                    let q = q.add(h * 128 + j * 8);
                    let mut s = _mm256_mul_ps(ld(q), x[0]);
                    for k in 1..4 {
                        s = _mm256_fmadd_ps(ld(q.add(k * 32)), x[k], s);
                    }
                    let (l, u) = halves(s);
                    t[h] = _mm_add_ps(if j == 0 { l } else { _mm_add_ps(t[h], l) }, u);
                }
            }
            let t = _mm_max_ps(_mm_hadd_ps(_mm_hadd_ps(t[0], t[1]), _mm_hadd_ps(t[2], t[3])), _mm_setzero_ps());
            let mut m = [0f32; 4];
            _mm_storeu_ps(m.as_mut_ptr(), t);
            *o = m[0] + m[1] + m[2] + m[3];
        }
    }
}
/// Where channel c of row r goes (the rows as they are: no instruction here takes them in pairs).
pub fn paired(r: usize, c: usize) -> usize {
    r * 128 + c
}
/// `pool_scores` from 8 bits: o[i] ~ the score, to within `doubt`.
pub unsafe fn rough_scores(q: *const i8, qs: f32, p: *const i8, r: &[Rough], o: *mut f32) {
    unsafe {
        let (one, z) = (_mm256_set1_epi16(1), _mm_setzero_si128());
        for (i, r) in r.iter().enumerate() {
            let p = p.add(i * 128);
            let mut t = [_mm256_setzero_si256(); 4];
            for j in 0..4 {
                let x = _mm256_loadu_si256(p.add(j * 32) as *const __m256i);
                let u = _mm256_abs_epi8(x);
                for h in 0..4 {
                    let y = _mm256_loadu_si256(q.add(h * 128 + j * 32) as *const __m256i);
                    let m = _mm256_maddubs_epi16(u, _mm256_sign_epi8(y, x));
                    t[h] = _mm256_add_epi32(t[h], _mm256_madd_epi16(m, one));
                }
            }
            let s = _mm256_hadd_epi32(_mm256_hadd_epi32(t[0], t[1]), _mm256_hadd_epi32(t[2], t[3]));
            let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
            let s = _mm_max_epi32(s, z);
            let s = _mm_hadd_epi32(s, s);
            *o.add(i) = _mm_cvtsi128_si32(_mm_hadd_epi32(s, s)) as f32 * qs * r.s;
        }
    }
}
