//! Products with weights as a GGUF holds them: plain rows of blocks of 32 columns, each with a scale of its own. MXFP4 (a
//! byte of exponent, then 32 numbers of 4 bits) and Q8_0 (an f16 scale, then 32 int8). AVX2.
//!
//! The vectors get int8 with a scale for every 32 columns too. A block's sum is an exact integer; the blocks are added in
//! f32, in order, for each row and vector by itself. So the bits do not depend on how many vectors or rows go together.
use crate::gguf::f16;
use crate::kern::{halves, ld, sum4};
use crate::load::P;
use crate::pool::Th;
use std::arch::x86_64::*;

pub const MXFP4: u32 = 39;
pub const Q8: u32 = 8;
#[derive(Clone, Copy)]
pub struct B32 { pub p: *const u8, pub ty: u32, pub rows: usize, pub cols: usize }
unsafe impl Sync for B32 {}
unsafe impl Send for B32 {}
pub const fn bytes(ty: u32) -> usize { if ty == MXFP4 { 17 } else { 34 } }
impl B32 {
    /// bytes of a row
    pub fn rb(&self) -> usize { self.cols / 32 * bytes(self.ty) }
}
/// twice what the 4 bits mean
const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
/// half of 2^(e - 127)
const fn half(e: usize) -> f32 { f32::from_bits(if e >= 2 { (e as u32 - 1) << 23 } else { 0x0020_0000 << e }) }
static HALF: [f32; 256] = { let mut t = [0f32; 256]; let mut e = 0; while e < 256 { t[e] = half(e); e += 1; } t };

/// A vector's int8s and their scales.
#[derive(Clone, Copy)]
pub struct X { pub q: *const i8, pub s: *const f32 }
/// The vectors of a pass, as int8.
pub struct Xs { q: P<i8>, s: P<f32>, x: P<f32>, cols: usize }
impl Xs {
    /// Room for n vectors of `cols`.
    pub fn new(n: usize, cols: usize) -> Xs { Xs { q: P::new(n * cols), s: P::new(n * cols / 32), x: P::new(if exact() { n * cols } else { 1 }), cols } }
    pub unsafe fn put(&self, v: usize, x: *const f32, n: usize) { unsafe {
        quant(x, n, self.q.at(v * self.cols), self.s.at(v * self.cols / 32));
        if exact() { std::ptr::copy_nonoverlapping(x, self.x.at(v * self.cols), n); }
    } }
    pub fn at(&self, v: usize) -> X {
        if exact() { return X { q: std::ptr::null(), s: self.x.at(v * self.cols) }; }
        X { q: self.q.at(v * self.cols), s: self.s.at(v * self.cols / 32) }
    }
}
/// A16_EXACT=1: the vectors are not rounded (slow; to see what rounding costs).
pub fn exact() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("A16_EXACT").is_ok()) }

pub unsafe fn quant(x: *const f32, n: usize, q: *mut i8, s: *mut f32) { unsafe {
    let no = _mm256_set1_ps(-0.0);
    for b in 0..n / 32 {
        let x: [__m256; 4] = std::array::from_fn(|i| ld(x.add(b * 32 + i * 8)));
        let a = x.map(|v| _mm256_andnot_ps(no, v));
        let (l, h) = halves(_mm256_max_ps(_mm256_max_ps(a[0], a[1]), _mm256_max_ps(a[2], a[3])));
        let m = _mm_max_ps(l, h);
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let mx = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<1>(m, m)));
        let k = _mm256_set1_ps(if mx > 0.0 { 127.0 / mx } else { 0.0 });
        let i = x.map(|v| _mm256_cvtps_epi32(_mm256_mul_ps(v, k)));
        let t = _mm256_packs_epi16(_mm256_packs_epi32(i[0], i[1]), _mm256_packs_epi32(i[2], i[3]));
        _mm256_storeu_si256(q.add(b * 32) as *mut __m256i, _mm256_permutevar8x32_epi32(t, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
        *s.add(b) = mx / 127.0;
    }
} }
/// A block's weights as int8, and its scale.
#[inline(always)]
unsafe fn block<const T: u32>(p: *const u8) -> (__m256i, f32) { unsafe {
    if T == MXFP4 {
        let v = _mm_loadu_si128(p.add(1) as *const __m128i);
        let f = _mm256_set1_epi8(15);
        let v = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(v), v), f);
        (_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(FP4.as_ptr() as *const __m128i)), v), HALF[*p as usize])
    } else {
        let s = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)));
        (_mm256_loadu_si256(p.add(2) as *const __m256i), s)
    }
} }
/// R rows from p on times NV vectors: y[v][r].
#[inline(always)]
unsafe fn few<const T: u32, const R: usize, const NV: usize>(p: *const u8, rb: usize, nb: usize, x: &[X], y: &[*mut f32], r0: usize) { unsafe {
    let one = _mm256_set1_epi16(1);
    let mut a = [[_mm256_setzero_ps(); NV]; R];
    for b in 0..nb {
        for r in 0..R {
            let (w, s) = block::<T>(p.add(r * rb + b * bytes(T)));
            let u = _mm256_abs_epi8(w);
            for v in 0..NV {
                let q = _mm256_loadu_si256(x[v].q.add(b * 32) as *const __m256i);
                let t = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(q, w)), one);
                a[r][v] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), _mm256_set1_ps(s * *x[v].s.add(b)), a[r][v]);
            }
        }
    }
    for r in 0..R { for v in 0..NV {
        let (l, h) = halves(a[r][v]);
        *y[v].add(r0 + r) = sum4(_mm_add_ps(l, h));
    } }
} }
/// Rows r0..r1 times the vectors: y[v][r].
pub unsafe fn mul(w: &B32, r0: usize, r1: usize, x: &[X], y: &[*mut f32]) { unsafe {
    if exact() { return plain(w, r0, r1, x, y); }
    if w.ty == MXFP4 { rows::<MXFP4>(w, r0, r1, x, y) } else { rows::<Q8>(w, r0, r1, x, y) }
} }
unsafe fn rows<const T: u32>(w: &B32, r0: usize, r1: usize, x: &[X], y: &[*mut f32]) { unsafe {
    let (rb, nb) = (w.rb(), w.cols / 32);
    // (many vectors: a few rows at a time, so that these stay in the cache while the vectors go by)
    for r0 in (r0..r1).step_by(16) {
        let r1 = (r0 + 16).min(r1);
        for (x, y) in x.chunks(4).zip(y.chunks(4)) {
            let mut r = r0;
            while r < r1 {
                let p = w.p.add(r * rb);
                match x.len() {
                    1 if r + 4 <= r1 => { few::<T, 4, 1>(p, rb, nb, x, y, r); r += 4; }
                    1 => { few::<T, 1, 1>(p, rb, nb, x, y, r); r += 1; }
                    2 if r + 2 <= r1 => { few::<T, 2, 2>(p, rb, nb, x, y, r); r += 2; }
                    2 => { few::<T, 1, 2>(p, rb, nb, x, y, r); r += 1; }
                    3 => { few::<T, 1, 3>(p, rb, nb, x, y, r); r += 1; }
                    _ => { few::<T, 1, 4>(p, rb, nb, x, y, r); r += 1; }
                }
            }
        }
    }
} }
/// Row r as f32.
pub fn row(w: &B32, r: usize, o: &mut [f32]) {
    let d = unsafe { std::slice::from_raw_parts(w.p.add(r * w.rb()), w.rb()) };
    for (b, o) in d.chunks_exact(bytes(w.ty)).zip(o.chunks_exact_mut(32)) {
        if w.ty == MXFP4 {
            let s = HALF[b[0] as usize];
            for i in 0..16 { o[i] = FP4[(b[1 + i] & 15) as usize] as f32 * s; o[16 + i] = FP4[(b[1 + i] >> 4) as usize] as f32 * s; }
        } else {
            let s = f16(u16::from_le_bytes([b[0], b[1]]));
            for i in 0..32 { o[i] = b[2 + i] as i8 as f32 * s; }
        }
    }
}
/// The same without rounding the vectors, which are f32 (at `s`) then.
unsafe fn plain(w: &B32, r0: usize, r1: usize, x: &[X], y: &[*mut f32]) { unsafe {
    let mut o = vec![0f32; w.cols];
    for r in r0..r1 {
        row(w, r, &mut o);
        for (x, y) in x.iter().zip(y) { *y.add(r) = crate::kern::dot(o.as_ptr(), x.s, w.cols); }
    }
} }
/// y[v] = w x[v] for the n vectors in xs, y's rows `stride` apart.
pub fn product(th: &Th, w: &B32, xs: &Xs, n: usize, y: P<f32>, stride: usize) {
    const V: usize = 64;
    let c = 64;
    let k = w.rows.div_ceil(c);
    th.each(k * n.div_ceil(V), |i| unsafe {
        let (r, v0) = (i % k * c, i / k * V);
        let m = (n - v0).min(V);
        let x: [X; V] = std::array::from_fn(|v| if v < m { xs.at(v0 + v) } else { X { q: std::ptr::null(), s: std::ptr::null() } });
        let o: [*mut f32; V] = std::array::from_fn(|v| y.at((v0 + v) * stride));
        mul(w, r, (r + c).min(w.rows), &x[..m], &o[..m]);
    });
}
#[cfg(test)]
mod test {
    use super::*;
    fn noise() -> impl FnMut() -> u32 { let mut r = 7u32; move || { r = r.wrapping_mul(1664525).wrapping_add(1013904223); r >> 16 } }
    /// Both kinds against plain sums, their extremes among them, and the same bits for any number of vectors.
    #[test]
    fn blocks_of_32() {
        let mut r = noise();
        let (rows, cols) = (23, 768);
        for ty in [MXFP4, Q8] {
            let bb = bytes(ty);
            let mut d: Vec<u8> = (0..rows * cols / 32 * bb).map(|_| r() as u8).collect();
            for (i, b) in d.chunks_exact_mut(bb).enumerate() {
                if ty == MXFP4 { b[0] = 120 + (r() % 12) as u8; if i < 24 { b[1..].fill(0x77); } else if i < 48 { b[1..].fill(0xff); } }
                else { b[0] = r() as u8; b[1] = 0x20 + (r() % 8) as u8; if i < 24 { b[2..].fill(127); } else if i < 48 { b[2..].fill(0x80); } }
            }
            let w = B32 { p: d.as_ptr(), ty, rows, cols };
            let x: Vec<f32> = (0..9 * cols).map(|i| if i < cols { 1.0 } else { (r() as f32 - 32768.0) / 9000.0 }).collect();
            let xs = Xs::new(9, cols);
            (0..9).for_each(|v| unsafe { xs.put(v, x[v * cols..].as_ptr(), cols) });
            let mut first = vec![0f32; 9 * rows];
            for n in 1..=9 {
                let mut y = vec![0f32; 9 * rows];
                let v: Vec<X> = (0..n).map(|v| xs.at(v)).collect();
                let o: Vec<*mut f32> = (0..n).map(|v| unsafe { y.as_mut_ptr().add(v * rows) }).collect();
                unsafe { mul(&w, 0, rows, &v, &o) };
                for v in 0..n { for i in 0..rows {
                    let mut f = vec![0f32; cols];
                    row(&w, i, &mut f);
                    let (mut z, mut t) = (0f64, 0f64);
                    for c in 0..cols { let k = f[c] as f64 * unsafe { *xs.at(v).q.add(c) as f64 * *xs.at(v).s.add(c / 32) as f64 }; z += k; t += k.abs(); }
                    let g = y[v * rows + i];
                    assert!((g as f64 - z).abs() <= 2e-6 * t + 1e-9, "type {ty}, {n} vectors, row {i}: {g} {z}");
                    if n == 1 || v == n - 1 { first[v * rows + i] = g; } else { assert_eq!(first[v * rows + i].to_bits(), g.to_bits()); }
                } }
            }
        }
    }
}
