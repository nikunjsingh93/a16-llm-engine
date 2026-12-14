//! The kernels in AVX2, for processors without its dot products (Zen 3).
//!
//! VPMADDUBSW multiplies unsigned by signed bytes and adds pairs into 16 bits. K-quant weights are unsigned and small, so
//! several steps fit into the 16-bit sums before they are widened. Dense weights are signed: the vector's signs move over
//! to them (VPSIGNB), and each step is widened. The sums are the exact integers the ARM kernels form.
//!
//! Vectors are read as plain rows, 1 to 4 at a time, however many tokens a pass has: so reading and writing round alike.
use super::*;
use std::arch::x86_64::*;

/// whether `mul` reads vectors packed in groups of 16
pub const PACKED: bool = false;

/// int8 rows of `cols` from v on, n of them, and their scales (a pass's activations, or a part of them).
#[derive(Clone, Copy)]
pub struct Pk { pub v: Vx, pub cols: usize, pub n: usize }
unsafe impl Sync for Pk {}
impl Pk {
    unsafe fn at(&self, i: usize) -> Vx { unsafe {
        let (c, s, v) = (i * self.cols, i * segs(self.cols), &self.v);
        let mut o = Vx { q: v.q.add(c), s: v.s.add(s), b: v.b.add(c / 16), ..*v };
        if !v.q2.is_null() { (o.q2, o.s2, o.b2) = (v.q2.add(c), v.s2.add(s), v.b2.add(c / 16)); }
        o
    } }
}
/// the most vectors `mul` is given at once
const MOST: usize = 64;

/// Adds the integer sums times the rows' scales and the vector's to 16 rows' results (or begins them).
#[inline(always)]
unsafe fn fold(a: [__m256i; 2], rs: *const f32, s: f32, y: *mut f32, first: bool) { unsafe {
    for k in 0..2 {
        let f = if first { _mm256_setzero_ps() } else { _mm256_loadu_ps(y.add(k * 8)) };
        let t = _mm256_mul_ps(_mm256_cvtepi32_ps(a[k]), _mm256_loadu_ps(rs.add(k * 8)));
        _mm256_storeu_ps(y.add(k * 8), _mm256_fmadd_ps(t, _mm256_set1_ps(s), f));
    }
} }
#[inline(always)]
unsafe fn four(x: *const i8) -> __m256i { unsafe { _mm256_set1_epi32((x as *const i32).read_unaligned()) } }

/// 16 rows of a dense matrix, one segment of their columns, times NV vectors.
unsafe fn w8_seg<const NV: usize>(w: *const i8, steps: usize, rs: *const f32, x: &[*const i8; 4], s: &[f32; 4], y: &[*mut f32; 4], first: bool) { unsafe {
    let one = _mm256_set1_epi16(1);
    let mut a = [[_mm256_setzero_si256(); 2]; NV];
    for c in 0..steps {
        let p = w.add(c * 64) as *const __m256i;
        let (w0, w1) = (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
        for v in 0..NV {
            let t = four(x[v].add(c * 4));
            let u = _mm256_abs_epi8(t);
            a[v][0] = _mm256_add_epi32(a[v][0], _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(w0, t)), one));
            a[v][1] = _mm256_add_epi32(a[v][1], _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_sign_epi8(w1, t)), one));
        }
    }
    for v in 0..NV { fold(a[v], rs, s[v], y[v], first); }
} }

/// One segment of 16 rows of K-quants, unpacked: a byte a weight, with the steps' multipliers and offsets widened. The
/// rows lie as the packed nibbles give them: 0-3 and 8-11, then 4-7 and 12-15.
#[repr(align(64))]
struct Un { w: [u8; 8192], m: [[i32; 16]; 32], o: [[i32; 16]; 16] }
unsafe fn unpack<const B: usize>(p: *const u8, blocks: usize, un: *mut Un) { unsafe {
    let f = _mm256_set1_epi8(15);
    let turn = |v: __m256i, w: __m256i, o: *mut i32| {
        _mm256_storeu_si256(o as *mut __m256i, _mm256_permute2x128_si256::<0x20>(v, w));
        _mm256_storeu_si256(o.add(8) as *mut __m256i, _mm256_permute2x128_si256::<0x31>(v, w));
    };
    for b in 0..blocks {
        let p = p.add(b * sub_bytes(B));
        let (nib, ext) = (p.add(if B == 6 { 32 } else { 48 }), p.add(if B == 6 { 288 } else { 304 }));
        let eight = |p: *const u8| _mm_loadl_epi64(p as *const __m128i);
        if B == 6 {
            for h in 0..2 {
                let m = |i: usize| _mm256_cvtepi8_epi32(eight(p.add(h * 16 + i)));
                turn(m(0), m(8), (*un).m[b * 2 + h].as_mut_ptr());
            }
        } else {
            let m = |i: usize| _mm256_cvtepu8_epi32(eight(p.add(i)));
            turn(m(0), m(8), (*un).m[b].as_mut_ptr());
            let o = |i: usize| _mm256_cvtepi16_epi32(_mm_loadu_si128(p.add(16 + i * 2) as *const __m128i));
            turn(o(0), o(8), (*un).o[b].as_mut_ptr());
        }
        for c in 0..8 {
            let v = _mm256_loadu_si256(nib.add(c * 32) as *const __m256i);
            let (mut l, mut h) = (_mm256_and_si256(v, f), _mm256_and_si256(_mm256_srli_epi16::<4>(v), f));
            if B == 5 {
                let e = _mm256_set1_epi64x((ext.add(c * 8) as *const i64).read_unaligned());
                let bit = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
                let ix = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5);
                let set = |ix| {
                    let t = _mm256_and_si256(_mm256_shuffle_epi8(e, ix), bit);
                    _mm256_and_si256(_mm256_cmpeq_epi8(t, bit), _mm256_set1_epi8(16))
                };
                l = _mm256_or_si256(l, set(ix));
                h = _mm256_or_si256(h, set(_mm256_add_epi8(ix, _mm256_set1_epi8(2))));
            } else if B == 6 {
                let e = _mm256_broadcastsi128_si256(_mm_loadu_si128(ext.add(c * 16) as *const __m128i));
                let k = _mm256_set1_epi8(0x30);
                l = _mm256_or_si256(l, _mm256_and_si256(_mm256_sllv_epi32(e, _mm256_setr_epi32(4, 4, 4, 4, 0, 0, 0, 0)), k));
                let t = _mm256_srlv_epi32(_mm256_sllv_epi32(e, _mm256_setr_epi32(2, 2, 2, 2, 0, 0, 0, 0)), _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2));
                h = _mm256_or_si256(h, _mm256_and_si256(t, k));
            }
            let d = (*un).w.as_mut_ptr().add((b * 8 + c) * 64) as *mut __m256i;
            _mm256_store_si256(d, l);
            _mm256_store_si256(d.add(1), h);
        }
    }
} }
/// An unpacked segment times NV vectors; bs holds each vector's sums of 16.
#[allow(clippy::too_many_arguments)]
unsafe fn kq_seg<const B: usize, const NV: usize>(un: &Un, blocks: usize, rs: *const f32, x: &[*const i8; 4], bs: &[*const i32; 4], s: &[f32; 4], y: &[*mut f32; 4], first: bool) { unsafe {
    let (z, one) = (_mm256_setzero_si256(), _mm256_set1_epi16(1));
    let at = |p: &[i32; 16], k: usize| _mm256_loadu_si256(p.as_ptr().add(k * 8) as *const __m256i);
    // how many steps' pairs of products fit 16 bits: 2 x 127 x 15, 31 or 63 each
    let run = match B { 4 => 8, 5 => 4, _ => 2 };
    let mut tot = [[z; 2]; NV];
    for b in 0..blocks {
        let mut acc = [[z; 2]; NV];
        for g in 0..8 / run {
            let mut a = [[z; 2]; NV];
            for c in g * run..g * run + run {
                let p = un.w.as_ptr().add((b * 8 + c) * 64) as *const __m256i;
                let (w0, w1) = (_mm256_load_si256(p), _mm256_load_si256(p.add(1)));
                for v in 0..NV {
                    let t = four(x[v].add(b * 32 + c * 4));
                    a[v][0] = _mm256_add_epi16(a[v][0], _mm256_maddubs_epi16(w0, t));
                    a[v][1] = _mm256_add_epi16(a[v][1], _mm256_maddubs_epi16(w1, t));
                }
            }
            for v in 0..NV { for k in 0..2 { acc[v][k] = _mm256_add_epi32(acc[v][k], _mm256_madd_epi16(a[v][k], one)); } }
            if B == 6 && g % 2 == 1 {
                let m = &un.m[b * 2 + g / 2];
                for v in 0..NV {
                    let o = _mm256_set1_epi32(32 * *bs[v].add(b * 2 + g / 2));
                    for k in 0..2 { tot[v][k] = _mm256_add_epi32(tot[v][k], _mm256_mullo_epi32(_mm256_sub_epi32(acc[v][k], o), at(m, k))); }
                    acc[v] = [z; 2];
                }
            }
        }
        if B != 6 {
            for v in 0..NV {
                let o = _mm256_set1_epi32(*bs[v].add(b * 2) + *bs[v].add(b * 2 + 1));
                for k in 0..2 {
                    let t = _mm256_sub_epi32(_mm256_mullo_epi32(acc[v][k], at(&un.m[b], k)), _mm256_mullo_epi32(at(&un.o[b], k), o));
                    tot[v][k] = _mm256_add_epi32(tot[v][k], t);
                }
            }
        }
    }
    for v in 0..NV {
        let [a, b] = tot[v];
        fold([_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b)], rs, s[v], y[v], first);
    }
} }

/// Calls f with up to four vectors at a time: how many, where their columns from c0 on are, their sums and scales for
/// segment g, and whether it is their second plane.
#[inline(always)]
unsafe fn fours(x: &[Vx], g: usize, c0: usize, mut f: impl FnMut(usize, usize, &[*const i8; 4], &[*const i32; 4], &[f32; 4], bool)) { unsafe {
    let two = !x[0].q2.is_null();
    for v0 in (0..x.len()).step_by(4) {
        let n = (x.len() - v0).min(4);
        for second in [false, true] {
            if second && !two { break; }
            let (mut q, mut b, mut s) = ([std::ptr::null(); 4], [std::ptr::null(); 4], [0f32; 4]);
            for v in 0..n {
                let y = &x[v0 + v];
                let (yq, yb, ys) = if second { (y.q2, y.b2, y.s2) } else { (y.q, y.b, y.s) };
                (q[v], b[v], s[v]) = (yq.add(c0), yb.wrapping_add(c0 / 16), *ys.add(g));
            }
            f(v0, n, &q, &b, &s, second);
        }
    }
} }
/// Panels a..b of a dense matrix times the vectors; y[v] is vector v's whole output.
pub unsafe fn w8_vec(w: &W8, a: usize, b: usize, x: &[Vx], y: &[*mut f32]) { unsafe { w8_rows(Pan { p: w.p, cols: w.cols, rs: w.rs.as_ptr() }, a, b, x, y) } }
unsafe fn w8_rows(w: Pan, a: usize, b: usize, x: &[Vx], y: &[*mut f32]) { unsafe {
    let (c, ns) = (seg(w.cols), segs(w.cols));
    for p in a..b { for g in 0..ns {
        let (wp, rs) = (w.p.add(p * 16 * w.cols + g * c * 16), w.rs.add((p * ns + g) * 16));
        fours(x, g, g * c, |v0, n, q, _, s, second| {
            let mut o = [std::ptr::null_mut(); 4];
            for v in 0..n { o[v] = y[v0 + v].wrapping_add(p * 16); }
            let first = g == 0 && !second;
            match n {
                1 => w8_seg::<1>(wp, c / 4, rs, q, s, &o, first), 2 => w8_seg::<2>(wp, c / 4, rs, q, s, &o, first),
                3 => w8_seg::<3>(wp, c / 4, rs, q, s, &o, first), _ => w8_seg::<4>(wp, c / 4, rs, q, s, &o, first),
            }
        });
    } }
} }
/// Panels a..b of expert e times the vectors.
pub unsafe fn kq_vec(w: &Kq, e: usize, a: usize, b: usize, x: &[Vx], y: &[*mut f32]) { unsafe {
    match w.bits { 4 => kq_rows::<4>(w, e, a, b, x, y), 5 => kq_rows::<5>(w, e, a, b, x, y), _ => kq_rows::<6>(w, e, a, b, x, y) }
} }
unsafe fn kq_rows<const B: usize>(w: &Kq, e: usize, a: usize, b: usize, x: &[Vx], y: &[*mut f32]) { unsafe {
    let (c, ns) = (seg(w.cols), segs(w.cols));
    let k = c / 32;
    let mut un = std::mem::MaybeUninit::<Un>::uninit();
    for p in a..b { for g in 0..ns {
        let wp = w.p.add(e * w.stride + (p * ns + g) * k * sub_bytes(B)) as *const u8;
        let rs = w.rs.as_ptr().add((e * w.rows + p * 16) * ns + g * 16);
        unpack::<B>(wp, k, un.as_mut_ptr());
        let un = &*un.as_ptr();
        fours(x, g, g * c, |v0, n, q, bs, s, second| {
            let mut o = [std::ptr::null_mut(); 4];
            for v in 0..n { o[v] = y[v0 + v].wrapping_add(p * 16); }
            let first = g == 0 && !second;
            match n {
                1 => kq_seg::<B, 1>(un, k, rs, q, bs, s, &o, first), 2 => kq_seg::<B, 2>(un, k, rs, q, bs, s, &o, first),
                3 => kq_seg::<B, 3>(un, k, rs, q, bs, s, &o, first), _ => kq_seg::<B, 4>(un, k, rs, q, bs, s, &o, first),
            }
        });
    } }
} }
/// Rows r0..r1 (multiples of 16) times the vectors; row r of vector v goes to y[v stride + r - r0].
pub unsafe fn mul(_: bool, w: Pan, r0: usize, r1: usize, x: Pk, y: *mut f32, stride: usize) { unsafe {
    assert!(x.n <= MOST);
    let v: [Vx; MOST] = std::array::from_fn(|i| if i < x.n { x.at(i) } else { x.v });
    let o: [*mut f32; MOST] = std::array::from_fn(|i| y.wrapping_add(i * stride).wrapping_sub(r0));
    w8_rows(w, r0 / 16, r1 / 16, &v[..x.n], &o[..x.n]);
} }

/// the sum of 16 int8
#[inline(always)]
unsafe fn sum16(v: __m128i) -> i32 { unsafe {
    let t = _mm_sad_epu8(_mm_xor_si128(v, _mm_set1_epi8(-128)), _mm_setzero_si128());
    _mm_cvtsi128_si32(_mm_add_epi64(t, _mm_unpackhi_epi64(t, t))) - 2048
} }
/// 16 int32 as int8
#[inline(always)]
unsafe fn narrow(a: __m256i, b: __m256i) -> __m128i { unsafe {
    let t = _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(a, b));
    _mm_packs_epi16(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t))
} }
/// The second plane: what the first one's rounding left of x, in steps of s / 254.
pub unsafe fn quant2(x: *const f32, n: usize, q: *const i8, s: *const f32, q2: *mut i8, s2: *mut f32, bs: Option<*mut i32>) { unsafe {
    let sg = seg(n);
    for i in (0..n).step_by(16) {
        let s = *s.add(i / sg);
        let k = _mm256_set1_ps(if s > 0.0 { 254.0 / s } else { 0.0 });
        if i % sg == 0 { *s2.add(i / sg) = s / 254.0; }
        let c = |j: usize| {
            let w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q.add(i + j) as *const __m128i)));
            _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_fnmadd_ps(w, _mm256_set1_ps(s), _mm256_loadu_ps(x.add(i + j))), k))
        };
        let v = narrow(c(0), c(8));
        _mm_storeu_si128(q2.add(i) as *mut __m128i, v);
        if let Some(b) = bs { *b.add(i / 16) = sum16(v); }
    }
} }
/// Symmetric int8, a scale per SEG values (to s), and the sums of 16 when asked for.
pub unsafe fn quant(x: *const f32, n: usize, q: *mut i8, s: *mut f32, bs: Option<*mut i32>) { unsafe {
    let (sg, no) = (seg(n), _mm256_set1_ps(-0.0));
    for g in 0..n / sg {
        let (x, q) = (x.add(g * sg), q.add(g * sg));
        let mut m = [_mm256_setzero_ps(); 2];
        for i in (0..sg).step_by(16) { for j in 0..2 { m[j] = _mm256_max_ps(m[j], _mm256_andnot_ps(no, _mm256_loadu_ps(x.add(i + 8 * j)))); } }
        let m = _mm256_max_ps(m[0], m[1]);
        let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let mx = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<1>(m, m)));
        let inv = _mm256_set1_ps(if mx > 0.0 { 127.0 / mx } else { 0.0 });
        for i in (0..sg).step_by(16) {
            let c = |j: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x.add(i + j)), inv));
            let v = narrow(c(0), c(8));
            _mm_storeu_si128(q.add(i) as *mut __m128i, v);
            if let Some(b) = bs { *b.add((g * sg + i) / 16) = sum16(v); }
        }
        *s.add(g) = mx / 127.0;
    }
} }

#[inline(always)]
pub unsafe fn exp8(x: __m256) -> __m256 { unsafe {
    let x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0)), _mm256_set1_ps(-87.0));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_145_75), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428_606_8e-6), r);
    let mut p = _mm256_set1_ps(1.987_569_1e-4 * 7.0);
    for c in [8.333_333e-3, 4.166_666_6e-2, 1.666_666_7e-1, 0.5, 1.0, 1.0] { p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c)); }
    _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32::<23>(_mm256_cvtps_epi32(n))))
} }
#[inline(always)]
pub unsafe fn sig8(x: __m256) -> __m256 { unsafe {
    let o = _mm256_set1_ps(1.0);
    _mm256_div_ps(o, _mm256_add_ps(o, exp8(_mm256_xor_ps(x, _mm256_set1_ps(-0.0)))))
} }
#[inline(always)]
pub unsafe fn ld(p: *const f32) -> __m256 { unsafe { _mm256_loadu_ps(p) } }
#[inline(always)]
pub unsafe fn st(p: *mut f32, v: __m256) { unsafe { _mm256_storeu_ps(p, v) } }
/// The sum of four numbers, by pairs.
#[inline(always)]
pub unsafe fn sum4(v: __m128) -> f32 { unsafe { let t = _mm_hadd_ps(v, v); _mm_cvtss_f32(_mm_hadd_ps(t, t)) } }
#[inline(always)]
pub unsafe fn halves(v: __m256) -> (__m128, __m128) { unsafe { (_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v)) } }

/// x = silu(k x)
pub unsafe fn silu(x: *mut f32, n: usize, k: f32) { unsafe {
    for i in (0..n).step_by(8) { let v = _mm256_mul_ps(ld(x.add(i)), _mm256_set1_ps(k)); st(x.add(i), _mm256_mul_ps(v, sig8(v))); }
} }
/// g = silu(g) u
pub unsafe fn silu_mul(g: *mut f32, u: *const f32, n: usize) { unsafe {
    for i in (0..n).step_by(8) { let v = ld(g.add(i)); st(g.add(i), _mm256_mul_ps(_mm256_mul_ps(v, sig8(v)), ld(u.add(i)))); }
} }
/// x *= sigmoid(g)
pub unsafe fn sig_mul(x: *mut f32, g: *const f32, n: usize) { unsafe {
    for i in (0..n).step_by(8) { st(x.add(i), _mm256_mul_ps(ld(x.add(i)), sig8(ld(g.add(i))))); }
} }
pub unsafe fn axpy(y: *mut f32, a: f32, x: *const f32, n: usize) { unsafe {
    let a = _mm256_set1_ps(a);
    for i in (0..n).step_by(8) { st(y.add(i), _mm256_fmadd_ps(ld(x.add(i)), a, ld(y.add(i)))); }
} }
/// (the order of the sums is the ARM kernel's)
pub unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 { unsafe {
    let mut s = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n { for j in 0..4 { s[j] = _mm256_fmadd_ps(ld(a.add(i + 8 * j)), ld(b.add(i + 8 * j)), s[j]); } i += 32; }
    let (l, h) = halves(s[0]);
    let mut t = _mm_add_ps(l, h);
    for v in &s[1..] { let (l, h) = halves(*v); t = _mm_add_ps(_mm_add_ps(t, l), h); }
    let mut t = sum4(t);
    while i < n { t += *a.add(i) * *b.add(i); i += 1; }
    t
} }
/// o[v][r] = the product of a's rows r0..r1 with x's rows 0..n (f32, cols wide), four rows by two.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm(a: *const f32, cols: usize, r0: usize, r1: usize, x: *const f32, n: usize, o: *mut f32, stride: usize) { unsafe {
    for v in (0..n).step_by(2) {
        let nv = (n - v).min(2);
        for r in (r0..r1).step_by(4) {
            let mut s = [[_mm256_setzero_ps(); 4]; 2];
            for c in (0..cols).step_by(8) {
                for j in 0..nv {
                    let y = ld(x.add((v + j) * cols + c));
                    for i in 0..4 { s[j][i] = _mm256_fmadd_ps(y, ld(a.add((r + i) * cols + c)), s[j][i]); }
                }
            }
            for j in 0..nv {
                let t = _mm256_hadd_ps(_mm256_hadd_ps(s[j][0], s[j][1]), _mm256_hadd_ps(s[j][2], s[j][3]));
                let (l, h) = halves(t);
                _mm_storeu_ps(o.add((v + j) * stride + r), _mm_add_ps(l, h));
            }
        }
    }
} }
/// out = x w / rms(x)
pub unsafe fn rms(out: *mut f32, x: *const f32, w: *const f32, n: usize) { unsafe {
    let s = _mm256_set1_ps(1.0 / (dot(x, x, n) / n as f32 + 1e-6).sqrt());
    for i in (0..n).step_by(8) { st(out.add(i), _mm256_mul_ps(_mm256_mul_ps(ld(x.add(i)), s), ld(w.add(i)))); }
} }
/// One gated DeltaNet step over `rows` rows of a head's 128-wide state: S = alpha S + beta (v - alpha S k) k', o = S q / sqrt(128).
/// The base state is read from `s` and the new one written to `d` (they may be the same).
#[allow(clippy::too_many_arguments)]
pub unsafe fn delta(s: *const f32, d: *mut f32, rows: usize, q: *const f32, k: *const f32, v: *const f32, alpha: f32, beta: f32, o: *mut f32) { unsafe {
    let kq = dot(k, q, 128);
    let sc = 1.0 / 128f32.sqrt();
    let al = _mm256_set1_ps(alpha);
    for r in 0..rows {
        let (a, b) = (s.add(r * 128), d.add(r * 128));
        let (mut sk, mut sq) = ([_mm256_setzero_ps(); 4], [_mm256_setzero_ps(); 4]);
        for i in (0..128).step_by(32) { for j in 0..4 {
            let x = ld(a.add(i + 8 * j));
            sk[j] = _mm256_fmadd_ps(x, ld(k.add(i + 8 * j)), sk[j]);
            sq[j] = _mm256_fmadd_ps(x, ld(q.add(i + 8 * j)), sq[j]);
        } }
        let sum = |s: [__m256; 4]| {
            let p = s.map(|v| { let (l, h) = halves(v); _mm_add_ps(l, h) });
            sum4(_mm_add_ps(_mm_add_ps(p[0], p[1]), _mm_add_ps(p[2], p[3])))
        };
        let e = (*v.add(r) - alpha * sum(sk)) * beta;
        let ev = _mm256_set1_ps(e);
        for i in (0..128).step_by(8) { st(b.add(i), _mm256_fmadd_ps(ld(k.add(i)), ev, _mm256_mul_ps(ld(a.add(i)), al))); }
        *o.add(r) = (alpha * sum(sq) + e * kq) * sc;
    }
} }
/// y = silu of the 4-tap convolution of the rows a with the taps w (`ws` apart), n channels.
pub unsafe fn taps4(a: [*const f32; 4], w: *const f32, ws: usize, y: *mut f32, n: usize) { unsafe {
    for c in (0..n).step_by(8) {
        let mut s = _mm256_mul_ps(ld(a[0].add(c)), ld(w.add(c)));
        for k in 1..4 { s = _mm256_fmadd_ps(ld(a[k].add(c)), ld(w.add(k * ws + c)), s); }
        st(y.add(c), _mm256_mul_ps(s, sig8(s)));
    }
} }
/// o = the mean of the four streams x (`xs` apart), each times the sigmoid of its gate (`gs` apart), w positions.
pub unsafe fn gate4(x: *const f32, xs: usize, g: *const f32, gs: usize, o: *mut f32, w: usize) { unsafe {
    for i in (0..w).step_by(8) {
        let mut a = _mm256_setzero_ps();
        for s in 0..4 { a = _mm256_fmadd_ps(ld(x.add(s * xs + i)), sig8(ld(g.add(s * gs + i))), a); }
        st(o.add(i), _mm256_mul_ps(a, _mm256_set1_ps(0.25)));
    }
} }
/// r += k + silu(the 4-tap convolution of the rows x with the taps w), n channels; a null row is all zeros.
pub unsafe fn ngram_add(r: *mut f32, k: *const f32, x: [*const f32; 4], w: *const f32, n: usize) { unsafe {
    for c in (0..n).step_by(8) {
        let mut a = _mm256_setzero_ps();
        for j in 0..4 {
            let x = if x[j].is_null() { _mm256_setzero_ps() } else { ld(x[j].add(c)) };
            a = _mm256_fmadd_ps(x, ld(w.add(j * n + c)), a);
        }
        let y = _mm256_add_ps(ld(k.add(c)), _mm256_mul_ps(a, sig8(a)));
        st(r.add(c), _mm256_add_ps(ld(r.add(c)), y));
    }
} }
pub unsafe fn to_f16(d: *mut u16, s: *const f32, n: usize) { unsafe {
    for i in (0..n).step_by(8) { _mm_storeu_si128(d.add(i) as *mut __m128i, _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(ld(s.add(i)))); }
} }
/// The sum of exp(x - mx).
pub unsafe fn sum_exp(l: &[f32], mx: f32) -> f32 { unsafe {
    let mut s = _mm256_setzero_ps();
    for c in l.chunks_exact(8) { s = _mm256_add_ps(s, exp8(_mm256_sub_ps(ld(c.as_ptr()), _mm256_set1_ps(mx)))); }
    let (l, h) = halves(s);
    sum4(_mm_add_ps(l, h))
} }
#[cfg(test)]
mod test {
    use super::*;
    fn noise() -> impl FnMut() -> u32 {
        let mut r = 1u32;
        move || { r = r.wrapping_mul(1664525).wrapping_add(1013904223); r >> 16 }
    }
    /// n rows of int8 at their extremes and between, with scales and sums, in two planes.
    struct Rows { q: Vec<i8>, s: Vec<f32>, b: Vec<i32>, c: usize }
    impl Rows {
        fn new(n: usize, c: usize, r: &mut impl FnMut() -> u32) -> Rows {
            let q: Vec<i8> = (0..n * c).map(|i| match (i / c) % 3 { 0 => 127, 1 => -127, _ => (r() % 255) as i32 as i16 as i8 }).map(|x: i8| x.max(-127)).collect();
            let b = q.chunks(16).map(|x| x.iter().map(|&x| x as i32).sum()).collect();
            Rows { q, s: (0..n * segs(c)).map(|_| r() as f32 / 65536.0 + 0.1).collect(), b, c }
        }
        fn vx(&self, i: usize) -> Vx {
            let n = std::ptr::null();
            Vx { q: self.q[i * self.c..].as_ptr(), s: self.s[i * segs(self.c)..].as_ptr(), b: self.b[i * self.c / 16..].as_ptr(), q2: n, s2: std::ptr::null(), b2: std::ptr::null() }
        }
    }
    /// Both matrix kernels against plain sums, 1 to 7 vectors at a time, weights at their extremes among them.
    #[test]
    fn products() {
        let mut r = noise();
        for c in [256, 512, 2048] {
            let x = Rows::new(7, c, &mut r);
            let w = W8::new(32, c);
            let wi: Vec<i32> = (0..32 * c).map(|i| if i / c < 2 { 127 - 254 * (i / c) as i32 } else { (r() % 255) as i32 - 127 }).collect();
            for (i, &v) in wi.iter().enumerate() {
                let (row, col) = (i / c, i % c);
                unsafe { *w.p.add(row / 16 * 16 * c + row % 16 * 4 + col / 4 * 64 + col % 4) = v as i8 };
            }
            let rs: Vec<f32> = (0..32 * segs(c)).map(|_| r() as f32 / 65536.0).collect();
            let w = W8 { rs, ..w };
            let far = |y: &[f32], z: f64, t: f64| assert!((y[0] as f64 - z).abs() <= 1e-6 * t + 1e-9, "{} {z}", y[0]);
            for n in 1..8 {
                let mut y = vec![0f32; n * 32];
                let v: Vec<Vx> = (0..n).map(|i| x.vx(i)).collect();
                let o: Vec<*mut f32> = (0..n).map(|i| unsafe { y.as_mut_ptr().add(i * 32) }).collect();
                unsafe { w8_vec(&w, 0, 2, &v, &o) };
                for i in 0..n { for row in 0..32 {
                    let (mut z, mut t) = (0f64, 0f64);
                    for g in 0..segs(c) {
                        let s: i64 = (g * seg(c)..(g + 1) * seg(c)).map(|k| wi[row * c + k] as i64 * x.q[i * c + k] as i64).sum();
                        let k = w.rs[(row / 16 * segs(c) + g) * 16 + row % 16] as f64 * x.s[i * segs(c) + g] as f64;
                        z += s as f64 * k;
                        t += (s as f64 * k).abs();
                    }
                    far(&y[i * 32 + row..], z, t);
                } }
            }
            for bits in [4, 5, 6] {
                // (row 0 all at the top, row 1 all at the bottom)
                let top = (1u32 << bits) - 1;
                let q: Vec<u8> = (0..16 * c).map(|i| match i / c { 0 => top, 1 => 0, _ => r() % (top + 1) } as u8).collect();
                let st: Vec<f32> = (0..c).map(|i| { let s = r() as f32 / 65536.0 + 0.01; if bits == 6 && i % 3 == 0 { -s } else { s } }).collect();
                let of: Vec<f32> = st.iter().map(|s| if bits == 6 { 32.0 * s } else { s * (r() % 30) as f32 }).collect();
                // (K-quants of 4 and 5 bits have a step for every 32 columns)
                let pair = |v: Vec<f32>| if bits == 6 { v } else { (0..v.len()).map(|i| v[i / 2 * 2]).collect::<Vec<_>>() };
                let (st, of) = (pair(st), pair(of));
                let w = Kq::new(bits, 16, c, 1);
                unsafe { w.set_panel(0, 0, &q, &st, &of) };
                for n in 1..8 {
                    let mut y = vec![0f32; n * 16];
                    let v: Vec<Vx> = (0..n).map(|i| x.vx(i)).collect();
                    let o: Vec<*mut f32> = (0..n).map(|i| unsafe { y.as_mut_ptr().add(i * 16) }).collect();
                    unsafe { kq_vec(&w, 0, 0, 1, &v, &o) };
                    for i in 0..n { for row in 0..16 {
                        let (mut z, mut t) = (0f64, 0f64);
                        for g in 0..segs(c) {
                            let rs = w.rs[g * 16 + row];
                            let s: i64 = (g * seg(c)..(g + 1) * seg(c)).map(|k| {
                                let j = row * (c / 16) + k / 16;
                                let (m, o) = ((st[j] / rs).round() as i64, if bits == 6 { 0 } else { (of[j] / rs).round() as i64 });
                                let w = if bits == 6 { m * (q[row * c + k] as i64 - 32) } else { m * q[row * c + k] as i64 - o };
                                w * x.q[i * c + k] as i64
                            }).sum();
                            let k = rs as f64 * x.s[i * segs(c) + g] as f64;
                            z += s as f64 * k;
                            t += (s as f64 * k).abs();
                        }
                        far(&y[i * 16 + row..], z, t);
                    } }
                }
            }
        }
    }
    #[test]
    fn rounding() {
        let mut r = noise();
        let x: Vec<f32> = (0..1024).map(|_| (r() as f32 - 32768.0) / 9000.0).collect();
        let (mut q, mut q2, mut s, mut s2, mut b) = (vec![0i8; 1024], vec![0i8; 1024], [0f32; 2], [0f32; 2], vec![0i32; 64]);
        unsafe {
            quant(x.as_ptr(), 1024, q.as_mut_ptr(), s.as_mut_ptr(), Some(b.as_mut_ptr()));
            quant2(x.as_ptr(), 1024, q.as_ptr(), s.as_ptr(), q2.as_mut_ptr(), s2.as_mut_ptr(), None);
        }
        for i in 0..1024 {
            let (a, c) = (q[i] as f32 * s[i / 512], q2[i] as f32 * s2[i / 512]);
            assert!((x[i] - a).abs() <= s[i / 512] * 0.501 && (x[i] - a - c).abs() <= s2[i / 512] * 0.6);
        }
        for i in 0..64 { assert_eq!(b[i], q[i * 16..i * 16 + 16].iter().map(|&x| x as i32).sum::<i32>()); }
        for i in -800..800 {
            let v = i as f32 / 10.0;
            let mut o = [0f32; 8];
            unsafe { st(o.as_mut_ptr(), exp8(_mm256_set1_ps(v))) };
            assert!((o[3] / v.exp() - 1.0).abs() < 3e-6, "{v} {}", o[3]);
        }
    }
}
