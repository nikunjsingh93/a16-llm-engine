//! Dense matrices in 4 bits with one step and one offset per 256 columns, as Muse Glimmer 1.5 was trained with: nothing is
//! rounded when they are laid out for this engine. ARM only.
//!
//! Two ways to multiply. `few` (up to 32 vectors: writing) takes the 4-bit integers as they are, so every vector gets the
//! same bits whatever else is in the pass and whichever core does it. `many` (reading) makes each strip int8 first, with one
//! scale per row and part, which leaves far fewer sums to scale.
use crate::gguf::{Gguf, krow};
use crate::load::{P, each_par};
use crate::pool::Th;
use std::arch::{aarch64::*, asm};
use std::mem::MaybeUninit;

/// Columns with a step and an offset of their own.
pub const G: usize = 256;
/// Bytes of 16 rows by 256 columns: 16 steps and 16 offsets in f16, then the integers.
pub const SB: usize = 64 + 2048;
/// The most vectors `few` takes.
pub const FEW: usize = 32;

/// The integers stand in the order SMMLA takes them: 8 columns at a time, two rows a register, two registers in 16 bytes.
pub struct Q4 {
    pub rows: usize,
    pub cols: usize,
    pub p: P<u8>,
}
/// How many groups of 256 columns share a scale of x (and of the rows in `many`): half of 6656, or of 4096.
pub fn part(cols: usize) -> usize {
    if cols.is_multiple_of(13 * G) { 13 } else { 8 }
}
pub fn parts(cols: usize) -> usize {
    cols / G / part(cols)
}

fn half(x: f32) -> u16 {
    let mut o = [0u16; 4];
    unsafe { crate::kern::to_f16(o.as_mut_ptr(), [x; 4].as_ptr(), 4) };
    o[0]
}
#[inline(always)]
unsafe fn ld_half(p: *const u16) -> [float32x4_t; 4] {
    unsafe {
        let mut o = [vdupq_n_f32(0.0); 4];
        for i in 0..4 {
            let x = vld1_u16(p.add(i * 4));
            let y: float32x4_t;
            asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) y, in(vreg) x, options(pure, nomem, nostack));
            o[i] = y;
        }
        o
    }
}
impl Q4 {
    pub fn new(rows: usize, cols: usize) -> Q4 {
        assert!(rows.is_multiple_of(16) && cols.is_multiple_of(part(cols) * G));
        Q4 { rows, cols, p: P::new(rows / 16 * cols / G * SB) }
    }
    /// Several Q4_K tensors with the same columns as one matrix, their rows one after another.
    pub fn open(g: &Gguf, names: &[&str]) -> Q4 {
        let ts: Vec<_> = names.iter().map(|n| g.tensor(n)).collect();
        let cols = ts[0].cols;
        let w = Q4::new(ts.iter().map(|t| t.rows).sum(), cols);
        let mut r0 = 0;
        for (t, n) in ts.iter().zip(names) {
            assert!(t.cols == cols && t.ty == 12 && t.rows % 16 == 0, "{n}: not a Q4_K matrix of this width");
            let (d, rb) = (g.data(t), cols / 256 * 144);
            each_par(t.rows / 16, |p| {
                let mut q = vec![0u8; 16 * cols];
                let (mut st, mut of) = (vec![0f32; cols], vec![0f32; cols]);
                let k = cols / 16;
                for r in 0..16 {
                    let s = &d[(p * 16 + r) * rb..][..rb];
                    krow(12, s, &mut q[r * cols..][..cols], &mut st[r * k..][..k], &mut of[r * k..][..k]);
                }
                unsafe { w.set(r0 / 16 + p, &q, &st, &of) };
            });
            r0 += t.rows;
        }
        w
    }
    pub fn bytes(&self) -> usize {
        self.rows / 16 * self.cols / G * SB
    }
    /// Panel p (16 rows) from its integers, and the steps and offsets of every 16 columns (the same over 256).
    unsafe fn set(&self, p: usize, q: &[u8], st: &[f32], of: &[f32]) {
        unsafe {
            let k = self.cols / 16;
            for s in 0..self.cols / G {
                let o = self.at(p, s);
                let h = o as *mut u16;
                for r in 0..16 {
                    let (a, b) = (&st[r * k + s * 16..][..16], &of[r * k + s * 16..][..16]);
                    assert!(a.iter().all(|x| *x == a[0]) && b.iter().all(|x| *x == b[0]), "steps differ within 256 columns");
                    let (ha, hb) = (half(a[0]), half(b[0]));
                    if crate::gguf::f16(hb) != b[0] || crate::gguf::f16(ha) != a[0] {
                        ODD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    *h.add(r) = ha;
                    *h.add(16 + r) = hb;
                }
                for c in 0..32 {
                    for i in 0..4 {
                        for j in 0..16 {
                            let v = |pair: usize| q[(pair * 2 + j / 8) * self.cols + s * G + c * 8 + j % 8];
                            *o.add(64 + c * 64 + i * 16 + j) = v(i * 2) | v(i * 2 + 1) << 4;
                        }
                    }
                }
            }
        }
    }
    #[inline(always)]
    fn at(&self, p: usize, s: usize) -> *mut u8 {
        self.p.at((p * (self.cols / G) + s) * SB)
    }
}
/// Steps and offsets that f16 does not hold exactly (counted while loading).
pub static ODD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Vectors in int8, in the orders the kernels take them.
pub struct Xq {
    cap: usize,
    wide: usize,
    /// pairs of vectors, 8 columns of each in turn (SMMLA)
    mm: P<i8>,
    /// groups of 16 vectors, 4 columns of each in turn (SMOPA)
    za: P<i8>,
    /// [vector][part]: scales; [vector][group]: sums of 256 columns
    xs: P<f32>,
    sum: P<f32>,
    /// for a check: the vectors as they were, and products without rounding
    full: Option<P<f32>>,
}
impl Xq {
    pub fn exact(&mut self) {
        self.full = Some(P::new(self.cap * self.wide));
    }
    pub fn is_exact(&self) -> bool {
        self.full.is_some()
    }
    /// Rows of panels p0..p1 times the n vectors, in f32: y(v)[row]. False where that is not asked for.
    pub unsafe fn plain(&self, w: &Q4, p0: usize, p1: usize, n: usize, y: Out) -> bool {
        let Some(x) = self.full else { return false };
        unsafe {
            let mut f = vec![0f32; 16 * w.cols];
            for p in p0..p1 {
                for s in 0..w.cols / G {
                    let m = w.at(p, s);
                    let h = std::slice::from_raw_parts(m as *const u16, 32);
                    for r in 0..16 {
                        let (d, o) = (crate::gguf::f16(h[r]), crate::gguf::f16(h[16 + r]));
                        for c in 0..G {
                            let b = *m.add(64 + c / 8 * 64 + r / 4 * 16 + r % 2 * 8 + c % 8);
                            f[r * w.cols + s * G + c] = d * (if r / 2 % 2 == 0 { b & 15 } else { b >> 4 }) as f32 - o;
                        }
                    }
                }
                let mut t = vec![0f32; n * 16];
                crate::kern::gemm(f.as_ptr(), w.cols, 0, 16, x.0, n, t.as_mut_ptr(), 16);
                for v in 0..n {
                    std::ptr::copy_nonoverlapping(t.as_ptr().add(v * 16), y(v).add(p * 16), 16);
                }
            }
        }
        true
    }
    pub fn new(cap: usize, wide: usize) -> Xq {
        let c = cap.div_ceil(32) * 32;
        Xq { cap: c, wide, mm: P::new(c * wide), za: P::new(c * wide), xs: P::new(c * wide / G), sum: P::new(c * wide / G), full: None }
    }
    /// Rounds the n vectors x(v), `cols` long, shared among the threads; for the matrix units too if `za`.
    pub fn set(&self, th: &Th, n: usize, cols: usize, za: bool, x: impl Fn(usize) -> *const f32) {
        assert!(n <= self.cap && cols <= self.wide);
        let np = parts(cols);
        if let Some(f) = self.full {
            return th.each(n, |v| unsafe { std::ptr::copy_nonoverlapping(x(v), f.at(v * cols), cols) });
        }
        th.each(n.div_ceil(2) * np, |i| unsafe { self.pair(i / np * 2, i % np, n, cols, &x) });
        if za {
            let gs = cols / G;
            th.each(n.div_ceil(16) * gs, |i| unsafe {
                let (g, s) = (i / gs * 16, i % gs);
                let o = self.za.at(g * cols + s * G * 16);
                for c in 0..32 {
                    // (a group short of vectors is filled up with zeros)
                    let r = std::array::from_fn(|j| {
                        if g + j * 2 < n { vld1q_s8(self.mm.at((g + j * 2) * cols + s * G * 2 + c * 16)) } else { vdupq_n_s8(0) }
                    });
                    turn(r, o.add(c * 128));
                }
            });
        }
    }
    /// Vectors v and v + 1, part p.
    unsafe fn pair(&self, v: usize, p: usize, n: usize, cols: usize, x: &impl Fn(usize) -> *const f32) {
        unsafe {
            let (gp, np) = (part(cols), parts(cols));
            let (c0, gs) = (p * gp * G, cols / G);
            let mut xp = [std::ptr::null(); 2];
            let mut inv = [0f32; 2];
            for j in 0..2.min(n - v) {
                xp[j] = x(v + j).add(c0);
                let mut m = [vdupq_n_f32(0.0); 4];
                for i in (0..gp * G).step_by(16) {
                    for k in 0..4 {
                        m[k] = vmaxq_f32(m[k], vabsq_f32(vld1q_f32(xp[j].add(i + 4 * k))));
                    }
                }
                let mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])));
                inv[j] = if mx > 0.0 { 127.0 / mx } else { 0.0 };
                *self.xs.at((v + j) * np + p) = mx / 127.0;
            }
            for s in 0..gp {
                let o = self.mm.at(v * cols + (c0 + s * G) * 2);
                let mut sum = [0; 2];
                for i in (0..G).step_by(16) {
                    let mut y = [vdupq_n_s8(0); 2];
                    for j in 0..2.min(n - v) {
                        let c = |k: usize| vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xp[j].add(s * G + i + 4 * k)), inv[j]));
                        let a = vcombine_s16(vmovn_s32(c(0)), vmovn_s32(c(1)));
                        y[j] = vcombine_s8(vmovn_s16(a), vmovn_s16(vcombine_s16(vmovn_s32(c(2)), vmovn_s32(c(3)))));
                        sum[j] += vaddlvq_s8(y[j]) as i32;
                    }
                    let (a, b) = (vreinterpretq_s64_s8(y[0]), vreinterpretq_s64_s8(y[1]));
                    vst1q_s8(o.add(i * 2), vreinterpretq_s8_s64(vzip1q_s64(a, b)));
                    vst1q_s8(o.add(i * 2 + 16), vreinterpretq_s8_s64(vzip2q_s64(a, b)));
                }
                for j in 0..2.min(n - v) {
                    *self.sum.at((v + j) * gs + p * gp + s) = sum[j] as f32;
                }
            }
        }
    }
}

/// Fetches a strip for the SME unit. (Without it, `few` is as fast for one vector and faster for more.)
#[inline(always)]
unsafe fn fetch(p: *const u8) {
    for i in (0..SB).step_by(64) {
        unsafe { asm!("prfm pldl1strm, [{0}]", in(reg) p.wrapping_add(i), options(nostack, readonly)) };
    }
}
#[inline(always)]
unsafe fn mmla(a: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
    let mut a = a;
    unsafe { asm!(".arch_extension i8mm", "smmla {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) a, in(vreg) w, in(vreg) x, options(pure, nomem, nostack)) };
    a
}
/// 16 bytes of 4-bit integers: the low ones, the high ones.
#[inline(always)]
unsafe fn two(w: *const u8) -> [int8x16_t; 2] {
    unsafe {
        let b = vld1q_u8(w);
        [vreinterpretq_s8_u8(vandq_u8(b, vdupq_n_u8(15))), vreinterpretq_s8_u8(vshrq_n_u8::<4>(b))]
    }
}
/// The sums of 16 rows' 4-bit integers (256 columns) with N pairs of vectors.
#[inline(always)]
unsafe fn sums4<const N: usize>(w: *const u8, x: [*const i8; N]) -> [[int32x4_t; 8]; N] {
    unsafe {
        let mut a = [[vdupq_n_s32(0); 8]; N];
        for c in 0..32 {
            let mut y = [vdupq_n_s8(0); N];
            for j in 0..N {
                y[j] = vld1q_s8(x[j].add(c * 16));
            }
            for i in 0..4 {
                let [l, h] = two(w.add(c * 64 + i * 16));
                for j in 0..N {
                    a[j][i * 2] = mmla(a[j][i * 2], l, y[j]);
                    a[j][i * 2 + 1] = mmla(a[j][i * 2 + 1], h, y[j]);
                }
            }
        }
        a
    }
}
/// The same from int8, `steps` times 8 columns, on top of a.
#[inline(always)]
unsafe fn sums8<const N: usize>(a: &mut [[int32x4_t; 8]; N], w: *const i8, steps: usize, x: [*const i8; N]) {
    unsafe {
        for c in 0..steps {
            let mut y = [vdupq_n_s8(0); N];
            for j in 0..N {
                y[j] = vld1q_s8(x[j].add(c * 16));
            }
            for i in 0..8 {
                let b = vld1q_s8(w.add(c * 128 + i * 16));
                for j in 0..N {
                    a[j][i] = mmla(a[j][i], b, y[j]);
                }
            }
        }
    }
}
/// 4 bits to int8, 16 rows by 256 columns, in the same order.
#[inline(always)]
unsafe fn open8(w: *const u8, o: *mut i8) {
    unsafe {
        for i in 0..128 {
            let [l, h] = two(w.add(i * 16));
            vst1q_s8(o.add(i * 32), l);
            vst1q_s8(o.add(i * 32 + 16), h);
        }
    }
}
/// Puts 16 rows by 8 columns of int8 in SMOPA's order: 4 columns of each row in turn.
#[inline(always)]
unsafe fn turn(w: [int8x16_t; 8], o: *mut i8) {
    unsafe {
        for i in 0..4 {
            let (a, b) = (vreinterpretq_s32_s8(w[i * 2]), vreinterpretq_s32_s8(w[i * 2 + 1]));
            vst1q_s8(o.add(i * 16), vreinterpretq_s8_s32(vuzp1q_s32(a, b)));
            vst1q_s8(o.add(64 + i * 16), vreinterpretq_s8_s32(vuzp2q_s32(a, b)));
        }
    }
}
unsafe fn open_za(w: *const u8, o: *mut i8) {
    unsafe {
        for c in 0..32 {
            let mut r = [vdupq_n_s8(0); 8];
            for i in 0..4 {
                [r[i * 2], r[i * 2 + 1]] = two(w.add(c * 64 + i * 16));
            }
            turn(r, o.add(c * 128));
        }
    }
}
/// One vector's sums of 16 rows, out of the 2 x 2 blocks SMMLA makes.
#[inline(always)]
unsafe fn row4(a: &[int32x4_t; 8], v: usize) -> [int32x4_t; 4] {
    unsafe {
        let mut o = [vdupq_n_s32(0); 4];
        for i in 0..4 {
            o[i] = if v == 0 { vuzp1q_s32(a[i * 2], a[i * 2 + 1]) } else { vuzp2q_s32(a[i * 2], a[i * 2 + 1]) };
        }
        o
    }
}
#[inline(always)]
unsafe fn ints(a: *const i32) -> [int32x4_t; 4] {
    unsafe { [vld1q_s32(a), vld1q_s32(a.add(4)), vld1q_s32(a.add(8)), vld1q_s32(a.add(12))] }
}
/// Where `few` puts its result: y(v) + row.
pub type Out<'a> = &'a (dyn Fn(usize) -> *mut f32 + Sync);
/// From how many vectors on the matrix units are worth their start.
pub static SME_FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(17);

/// Panels p0..p1 of w times the n vectors of x: y(v)[row]. `sme`: this thread has a matrix unit.
pub unsafe fn few(sme: bool, w: &Q4, p0: usize, p1: usize, x: &Xq, n: usize, y: Out) {
    unsafe {
        let mut p = p0;
        if sme && n >= SME_FROM.load(std::sync::atomic::Ordering::Relaxed) {
            while p + 4 <= p1 {
                few_za(w, p, x, n, y);
                p += 4;
            }
        }
        while p < p1 {
            few_mm(w, p, x, n, y);
            p += 1;
        }
    }
}
/// t += step * sum - offset * (the vector's sum)
#[inline(always)]
unsafe fn add_group(t: &mut [float32x4_t; 4], s: [int32x4_t; 4], d: &[float32x4_t; 4], o: &[float32x4_t; 4], b: f32) {
    for i in 0..4 {
        t[i] = unsafe { vfmsq_n_f32(vfmaq_f32(t[i], vcvtq_f32_s32(s[i]), d[i]), o[i], b) };
    }
}
unsafe fn few_mm(w: &Q4, p: usize, x: &Xq, n: usize, y: Out) {
    unsafe {
        let (gs, gp, np) = (w.cols / G, part(w.cols), parts(w.cols));
        let pairs = n.div_ceil(2);
        let wide = pairs > 3;
        let z = vdupq_n_f32(0.0);
        let mut f = [[z; 4]; FEW];
        let mut b = [MaybeUninit::<i8>::uninit(); 4096];
        let b = b.as_mut_ptr() as *mut i8;
        for q in 0..np {
            let mut t = [[z; 4]; FEW];
            for s in q * gp..(q + 1) * gp {
                let m = w.at(p, s);
                let (d, o) = (ld_half(m as *const u16), ld_half((m as *const u16).add(16)));
                if wide {
                    open8(m.add(64), b);
                }
                let mut j = 0;
                while j < pairs {
                    macro_rules! go {
                        ($k:literal) => {{
                            let xp: [*const i8; $k] = std::array::from_fn(|i| x.mm.at((j + i) * 2 * w.cols + s * G * 2) as *const i8);
                            let a = if wide {
                                let mut a = [[vdupq_n_s32(0); 8]; $k];
                                sums8::<$k>(&mut a, b, 32, xp);
                                a
                            } else {
                                sums4::<$k>(m.add(64), xp)
                            };
                            for i in 0..$k {
                                for h in 0..2 {
                                    let v = (j + i) * 2 + h;
                                    if v < n {
                                        add_group(&mut t[v], row4(&a[i], h), &d, &o, *x.sum.at(v * gs + s));
                                    }
                                }
                            }
                            j += $k;
                        }};
                    }
                    match pairs - j {
                        1 => go!(1),
                        2 | 4 => go!(2),
                        _ => go!(3),
                    }
                }
            }
            for v in 0..n {
                for i in 0..4 {
                    f[v][i] = vfmaq_n_f32(f[v][i], t[v][i], *x.xs.at(v * np + q));
                }
            }
        }
        for v in 0..n {
            let y = y(v).add(p * 16);
            for i in 0..4 {
                vst1q_f32(y.add(i * 4), f[v][i]);
            }
        }
    }
}
macro_rules! sme { ($($t:tt)*) => { asm!(".arch_extension sme", "smstart", "ptrue p0.b", $($t)*,
    out("x12") _, out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _,
    out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
    out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
    out("v30") _, out("v31") _, out("p0") _, out("p1") _,
    // smstart and smstop clear every predicate register, so p2 to p15 are lost too
    out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _, out("p8") _, out("p9") _,
    out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _, options(nostack)) } }
/// Groups of 256 columns a streaming section of `few` takes: their 64 rows in int8 fit the L1 cache.
const ZG: usize = 4;
#[repr(align(64))]
struct Strip([MaybeUninit<i8>; ZG * 4 * 4096]);
/// 64 rows on the matrix unit, 16 vectors at a time.
unsafe fn few_za(w: &Q4, p: usize, x: &Xq, n: usize, y: Out) {
    unsafe {
        let (gs, gp, np) = (w.cols / G, part(w.cols), parts(w.cols));
        let mut b = Strip([MaybeUninit::uninit(); ZG * 4 * 4096]);
        let b = b.0.as_mut_ptr() as *mut i8;
        let mut raw = [MaybeUninit::<i32>::uninit(); ZG * 1024];
        let raw = raw.as_mut_ptr() as *mut i32;
        let z = vdupq_n_f32(0.0);
        let mut f = [[[z; 4]; 4]; FEW];
        for q in 0..np {
            let mut t = [[[z; 4]; 4]; FEW];
            let end = (q + 1) * gp;
            for s0 in (q * gp..end).step_by(ZG) {
                let k = ZG.min(end - s0);
                let mut head = [[[z; 4]; 8]; ZG];
                for i in 0..4 {
                    for s in 0..k {
                        let m = w.at(p + i, s0 + s);
                        fetch(m.wrapping_add(ZG * SB));
                        open_za(m.add(64), b.add((i * ZG + s) * 4096));
                        head[s][i] = ld_half(m as *const u16);
                        head[s][4 + i] = ld_half((m as *const u16).add(16));
                    }
                }
                for g in 0..n.div_ceil(16) {
                    let nv = (n - g * 16).min(16);
                    let xp = x.za.at(g * 16 * w.cols + s0 * G * 16);
                    sme!("1:", "zero {{za}}", "mov {k}, #64",
                        "2:", "ld1b z0.b, p0/z, [{w0}]", "ld1b z1.b, p0/z, [{w1}]", "ld1b z2.b, p0/z, [{w2}]", "ld1b z3.b, p0/z, [{w3}]", "ld1b z5.b, p0/z, [{x0}]",
                        "smopa za0.s, p0/m, p0/m, z0.b, z5.b", "smopa za1.s, p0/m, p0/m, z1.b, z5.b",
                        "smopa za2.s, p0/m, p0/m, z2.b, z5.b", "smopa za3.s, p0/m, p0/m, z3.b, z5.b",
                        "add {w0}, {w0}, #64", "add {w1}, {w1}, #64", "add {w2}, {w2}, #64", "add {w3}, {w3}, #64", "add {x0}, {x0}, #64",
                        "subs {k}, {k}, #1", "b.ne 2b", "mov w12, #0", "mov {t}, {o}",
                        "3:", "st1w {{za0v.s[w12, 0]}}, p0, [{t}]", "st1w {{za1v.s[w12, 0]}}, p0, [{t}, {q1}, lsl #2]",
                        "st1w {{za2v.s[w12, 0]}}, p0, [{t}, {q2}, lsl #2]", "st1w {{za3v.s[w12, 0]}}, p0, [{t}, {q3}, lsl #2]",
                        "add {t}, {t}, #64", "add x12, x12, #1", "cmp x12, {n}", "b.lt 3b",
                        "add {o}, {o}, #4096", "subs {sg}, {sg}, #1", "b.ne 1b", "smstop",
                        w0 = inout(reg) b => _, w1 = inout(reg) b.add(ZG * 4096) => _, w2 = inout(reg) b.add(2 * ZG * 4096) => _,
                        w3 = inout(reg) b.add(3 * ZG * 4096) => _, x0 = inout(reg) xp => _, k = out(reg) _, t = out(reg) _,
                        o = inout(reg) raw => _, sg = inout(reg) k => _, n = in(reg) nv,
                        q1 = in(reg) 256usize, q2 = in(reg) 512usize, q3 = in(reg) 768usize);
                    for v in 0..nv {
                        for i in 0..4 {
                            for s in 0..k {
                                let a = ints(raw.add(s * 1024 + i * 256 + v * 16));
                                let sum = *x.sum.at((g * 16 + v) * gs + s0 + s);
                                add_group(&mut t[g * 16 + v][i], a, &head[s][i], &head[s][4 + i], sum);
                            }
                        }
                    }
                }
            }
            for v in 0..n {
                for i in 0..4 {
                    for j in 0..4 {
                        f[v][i][j] = vfmaq_n_f32(f[v][i][j], t[v][i][j], *x.xs.at(v * np + q));
                    }
                }
            }
        }
        for v in 0..n {
            for i in 0..4 {
                let y = y(v).add((p + i) * 16);
                for j in 0..4 {
                    vst1q_f32(y.add(j * 4), f[v][i][j]);
                }
            }
        }
    }
}

/// A thread's working memory for `many`.
pub struct Tmp {
    w: P<i8>,
    raw: P<i32>,
}
impl Tmp {
    pub fn new(most: usize) -> Tmp {
        Tmp { w: P::new(2 * 13 * 4096), raw: P::new(most.div_ceil(32) * 32 * 32) }
    }
}
/// Part q of panel p as int8 with one scale a row: in SMMLA's order, or SMOPA's.
unsafe fn open_part(w: &Q4, p: usize, q: usize, za: bool, o: *mut i8, rs: &mut [f32; 16]) {
    unsafe {
        let gp = part(w.cols);
        let mut m = [vdupq_n_f32(0.0); 4];
        for s in q * gp..(q + 1) * gp {
            let h = w.at(p, s) as *const u16;
            let (d, c) = (ld_half(h), ld_half(h.add(16)));
            for i in 0..4 {
                m[i] = vmaxq_f32(m[i], vmaxq_f32(vabsq_f32(c[i]), vabsq_f32(vfmsq_n_f32(c[i], d[i], 15.0))));
            }
        }
        let mut mx = [0f32; 16];
        for i in 0..4 {
            vst1q_f32(mx.as_mut_ptr().add(i * 4), m[i]);
        }
        for r in 0..16 {
            rs[r] = mx[r] / 127.0;
        }
        let hi = vcombine_s8(vdup_n_s8(0), vdup_n_s8(16));
        const RAMP: [f32; 16] = [0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15.];
        for s in 0..gp {
            let h = w.at(p, q * gp + s);
            let (mut d, mut c) = ([0f32; 16], [0f32; 16]);
            let (dv, cv) = (ld_half(h as *const u16), ld_half((h as *const u16).add(16)));
            for i in 0..4 {
                vst1q_f32(d.as_mut_ptr().add(i * 4), dv[i]);
                vst1q_f32(c.as_mut_ptr().add(i * 4), cv[i]);
            }
            // what each of a row's 16 integers becomes
            let mut tb = [vdupq_n_s8(0); 16];
            for r in 0..16 {
                let k = if mx[r] > 0.0 { 127.0 / mx[r] } else { 0.0 };
                let (a, b) = (d[r] * k, vdupq_n_f32(-c[r] * k));
                let e = |i: usize| vmovn_s32(vcvtnq_s32_f32(vfmaq_n_f32(b, vld1q_f32(RAMP.as_ptr().add(i * 4)), a)));
                tb[r] = vcombine_s8(vmovn_s16(vcombine_s16(e(0), e(1))), vmovn_s16(vcombine_s16(e(2), e(3))));
            }
            let (h, o) = (h.add(64), o.add(s * 4096));
            for g in 0..32 {
                let mut r = [vdupq_n_s8(0); 8];
                for i in 0..4 {
                    let x = two(h.add(g * 64 + i * 16)).map(|x| vreinterpretq_u8_s8(vorrq_s8(x, hi)));
                    for e in 0..2 {
                        r[i * 2 + e] = vqtbl2q_s8(int8x16x2_t(tb[i * 4 + e * 2], tb[i * 4 + e * 2 + 1]), x[e]);
                    }
                }
                if za {
                    turn(r, o.add(g * 128));
                } else {
                    for i in 0..8 {
                        vst1q_s8(o.add(g * 128 + i * 16), r[i]);
                    }
                }
            }
        }
    }
}
/// y = (or +=) sums * row scales * the vector's
#[inline(always)]
unsafe fn scale(y: *mut f32, a: [int32x4_t; 4], rs: &[f32; 16], xs: f32, add: bool) {
    unsafe {
        for i in 0..4 {
            let z = vmulq_f32(vcvtq_f32_s32(a[i]), vld1q_f32(rs.as_ptr().add(i * 4)));
            let y = y.add(i * 4);
            vst1q_f32(y, if add { vfmaq_n_f32(vld1q_f32(y), z, xs) } else { vmulq_n_f32(z, xs) });
        }
    }
}
/// Panels p0..p1 (an even number) of w times the n vectors of x, for many vectors: y[v stride + row - 16 p0].
#[allow(clippy::too_many_arguments)]
pub unsafe fn many(sme: bool, w: &Q4, p0: usize, p1: usize, x: &Xq, n: usize, y: *mut f32, stride: usize, tmp: &Tmp) {
    unsafe {
        let (gp, np) = (part(w.cols), parts(w.cols));
        for p in (p0..p1).step_by(2) {
            let y = y.add((p - p0) * 16);
            for q in 0..np {
                if sme {
                    many_za(w, p, q, x, n, y, stride, tmp);
                    continue;
                }
                for i in 0..2 {
                    let mut rs = [0f32; 16];
                    open_part(w, p + i, q, false, tmp.w.0, &mut rs);
                    // two groups of columns at a time, so that the strip stays in the L1 cache for all the vectors
                    for s in (0..gp).step_by(2) {
                        many_mm(tmp.w.at(s * 4096), (s, 2.min(gp - s), s + 2 >= gp), &rs, w.cols, q, x, n, y.add(i * 16), stride, tmp.raw.0);
                    }
                }
            }
        }
    }
}
/// `at`: the first group of columns in part q, how many, whether they are the last.
#[allow(clippy::too_many_arguments)]
unsafe fn many_mm(w: *const i8, at: (usize, usize, bool), rs: &[f32; 16], cols: usize, q: usize, x: &Xq, n: usize, y: *mut f32, stride: usize, raw: *mut i32) {
    unsafe {
        let (gp, np, pairs) = (part(cols), parts(cols), n.div_ceil(2));
        let (s, k, last) = at;
        let mut j = 0;
        while j < pairs {
            macro_rules! go {
                ($k:literal) => {{
                    let xp: [*const i8; $k] = std::array::from_fn(|i| x.mm.at((j + i) * 2 * cols + (q * gp + s) * G * 2) as *const i8);
                    let mut a = [[vdupq_n_s32(0); 8]; $k];
                    let o = raw.add(j * 32);
                    if s > 0 {
                        for h in 0..$k {
                            for e in 0..8 {
                                a[h][e] = vld1q_s32(o.add(h * 32 + e * 4));
                            }
                        }
                    }
                    sums8::<$k>(&mut a, w, k * 32, xp);
                    for h in 0..$k {
                        if last {
                            for e in 0..2 {
                                let v = (j + h) * 2 + e;
                                if v < n {
                                    scale(y.add(v * stride), row4(&a[h], e), rs, *x.xs.at(v * np + q), q > 0);
                                }
                            }
                        } else {
                            for e in 0..8 {
                                vst1q_s32(o.add(h * 32 + e * 4), a[h][e]);
                            }
                        }
                    }
                    j += $k;
                }};
            }
            match pairs - j {
                1 => go!(1),
                2 | 4 => go!(2),
                _ => go!(3),
            }
        }
    }
}
#[allow(clippy::too_many_arguments)]
unsafe fn many_za(w: &Q4, p: usize, q: usize, x: &Xq, n: usize, y: *mut f32, stride: usize, tmp: &Tmp) {
    unsafe {
        let np = parts(w.cols);
        let pc = part(w.cols) * G;
        let mut rs = [[0f32; 16]; 2];
        for i in 0..2 {
            open_part(w, p + i, q, true, tmp.w.at(i * 13 * 4096), &mut rs[i]);
        }
        let raw = tmp.raw.0;
        for g in (0..n.div_ceil(16)).step_by(2) {
            let xp = x.za.at(g * 16 * w.cols + q * pc * 16);
            let (na, nb) = ((n - g * 16).min(16), n.saturating_sub(g * 16 + 16).min(16));
            sme!("zero {{za}}",
                "2:", "ld1b z0.b, p0/z, [{w0}]", "ld1b z1.b, p0/z, [{w1}]", "ld1b z2.b, p0/z, [{x0}]", "ld1b z3.b, p0/z, [{x1}]",
                "smopa za0.s, p0/m, p0/m, z0.b, z2.b", "smopa za1.s, p0/m, p0/m, z0.b, z3.b",
                "smopa za2.s, p0/m, p0/m, z1.b, z2.b", "smopa za3.s, p0/m, p0/m, z1.b, z3.b",
                "add {w0}, {w0}, #64", "add {w1}, {w1}, #64", "add {x0}, {x0}, #64", "add {x1}, {x1}, #64",
                "subs {k}, {k}, #1", "b.ne 2b", "mov w12, #0",
                "3:", "st1w {{za0v.s[w12, 0]}}, p0, [{o}]", "st1w {{za1v.s[w12, 0]}}, p0, [{o}, {q1}, lsl #2]",
                "st1w {{za2v.s[w12, 0]}}, p0, [{o}, {q2}, lsl #2]", "st1w {{za3v.s[w12, 0]}}, p0, [{o}, {q3}, lsl #2]",
                "add {o}, {o}, #64", "add x12, x12, #1", "cmp x12, #16", "b.lt 3b", "smstop",
                w0 = inout(reg) tmp.w.0 => _, w1 = inout(reg) tmp.w.at(13 * 4096) => _, x0 = inout(reg) xp => _,
                x1 = inout(reg) if nb > 0 { xp.add(16 * w.cols) } else { xp } => _, k = inout(reg) pc / 4 => _, o = inout(reg) raw => _,
                q1 = in(reg) 256usize, q2 = in(reg) 512usize, q3 = in(reg) 768usize);
            for (t, m) in [(0, na), (1, nb), (2, na), (3, nb)] {
                for v in 0..m {
                    let a = ints(raw.add(t * 256 + v * 16));
                    let v = (g + t % 2) * 16 + v;
                    scale(y.add(v * stride + t / 2 * 16), a, &rs[t / 2], *x.xs.at(v * np + q), q > 0);
                }
            }
        }
    }
}

/// a16 q4 [pt=]: the kernels against plain sums, and their speed on a matrix that no cache holds
pub fn bench(pt: usize) {
    let pool = crate::pool::Pool::new(crate::pool::all());
    let mut seed = 1u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    for cols in [6656, 4096] {
        let rows = 128;
        let w = Q4::new(rows, cols);
        let mut full = vec![0f64; rows * cols];
        for p in 0..rows / 16 {
            let q: Vec<u8> = (0..16 * cols).map(|_| (rnd() * 15.99) as u8).collect();
            let (mut st, mut of) = (vec![0f32; cols], vec![0f32; cols]);
            for r in 0..16 {
                for s in 0..cols / G {
                    let d = crate::gguf::f16(half(0.01 + rnd() * 0.02));
                    let o = crate::gguf::f16(half(d * (6.0 + 3.0 * rnd())));
                    st[r * cols / 16 + s * 16..][..16].fill(d);
                    of[r * cols / 16 + s * 16..][..16].fill(o);
                    for c in 0..G {
                        full[(p * 16 + r) * cols + s * G + c] = d as f64 * q[r * cols + s * G + c] as f64 - o as f64;
                    }
                }
            }
            unsafe { w.set(p, &q, &st, &of) };
        }
        const N: usize = 70;
        let x: Vec<f32> = (0..N * cols).map(|_| rnd() * 2.0 - 1.0).collect();
        let one = |i: usize| (0..cols).map(|c| full[i % rows * cols + c] * x[i / rows * cols + c] as f64).sum::<f64>();
        let plain: Vec<f64> = (0..N * rows).map(one).collect();
        let size = (plain.iter().map(|x| x * x).sum::<f64>() / plain.len() as f64).sqrt();
        let xq = Xq::new(N, cols);
        let tmp: Vec<Tmp> = (0..pool.n).map(|_| Tmp::new(N)).collect();
        let mut first: Vec<f32> = vec![];
        let few_ = [(31, false), (1, false), (2, false), (5, false), (7, false), (16, false), (16, true), (21, true)].map(|x| (true, x.0, x.1));
        for (is_few, n, sme) in few_.into_iter().chain([(false, N, false), (false, N, true), (false, 35, true)]) {
            let y = P::<f32>::new(N * rows);
            pool.run(4, &|th: &Th| {
                xq.set(th, n, cols, true, |v| &x[v * cols]);
                th.each(rows / 64, |i| unsafe {
                    if is_few {
                        few(sme, &w, i * 4, i * 4 + 4, &xq, n, &|v| y.at(v * rows));
                    } else {
                        many(sme, &w, i * 4, i * 4 + 4, &xq, n, y.at(i * 64), rows, &tmp[th.id]);
                    }
                });
            });
            let y = unsafe { y.sl(0, n * rows) };
            let e = (y.iter().zip(&plain).map(|(a, b)| (*a as f64 - b).powi(2)).sum::<f64>() / y.len() as f64).sqrt() / size;
            if first.is_empty() {
                first = y.to_vec();
            }
            let same = !is_few || first.iter().zip(y.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("{cols} columns, {} {n}, sme {sme}: off by {e:.2e}{}", if is_few { "few" } else { "many" }, if same { "" } else { "  OTHER BITS" });
        }
    }
    let (rows, cols) = (19968 * 18, 6656);
    let w = Q4::new(rows, cols);
    pool.run(pool.n, &|th: &Th| th.each(rows / 64, |i| unsafe { std::ptr::write_bytes(w.at(i * 4, 0), 0x35, 4 * cols / G * SB) }));
    let x = vec![0.3f32; cols];
    let most = 512;
    let (xq, y) = (Xq::new(most, cols), P::<f32>::new(FEW * rows));
    let tmp: Vec<Tmp> = (0..pool.n).map(|_| Tmp::new(most)).collect();
    let yt: Vec<P<f32>> = (0..pool.n).map(|_| P::new(most * 64)).collect();
    let mac = |n: usize, t: f64| (rows * cols * n) as f64 / t / 1e12;
    SME_FROM.store(1, std::sync::atomic::Ordering::Relaxed);
    for nt in if pt > 0 { vec![pt] } else { vec![6, 9, 12, 15, 18] } {
        for n in [1, 2, 4, 6, 8, 12, 16, 20, 24, 32] {
            let mut line = format!("{nt:2} threads, {n:2} vectors:");
            for sme in [false, true] {
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let t = std::time::Instant::now();
                    pool.run(nt, &|th: &Th| {
                        xq.set(th, n, cols, sme, |_| x.as_ptr());
                        th.each(rows / 64, |i| unsafe { few(sme && th.sme, &w, i * 4, i * 4 + 4, &xq, n, &|v| y.at(v * rows)) });
                    });
                    best = best.min(t.elapsed().as_secs_f64());
                }
                line += &format!("  sme {}: {:5.1} ms {:5.1} GB/s {:4.2} TMAC/s", sme as u8, best * 1e3, w.bytes() as f64 / best / 1e9, mac(n, best));
            }
            println!("{line}");
        }
    }
    for (who, f) in [("neon alone", 0), ("sme alone", 1), ("both", 2)] {
        let t = std::time::Instant::now();
        pool.run(pool.n, &|th: &Th| {
            xq.set(th, most, cols, true, |_| x.as_ptr());
            if (f == 1 && !th.sme) || (f == 0 && th.sme) {
                return th.barrier();
            }
            th.each(rows / 8 / 64, |i| unsafe { many(f > 0 && th.sme, &w, i * 4, i * 4 + 4, &xq, most, yt[th.id].0, 64, &tmp[th.id]) });
        });
        println!("{most} vectors, {who}: {:.2} TMAC/s", mac(most, t.elapsed().as_secs_f64()) / 8.0);
    }
}
