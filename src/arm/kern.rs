//! The kernels in NEON and SME.
use super::*;
use std::arch::{aarch64::*, asm};

/// whether `mul` reads vectors packed in groups of 16
pub const PACKED: bool = true;

#[inline(always)]
unsafe fn unpack(bits: usize, nib: *const u8, ext: *const u8, cg: usize) -> [uint8x16_t; 4] { unsafe {
    let f = vdupq_n_u8(15);
    let (a, b) = (vld1q_u8(nib.add(cg * 32)), vld1q_u8(nib.add(cg * 32 + 16)));
    let mut w = [vandq_u8(a, f), vshrq_n_u8::<4>(a), vandq_u8(b, f), vshrq_n_u8::<4>(b)];
    if bits == 5 {
        let e = vcombine_u8(vld1_u8(ext.add(cg * 8)), vdup_n_u8(0));
        let m = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201));
        let s = vdupq_n_u8(16);
        let ix = vcombine_u8(vdup_n_u8(0), vdup_n_u8(1));
        for (i, w) in w.iter_mut().enumerate() {
            let t = vtstq_u8(vqtbl1q_u8(e, vaddq_u8(ix, vdupq_n_u8(2 * i as u8))), m);
            *w = vorrq_u8(*w, vandq_u8(t, s));
        }
    } else if bits == 6 {
        let e = vld1q_u8(ext.add(cg * 16));
        let k = vdupq_n_u8(0x30);
        w[0] = vorrq_u8(w[0], vandq_u8(vshlq_n_u8::<4>(e), k));
        w[1] = vorrq_u8(w[1], vandq_u8(vshlq_n_u8::<2>(e), k));
        w[2] = vorrq_u8(w[2], vandq_u8(e, k));
        w[3] = vorrq_u8(w[3], vandq_u8(vshrq_n_u8::<2>(e), k));
    }
    w
} }

#[inline(always)]
unsafe fn dot4(acc: &mut [int32x4_t; 4], w: &[int8x16_t; 4], x: int8x16_t, l: usize) { unsafe {
    for r in 0..4 { acc[r] = match l {
        0 => vdotq_laneq_s32::<0>(acc[r], w[r], x), 1 => vdotq_laneq_s32::<1>(acc[r], w[r], x),
        2 => vdotq_laneq_s32::<2>(acc[r], w[r], x), _ => vdotq_laneq_s32::<3>(acc[r], w[r], x),
    }; }
} }
/// f += the integer sums times the rows' scales and the vector's
#[inline(always)]
unsafe fn fold(f: &mut [float32x4_t; 4], acc: &[int32x4_t; 4], rs: *const f32, xs: f32) { unsafe {
    for r in 0..4 { f[r] = vfmaq_n_f32(f[r], vmulq_f32(vcvtq_f32_s32(acc[r]), vld1q_f32(rs.add(4 * r))), xs); }
} }
#[inline(always)]
unsafe fn put(f: &[float32x4_t; 4], y: *mut f32) { unsafe { for r in 0..4 { vst1q_f32(y.add(4 * r), f[r]); } } }

/// One dense panel times NV planes, which are NO vectors.
unsafe fn w8_panel<const NO: usize, const NV: usize>(w: *const i8, cols: usize, rs: *const f32, x: &[*const i8], xs: &[*const f32], y: &[*mut f32]) { unsafe {
    let mut f = [[vdupq_n_f32(0.0); 4]; NO];
    let cs = seg(cols) / 16;
    for s in 0..segs(cols) {
        let mut acc = [[vdupq_n_s32(0); 4]; NV];
        for c in s * cs..s * cs + cs {
            let p = w.add(c * 256);
            let mut xv = [vdupq_n_s8(0); NV];
            for v in 0..NV { xv[v] = vld1q_s8(x[v].add(c * 16)); }
            for l in 0..4 {
                let q = p.add(l * 64);
                let ws = [vld1q_s8(q), vld1q_s8(q.add(16)), vld1q_s8(q.add(32)), vld1q_s8(q.add(48))];
                for v in 0..NV { dot4(&mut acc[v], &ws, xv[v], l); }
            }
        }
        for v in 0..NV { fold(&mut f[v % NO], &acc[v], rs.add(s * 16), *xs[v].add(s)); }
    }
    for v in 0..NO { put(&f[v], y[v]); }
} }
/// One K-quant panel times NV planes, which are NO vectors; bs holds each vector's sums of 16.
unsafe fn kq_panel<const B: usize, const NO: usize, const NV: usize>(w: *const u8, cols: usize, rs: *const f32, x: &[*const i8], bs: &[*const i32], xs: &[*const f32], y: &[*mut f32]) { unsafe {
    let z = vdupq_n_s32(0);
    let bs1 = seg(cols) / 32;
    let mut tot = [[z; 4]; NV];
    let mut f = [[vdupq_n_f32(0.0); 4]; NO];
    for b in 0..cols / 32 {
        let p = w.add(b * sub_bytes(B));
        let (nib, ext) = (p.add(if B == 6 { 32 } else { 48 }), p.add(if B == 6 { 288 } else { 304 }));
        let mut acc = [[z; 4]; NV];
        for h in 0..2 {
            for l in 0..4 {
                let u = unpack(B, nib, ext, h * 4 + l);
                let ws = [vreinterpretq_s8_u8(u[0]), vreinterpretq_s8_u8(u[1]), vreinterpretq_s8_u8(u[2]), vreinterpretq_s8_u8(u[3])];
                for v in 0..NV { dot4(&mut acc[v], &ws, vld1q_s8(x[v].add(b * 32 + h * 16)), l); }
            }
            if B == 6 {
                let m = vld1q_s8(p.add(h * 16) as *const i8);
                let (a, c) = (vmovl_s8(vget_low_s8(m)), vmovl_high_s8(m));
                let m = [vmovl_s16(vget_low_s16(a)), vmovl_high_s16(a), vmovl_s16(vget_low_s16(c)), vmovl_high_s16(c)];
                for v in 0..NV {
                    let o = vdupq_n_s32(32 * *bs[v].add(b * 2 + h));
                    for r in 0..4 { tot[v][r] = vmlaq_s32(tot[v][r], vsubq_s32(acc[v][r], o), m[r]); }
                    acc[v] = [z; 4];
                }
            }
        }
        if B != 6 {
            let m = vld1q_u8(p);
            let (a, c) = (vmovl_u8(vget_low_u8(m)), vmovl_high_u8(m));
            let m = [vmovl_u16(vget_low_u16(a)), vmovl_high_u16(a), vmovl_u16(vget_low_u16(c)), vmovl_high_u16(c)];
            let o = p.add(16) as *const i16;
            let o = [vmovl_s16(vld1_s16(o)), vmovl_s16(vld1_s16(o.add(4))), vmovl_s16(vld1_s16(o.add(8))), vmovl_s16(vld1_s16(o.add(12)))];
            for v in 0..NV {
                let s = *bs[v].add(b * 2) + *bs[v].add(b * 2 + 1);
                for r in 0..4 {
                    let t = vmlaq_s32(tot[v][r], acc[v][r], vreinterpretq_s32_u32(m[r]));
                    tot[v][r] = vmlsq_n_s32(t, o[r], s);
                }
            }
        }
        if b % bs1 == bs1 - 1 {
            for v in 0..NV { fold(&mut f[v % NO], &tot[v], rs.add(b / bs1 * 16), *xs[v].add(b / bs1)); }
            tot = [[z; 4]; NV];
        }
    }
    for v in 0..NO { put(&f[v], y[v]); }
} }
/// The vectors v0.. of x as planes: up to 4, of 1 to 4 vectors. Returns how many vectors that is.
fn planes(x: &[Vx], v0: usize, q: &mut [*const i8; 4], s: &mut [*const f32; 4], b: &mut [*const i32; 4]) -> usize {
    let two = !x[0].q2.is_null();
    let n = (x.len() - v0).min(if two { 2 } else { 4 });
    for v in 0..n {
        let y = &x[v0 + v];
        (q[v], s[v], b[v]) = (y.q, y.s, y.b);
        if two { (q[n + v], s[n + v], b[n + v]) = (y.q2, y.s2, y.b2); }
    }
    n
}
/// Panels a..b of a dense matrix times 1 to 4 vectors; y[v] is vector v's whole output.
pub unsafe fn w8_vec(w: &W8, a: usize, b: usize, x: &[Vx], y: &[*mut f32]) { unsafe {
    let (mut q, mut s, mut t) = ([std::ptr::null(); 4], [std::ptr::null(); 4], [std::ptr::null(); 4]);
    let two = !x[0].q2.is_null();
    let mut v0 = 0;
    while v0 < x.len() {
        let n = planes(x, v0, &mut q, &mut s, &mut t);
        for p in a..b {
            let mut o = [std::ptr::null_mut(); 4];
            for v in 0..n { o[v] = y[v0 + v].add(p * 16); }
            let (wp, rs) = (w.p.add(p * 16 * w.cols), w.rs.as_ptr().add(p * 16 * segs(w.cols)));
            match (n, two) {
                (1, false) => w8_panel::<1, 1>(wp, w.cols, rs, &q, &s, &o), (2, false) => w8_panel::<2, 2>(wp, w.cols, rs, &q, &s, &o),
                (3, _) => w8_panel::<3, 3>(wp, w.cols, rs, &q, &s, &o), (4, _) => w8_panel::<4, 4>(wp, w.cols, rs, &q, &s, &o),
                (1, _) => w8_panel::<1, 2>(wp, w.cols, rs, &q, &s, &o), _ => w8_panel::<2, 4>(wp, w.cols, rs, &q, &s, &o),
            }
        }
        v0 += n;
    }
} }
pub unsafe fn kq_vec(w: &Kq, e: usize, a: usize, b: usize, x: &[Vx], y: &[*mut f32]) { unsafe {
    let (mut q, mut s, mut t) = ([std::ptr::null(); 4], [std::ptr::null(); 4], [std::ptr::null(); 4]);
    let two = !x[0].q2.is_null();
    let mut v0 = 0;
    while v0 < x.len() {
        let n = planes(x, v0, &mut q, &mut s, &mut t);
        for p in a..b {
            let mut o = [std::ptr::null_mut(); 4];
            for v in 0..n { o[v] = y[v0 + v].add(p * 16); }
            let (wp, rs) = (w.p.add(e * w.stride + p * (w.cols / 32) * sub_bytes(w.bits)), w.rs.as_ptr().add((e * w.rows + p * 16) * segs(w.cols)));
            macro_rules! go { ($b:literal) => { match (n, two) {
                (1, false) => kq_panel::<$b, 1, 1>(wp, w.cols, rs, &q, &t, &s, &o), (2, false) => kq_panel::<$b, 2, 2>(wp, w.cols, rs, &q, &t, &s, &o),
                (3, _) => kq_panel::<$b, 3, 3>(wp, w.cols, rs, &q, &t, &s, &o), (4, _) => kq_panel::<$b, 4, 4>(wp, w.cols, rs, &q, &t, &s, &o),
                (1, _) => kq_panel::<$b, 1, 2>(wp, w.cols, rs, &q, &t, &s, &o), _ => kq_panel::<$b, 2, 4>(wp, w.cols, rs, &q, &t, &s, &o),
            } } }
            match w.bits { 4 => go!(4), 5 => go!(5), _ => go!(6) }
        }
        v0 += n;
    }
} }

/// Expands rows r0..r1 of one K-quant matrix into int8 panels (w8 = (m q - o) >> shift), for the batch kernels.
pub unsafe fn expand(w: &Kq, e: usize, r0: usize, r1: usize, out: *mut i8, rs: &mut [f32]) { unsafe {
    match w.bits { 4 => expand_b::<4, 5>(w, e, r0, r1, out, rs), 5 => expand_b::<5, 6>(w, e, r0, r1, out, rs), _ => expand_b::<6, 5>(w, e, r0, r1, out, rs) }
} }
unsafe fn expand_b<const B: usize, const S: i32>(w: &Kq, e: usize, r0: usize, r1: usize, out: *mut i8, rs: &mut [f32]) { unsafe {
    let k = (1 << S) as f32;
    let n = segs(w.cols);
    for (o, r) in rs[..(r1 - r0) * n].iter_mut().zip(&w.rs[(e * w.rows + r0) * n..]) { *o = r * k; }
    let (b0, nsub) = (r0 / 16 * (w.cols / 32), (r1 - r0) / 16 * (w.cols / 32));
    const IX: [[u8; 16]; 4] = { let mut t = [[0; 16]; 4]; let mut i = 0; while i < 64 { t[i / 16][i % 16] = (i / 4) as u8; i += 1; } t };
    for b in 0..nsub {
        let p = w.p.add(e * w.stride + (b0 + b) * sub_bytes(B));
        let d = out.add(b * 512);
        let (nib, ext) = (p.add(if B == 6 { 32 } else { 48 }), p.add(if B == 6 { 288 } else { 304 }));
        if B == 6 {
            let off = vdupq_n_s8(32);
            for h in 0..2 {
                let m = vld1q_u8(p.add(h * 16));
                let mr = [0, 1, 2, 3].map(|r| vreinterpretq_s8_u8(vqtbl1q_u8(m, vld1q_u8(IX[r].as_ptr()))));
                for l in 0..4 {
                    let u = unpack(B, nib, ext, h * 4 + l);
                    for r in 0..4 {
                        let q = vsubq_s8(vreinterpretq_s8_u8(u[r]), off);
                        let (a, c) = (vmull_s8(vget_low_s8(q), vget_low_s8(mr[r])), vmull_high_s8(q, mr[r]));
                        vst1q_s8(d.add((h * 4 + l) * 64 + r * 16), vqrshrn_high_n_s16::<S>(vqrshrn_n_s16::<S>(a), c));
                    }
                }
            }
        } else {
            let m = vld1q_u8(p);
            let o = [vld1q_s16(p.add(16) as *const i16), vld1q_s16(p.add(32) as *const i16)];
            let mr = [0, 1, 2, 3].map(|r| vqtbl1q_u8(m, vld1q_u8(IX[r].as_ptr())));
            let mut or = [[vdupq_n_s16(0); 2]; 4];
            for r in 0..4 {
                let v = if r % 2 == 0 { vget_low_s16(o[r / 2]) } else { vget_high_s16(o[r / 2]) };
                or[r] = [
                    vcombine_s16(vdup_lane_s16::<0>(v), vdup_lane_s16::<1>(v)),
                    vcombine_s16(vdup_lane_s16::<2>(v), vdup_lane_s16::<3>(v)),
                ];
            }
            for cg in 0..8 {
                let u = unpack(B, nib, ext, cg);
                for r in 0..4 {
                    let a = vsubq_s16(vreinterpretq_s16_u16(vmull_u8(vget_low_u8(u[r]), vget_low_u8(mr[r]))), or[r][0]);
                    let c = vsubq_s16(vreinterpretq_s16_u16(vmull_high_u8(u[r], mr[r])), or[r][1]);
                    vst1q_s8(d.add(cg * 64 + r * 16), vqrshrn_high_n_s16::<S>(vqrshrn_n_s16::<S>(a), c));
                }
            }
        }
    }
} }

/// Sixteen int8 vectors interleaved 4 columns at a time, as SMOPA takes them.
pub unsafe fn pack16(x: &[*const i8; 16], cols: usize, out: *mut i8) { unsafe {
    for c in (0..cols).step_by(16) {
        for g in 0..4 {
            let r = [0, 1, 2, 3].map(|i| vreinterpretq_u32_s8(vld1q_s8(x[g * 4 + i].add(c))));
            let (a, b) = (vtrnq_u32(r[0], r[1]), vtrnq_u32(r[2], r[3]));
            let t = |x, y| (vreinterpretq_s8_u64(vtrn1q_u64(vreinterpretq_u64_u32(x), vreinterpretq_u64_u32(y))),
                vreinterpretq_s8_u64(vtrn2q_u64(vreinterpretq_u64_u32(x), vreinterpretq_u64_u32(y))));
            let ((o0, o2), (o1, o3)) = (t(a.0, b.0), t(a.1, b.1));
            for (i, o) in [o0, o1, o2, o3].into_iter().enumerate() { vst1q_s8(out.add(c * 16 + i * 64 + g * 16), o); }
        }
    }
} }

/// Sixteen vectors' scales, as [segment][16].
pub unsafe fn pack_s(s: &[*const f32; 16], cols: usize, out: *mut f32) { unsafe {
    for g in 0..segs(cols) { for i in 0..16 { *out.add(g * 16 + i) = *s[i].add(g); } }
} }

/// Packed vectors: groups of 16 (16 cols bytes each), their scales, and how many are real.
#[derive(Clone, Copy)]
pub struct Pk { pub p: *const i8, pub xs: *const f32, pub n: usize, /// the second plane, or null
    pub p2: *const i8, pub xs2: *const f32 }
unsafe impl Sync for Pk {}

/// Rows r0..r1 (multiples of 32) times the packed vectors; row r of vector v goes to y[v stride + r - r0].
pub unsafe fn mul(sme: bool, w: Pan, r0: usize, r1: usize, x: Pk, y: *mut f32, stride: usize) { unsafe {
    let all = segs(w.cols);
    mul1(sme, w, r0, r1, x, y, stride, false, all);
    if !x.p2.is_null() { mul1(sme, w, r0, r1, Pk { p: x.p2, xs: x.xs2, ..x }, y, stride, true, all); }
} }
/// The same, but NEON takes one segment of columns at a time, so that its strip of the weights stays in the L1 cache
/// for all the vectors: faster for a thousand vectors (the image transformer), and it adds in another order. SME blocks
/// of 32 x 32 leave the scaling to NEON (`sme_32x32_raw`, the same bits): the matrix products about 9 % faster at 1024 px.
pub unsafe fn mul_strips(sme: bool, w: Pan, r0: usize, r1: usize, x: Pk, y: *mut f32, stride: usize) { unsafe {
    let part = if sme { segs(w.cols) } else { 1 };
    mul2(sme, w, r0, r1, x, y, stride, false, part, true);
    if !x.p2.is_null() { mul2(sme, w, r0, r1, Pk { p: x.p2, xs: x.xs2, ..x }, y, stride, true, part, true); }
} }
/// Takes the columns `part` segments at a time.
#[allow(clippy::too_many_arguments)]
unsafe fn mul1(sme: bool, w: Pan, r0: usize, r1: usize, x: Pk, y: *mut f32, stride: usize, add: bool, part: usize) { unsafe {
    mul2(sme, w, r0, r1, x, y, stride, add, part, false)
} }
/// `raw`: 32 x 32 blocks on SME keep their sums as they are, and NEON scales and adds them after (`sme_32x32_raw`).
#[allow(clippy::too_many_arguments)]
unsafe fn mul2(sme: bool, w: Pan, r0: usize, r1: usize, x: Pk, y: *mut f32, stride: usize, add: bool, part: usize, raw: bool) { unsafe {
    let (pb, all, g) = (16 * w.cols, segs(w.cols), x.n.div_ceil(16));
    let st = seg(w.cols) / 4;
    for s0 in (0..all).step_by(part) {
        let (sg, add) = (part.min(all - s0), add || s0 > 0);
        let wp = |r: usize| w.p.add(r * w.cols + s0 * st * 64) as *const i8;
        let rs = |r: usize| w.rs.add(r * all + s0 * 16);
        // NEON in strips (`raw`, one segment): this strip's rows, put once in the order SMMLA takes them
        let zipped = raw && !sme && r0 < r1;
        let mut zb = [std::mem::MaybeUninit::<i8>::uninit(); 4 * 8192];
        let zb = zb.as_mut_ptr() as *mut i8;
        if zipped {
            assert!(sg == 1 && (r1 - r0) / 16 * st * 64 <= 4 * 8192);
            for (i, r) in (r0..r1).step_by(16).enumerate() { zip_panel(wp(r), st, zb.add(i * st * 64)); }
        }
        let mut v = 0;
        while v < g {
            let n = x.n - v * 16;
            let (xp, xs, yo) = (x.p.add(v * pb + s0 * st * 64), x.xs.add(v * 16 * all + s0 * 16), y.add(v * 16 * stride));
            if sme && n > 16 {
                for r in (r0..r1).step_by(32) {
                    if raw { sme_32x32_raw(wp(r), pb, xp, all, sg, st, rs(r), xs, yo.add(r - r0), stride, 16, (n - 16).min(16), add); }
                    else { sme_32x32(wp(r), pb, xp, all, sg, st, rs(r), xs, yo.add(r - r0), stride, 16, (n - 16).min(16), add); }
                }
                v += 2;
                continue;
            }
            let n = n.min(16);
            let mut r = r0;
            while sme && r + 64 <= r1 { sme_64x16(wp(r), pb, xp, all, sg, st, rs(r), xs, yo.add(r - r0), stride, n, add); r += 64; }
            while sme && r < r1 { sme_32x32(wp(r), pb, xp, all, sg, st, rs(r), xs, yo.add(r - r0), stride, n, 0, add); r += 32; }
            // (12288 columns: the image transformer's widest matrix)
            let mut mm = [std::mem::MaybeUninit::<i8>::uninit(); 16 * 12288];
            let mm = mm.as_mut_ptr() as *mut i8;
            if r < r1 { pack_mm(xp, sg * st * 4, mm); }
            if zipped { while r < r1 { neon_16x16z(zb.add((r - r0) / 16 * st * 64), mm, st, rs(r), xs, yo.add(r - r0), stride, n, add); r += 16; } }
            while r < r1 { neon_16x16(wp(r), mm, sg, st, rs(r), xs, yo.add(r - r0), stride, n, add); r += 16; }
            v += 1;
        }
    }
} }
/// A packed group of 16 vectors for SMMLA: for each half of them, 8 columns of a pair of vectors a register.
unsafe fn pack_mm(x: *const i8, cols: usize, o: *mut i8) { unsafe {
    for c in 0..cols / 8 { for g in 0..4 {
        let (a, b) = (vld1q_s8(x.add(c * 128 + g * 16)), vld1q_s8(x.add(c * 128 + 64 + g * 16)));
        let (a, b) = (vreinterpretq_s32_s8(a), vreinterpretq_s32_s8(b));
        let o = o.add((g / 2 * cols / 8 + c) * 64 + g % 2 * 32);
        vst1q_s8(o, vreinterpretq_s8_s32(vzip1q_s32(a, b)));
        vst1q_s8(o.add(16), vreinterpretq_s8_s32(vzip2q_s32(a, b)));
    } }
} }
/// One segment of a 16-row panel (`steps` steps of 4 columns) in the order `neon_16x16` makes of it: for each pair of steps
/// and each half of the rows, two rows of 8 columns a register.
unsafe fn zip_panel(w: *const i8, steps: usize, o: *mut i8) { unsafe {
    for c in 0..steps / 2 { for q in 0..2 {
        let p = w.add(q * 32 + c * 128);
        let l = |o: usize| vreinterpretq_s32_s8(vld1q_s8(p.add(o)));
        let (a0, b0, a1, b1) = (l(0), l(64), l(16), l(80));
        let o = o.add((c * 2 + q) * 64);
        for (i, z) in [vzip1q_s32(a0, b0), vzip2q_s32(a0, b0), vzip1q_s32(a1, b1), vzip2q_s32(a1, b1)].into_iter().enumerate() {
            vst1q_s8(o.add(i * 16), vreinterpretq_s8_s32(z));
        }
    } }
} }
/// `neon_16x16` for one segment of a panel that `zip_panel` put in order: the same products in the same order.
#[allow(clippy::too_many_arguments)]
unsafe fn neon_16x16z(w: *const i8, x: *const i8, steps: usize, rs: *const f32, xs: *const f32, y: *mut f32, stride: usize, n: usize, add: bool) { unsafe {
    let cols = steps * 4;
    for h in 0..n.div_ceil(8) { for q in 0..2 {
        let (x, y) = (x.add(h * cols * 8), y.add(h * 8 * stride + q * 8));
        let nv = (n - h * 8).min(8);
        let mut f = [[vdupq_n_f32(0.0); 2]; 8];
        if add { for v in 0..nv { f[v] = [vld1q_f32(y.add(v * stride)), vld1q_f32(y.add(v * stride + 4))]; } }
        let mut a = [[vdupq_n_s32(0); 4]; 4];
        for c in 0..steps / 2 {
            let (p, x) = (w.add((c * 2 + q) * 64), x.add(c * 64));
            let ws = [0, 1, 2, 3].map(|i| vreinterpretq_s32_s8(vld1q_s8(p.add(i * 16))));
            for j in 0..4 {
                let xv = vld1q_s8(x.add(j * 16));
                for i in 0..4 {
                    asm!(".arch_extension i8mm", "smmla {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) a[i][j], in(vreg) ws[i], in(vreg) xv, options(pure, nomem, nostack));
                }
            }
        }
        let r = [vld1q_f32(rs.add(q * 8)), vld1q_f32(rs.add(q * 8 + 4))];
        for v in 0..8 { for i in 0..2 {
            let (u, t) = (a[i * 2][v / 2], a[i * 2 + 1][v / 2]);
            let z = if v % 2 == 0 { vuzp1q_s32(u, t) } else { vuzp2q_s32(u, t) };
            f[v][i] = vfmaq_n_f32(f[v][i], vmulq_f32(vcvtq_f32_s32(z), r[i]), *xs.add(h * 8 + v));
        } }
        for v in 0..nv { vst1q_f32(y.add(v * stride), f[v][0]); vst1q_f32(y.add(v * stride + 4), f[v][1]); }
    } }
} }
/// 16 rows times a group of n vectors, as pack_mm left it, 8 by 8.
#[allow(clippy::too_many_arguments)]
unsafe fn neon_16x16(w: *const i8, x: *const i8, sg: usize, steps: usize, rs: *const f32, xs: *const f32, y: *mut f32, stride: usize, n: usize, add: bool) { unsafe {
    let cols = sg * steps * 4;
    for h in 0..n.div_ceil(8) { for q in 0..2 {
        let (x, w, y) = (x.add(h * cols * 8), w.add(q * 32), y.add(h * 8 * stride + q * 8));
        let nv = (n - h * 8).min(8);
        let mut f = [[vdupq_n_f32(0.0); 2]; 8];
        if add { for v in 0..nv { f[v] = [vld1q_f32(y.add(v * stride)), vld1q_f32(y.add(v * stride + 4))]; } }
        for s in 0..sg {
            let mut a = [[vdupq_n_s32(0); 4]; 4];
            for c in s * steps / 2..(s + 1) * steps / 2 {
                let (p, x) = (w.add(c * 128), x.add(c * 64));
                let l = |o: usize| vreinterpretq_s32_s8(vld1q_s8(p.add(o)));
                let (a0, b0, a1, b1) = (l(0), l(64), l(16), l(80));
                let ws = [vzip1q_s32(a0, b0), vzip2q_s32(a0, b0), vzip1q_s32(a1, b1), vzip2q_s32(a1, b1)];
                for j in 0..4 {
                    let xv = vld1q_s8(x.add(j * 16));
                    for i in 0..4 {
                        asm!(".arch_extension i8mm", "smmla {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) a[i][j], in(vreg) ws[i], in(vreg) xv, options(pure, nomem, nostack));
                    }
                }
            }
            let r = [vld1q_f32(rs.add(s * 16 + q * 8)), vld1q_f32(rs.add(s * 16 + q * 8 + 4))];
            for v in 0..8 { for i in 0..2 {
                let (u, t) = (a[i * 2][v / 2], a[i * 2 + 1][v / 2]);
                let z = if v % 2 == 0 { vuzp1q_s32(u, t) } else { vuzp2q_s32(u, t) };
                f[v][i] = vfmaq_n_f32(f[v][i], vmulq_f32(vcvtq_f32_s32(z), r[i]), *xs.add(s * 16 + h * 8 + v));
            } }
        }
        for v in 0..nv { vst1q_f32(y.add(v * stride), f[v][0]); vst1q_f32(y.add(v * stride + 4), f[v][1]); }
    } }
} }
macro_rules! sme { ($($t:tt)*) => { asm!(".arch_extension sme", "smstart", "ptrue p0.b", $($t)*,
    out("x12") _, out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v8") _, out("v9") _,
    out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _,
    out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
    out("v30") _, out("v31") _, out("p0") _, out("p1") _,
    // smstart and smstop clear every predicate register, so p2 to p15 are lost too
    out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _, out("p8") _, out("p9") _,
    out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _, options(nostack)) } }
// A segment is 64 steps; its sums are then read out of ZA, scaled and added to y (p1 is empty for the first segment, so
// that y's old content reads as zero).
#[allow(clippy::too_many_arguments)]
unsafe fn sme_32x32(w: *const i8, pb: usize, x: *const i8, all: usize, sg: usize, steps: usize, rs: *const f32, xs: *const f32, y: *mut f32, stride: usize, na: usize, nb: usize, add: bool) { unsafe {
    sme!("whilelt p1.b, xzr, {ad}", "1:", "zero {{za}}", "mov {k}, {sp}",
        "2:", "ld1b z0.b, p0/z, [{w0}]", "ld1b z1.b, p0/z, [{w1}]", "ld1b z2.b, p0/z, [{x0}]", "ld1b z3.b, p0/z, [{x1}]",
        "smopa za0.s, p0/m, p0/m, z0.b, z2.b", "smopa za1.s, p0/m, p0/m, z0.b, z3.b",
        "smopa za2.s, p0/m, p0/m, z1.b, z2.b", "smopa za3.s, p0/m, p0/m, z1.b, z3.b",
        "add {w0}, {w0}, #64", "add {w1}, {w1}, #64", "add {x0}, {x0}, #64", "add {x1}, {x1}, #64",
        "subs {k}, {k}, #1", "b.ne 2b",
        "ld1w z16.s, p0/z, [{r0}]", "ld1w z17.s, p0/z, [{r1}]", "add {r0}, {r0}, #64", "add {r1}, {r1}, #64",
        "mov w12, #0", "mov {ta}, {ya}", "mov {tb}, {yb}", "mov {ua}, {sa}", "mov {ub}, {sb}",
        "3:", "mova z0.s, p0/m, za0v.s[w12, 0]", "mova z1.s, p0/m, za2v.s[w12, 0]", "ld1rw z4.s, p0/z, [{ua}]",
        "ld1w z6.s, p1/z, [{ta}]", "ld1w z7.s, p1/z, [{ta}, #1, mul vl]",
        "scvtf z0.s, p0/m, z0.s", "scvtf z1.s, p0/m, z1.s", "fmul z0.s, z0.s, z16.s", "fmul z1.s, z1.s, z17.s",
        "fmla z6.s, p0/m, z0.s, z4.s", "fmla z7.s, p0/m, z1.s, z4.s", "st1w z6.s, p0, [{ta}]", "st1w z7.s, p0, [{ta}, #1, mul vl]",
        "cmp x12, {nb}", "b.ge 4f",
        "mova z0.s, p0/m, za1v.s[w12, 0]", "mova z1.s, p0/m, za3v.s[w12, 0]", "ld1rw z4.s, p0/z, [{ub}]",
        "ld1w z6.s, p1/z, [{tb}]", "ld1w z7.s, p1/z, [{tb}, #1, mul vl]",
        "scvtf z0.s, p0/m, z0.s", "scvtf z1.s, p0/m, z1.s", "fmul z0.s, z0.s, z16.s", "fmul z1.s, z1.s, z17.s",
        "fmla z6.s, p0/m, z0.s, z4.s", "fmla z7.s, p0/m, z1.s, z4.s", "st1w z6.s, p0, [{tb}]", "st1w z7.s, p0, [{tb}, #1, mul vl]",
        "4:", "add {ta}, {ta}, {st}", "add {tb}, {tb}, {st}", "add {ua}, {ua}, #4", "add {ub}, {ub}, #4",
        "add x12, x12, #1", "cmp x12, {na}", "b.lt 3b",
        "ptrue p1.b", "add {sa}, {sa}, #64", "add {sb}, {sb}, #64", "subs {sg}, {sg}, #1", "b.ne 1b",
        "smstop",
        w0 = inout(reg) w => _, w1 = inout(reg) w.add(pb) => _, x0 = inout(reg) x => _,
        x1 = inout(reg) if nb > 0 { x.add(pb) } else { x } => _, k = out(reg) _, sp = in(reg) steps, r0 = inout(reg) rs => _, r1 = inout(reg) rs.add(16 * all) => _,
        sa = inout(reg) xs => _, sb = inout(reg) if nb > 0 { xs.add(16 * all) } else { xs } => _, sg = inout(reg) sg => _,
        ya = in(reg) y, yb = in(reg) y.wrapping_add(16 * stride), ta = out(reg) _, tb = out(reg) _, ua = out(reg) _, ub = out(reg) _,
        st = in(reg) stride * 4, na = in(reg) na, nb = in(reg) nb, ad = in(reg) if add { 64usize } else { 0 });
} }
/// What `sme_32x32` does, with the same operations in the same order, so the same bits: but the streaming mode only multiplies
/// and stores each segment's sums ([segment][4 tiles][16 vectors][16 rows], int32), and NEON then converts, scales and adds
/// them. In streaming mode the plain vector instructions of the readout are slow.
#[allow(clippy::too_many_arguments)]
unsafe fn sme_32x32_raw(w: *const i8, pb: usize, x: *const i8, all: usize, sg: usize, steps: usize, rs: *const f32, xs: *const f32, y: *mut f32, stride: usize, na: usize, nb: usize, add: bool) { unsafe {
    // (24 segments: the image transformer's widest matrix, 12288 columns)
    let mut buf = [std::mem::MaybeUninit::<i32>::uninit(); 24 * 1024];
    let o = buf.as_mut_ptr() as *mut i32;
    assert!(sg <= 24);
    sme!("1:", "zero {{za}}", "mov {k}, {sp}",
        "2:", "ld1b z0.b, p0/z, [{w0}]", "ld1b z1.b, p0/z, [{w1}]", "ld1b z2.b, p0/z, [{x0}]", "ld1b z3.b, p0/z, [{x1}]",
        "smopa za0.s, p0/m, p0/m, z0.b, z2.b", "smopa za1.s, p0/m, p0/m, z0.b, z3.b",
        "smopa za2.s, p0/m, p0/m, z1.b, z2.b", "smopa za3.s, p0/m, p0/m, z1.b, z3.b",
        "add {w0}, {w0}, #64", "add {w1}, {w1}, #64", "add {x0}, {x0}, #64", "add {x1}, {x1}, #64",
        "subs {k}, {k}, #1", "b.ne 2b",
        "mov w12, #0",
        "3:", "st1w {{za0v.s[w12, 0]}}, p0, [{o}]", "st1w {{za1v.s[w12, 0]}}, p0, [{o}, {q1}, lsl #2]",
        "st1w {{za2v.s[w12, 0]}}, p0, [{o}, {q2}, lsl #2]", "st1w {{za3v.s[w12, 0]}}, p0, [{o}, {q3}, lsl #2]",
        "add {o}, {o}, #64", "add x12, x12, #1", "cmp x12, #16", "b.lt 3b",
        "add {o}, {o}, #3072", "subs {sg}, {sg}, #1", "b.ne 1b",
        "smstop",
        w0 = inout(reg) w => _, w1 = inout(reg) w.add(pb) => _, x0 = inout(reg) x => _,
        x1 = inout(reg) if nb > 0 { x.add(pb) } else { x } => _, k = out(reg) _, sp = in(reg) steps, sg = inout(reg) sg => _,
        o = inout(reg) o => _, q1 = in(reg) 256usize, q2 = in(reg) 512usize, q3 = in(reg) 768usize);
    // tile t of a segment: rows 16 (t / 2) .. +16, vectors of group t % 2
    let rb = rs.add(16 * all);
    for (t, n) in [(0, na), (1, nb), (2, na), (3, nb)] {
        let (r, xt) = (if t < 2 { rs } else { rb }, if t % 2 == 0 { xs } else { xs.add(16 * all) });
        for v in 0..n {
            let yv = y.add((t % 2 * 16 + v) * stride + t / 2 * 16);
            let mut f = [vdupq_n_f32(0.0); 4];
            if add { for i in 0..4 { f[i] = vld1q_f32(yv.add(i * 4)); } }
            for s in 0..sg {
                let a = o.add(s * 1024 + t * 256 + v * 16);
                let x = *xt.add(s * 16 + v);
                for i in 0..4 {
                    let z = vmulq_f32(vcvtq_f32_s32(vld1q_s32(a.add(i * 4))), vld1q_f32(r.add(s * 16 + i * 4)));
                    f[i] = vfmaq_n_f32(f[i], z, x);
                }
            }
            for i in 0..4 { vst1q_f32(yv.add(i * 4), f[i]); }
        }
    }
} }
#[allow(clippy::too_many_arguments)]
unsafe fn sme_64x16(w: *const i8, pb: usize, x: *const i8, all: usize, sg: usize, steps: usize, rs: *const f32, xs: *const f32, y: *mut f32, stride: usize, n: usize, add: bool) { unsafe {
    sme!("whilelt p1.b, xzr, {ad}", "1:", "zero {{za}}", "mov {k}, {sp}",
        "2:", "ld1b z0.b, p0/z, [{w0}]", "ld1b z1.b, p0/z, [{w1}]", "ld1b z2.b, p0/z, [{w2}]", "ld1b z3.b, p0/z, [{w3}]", "ld1b z5.b, p0/z, [{x0}]",
        "smopa za0.s, p0/m, p0/m, z0.b, z5.b", "smopa za1.s, p0/m, p0/m, z1.b, z5.b",
        "smopa za2.s, p0/m, p0/m, z2.b, z5.b", "smopa za3.s, p0/m, p0/m, z3.b, z5.b",
        "add {w0}, {w0}, #64", "add {w1}, {w1}, #64", "add {w2}, {w2}, #64", "add {w3}, {w3}, #64", "add {x0}, {x0}, #64",
        "subs {k}, {k}, #1", "b.ne 2b",
        "mov {ta}, {r0}", "ld1w z16.s, p0/z, [{ta}]", "add {ta}, {ta}, {rb}", "ld1w z17.s, p0/z, [{ta}]", "add {ta}, {ta}, {rb}",
        "ld1w z18.s, p0/z, [{ta}]", "add {ta}, {ta}, {rb}", "ld1w z19.s, p0/z, [{ta}]", "add {r0}, {r0}, #64",
        "mov w12, #0", "mov {ta}, {y}", "mov {ua}, {xs}",
        "3:", "mova z0.s, p0/m, za0v.s[w12, 0]", "mova z1.s, p0/m, za1v.s[w12, 0]", "mova z2.s, p0/m, za2v.s[w12, 0]", "mova z3.s, p0/m, za3v.s[w12, 0]",
        "ld1rw z4.s, p0/z, [{ua}]", "scvtf z0.s, p0/m, z0.s", "scvtf z1.s, p0/m, z1.s", "scvtf z2.s, p0/m, z2.s", "scvtf z3.s, p0/m, z3.s",
        "ld1w z20.s, p1/z, [{ta}]", "ld1w z21.s, p1/z, [{ta}, #1, mul vl]", "ld1w z22.s, p1/z, [{ta}, #2, mul vl]", "ld1w z23.s, p1/z, [{ta}, #3, mul vl]",
        "fmul z0.s, z0.s, z16.s", "fmul z1.s, z1.s, z17.s", "fmul z2.s, z2.s, z18.s", "fmul z3.s, z3.s, z19.s",
        "fmla z20.s, p0/m, z0.s, z4.s", "fmla z21.s, p0/m, z1.s, z4.s", "fmla z22.s, p0/m, z2.s, z4.s", "fmla z23.s, p0/m, z3.s, z4.s",
        "st1w z20.s, p0, [{ta}]", "st1w z21.s, p0, [{ta}, #1, mul vl]", "st1w z22.s, p0, [{ta}, #2, mul vl]", "st1w z23.s, p0, [{ta}, #3, mul vl]",
        "add {ta}, {ta}, {st}", "add {ua}, {ua}, #4", "add x12, x12, #1", "cmp x12, {n}", "b.lt 3b",
        "ptrue p1.b", "add {xs}, {xs}, #64", "subs {sg}, {sg}, #1", "b.ne 1b", "smstop",
        w0 = inout(reg) w => _, w1 = inout(reg) w.add(pb) => _, w2 = inout(reg) w.add(2 * pb) => _, w3 = inout(reg) w.add(3 * pb) => _,
        x0 = inout(reg) x => _, k = out(reg) _, sp = in(reg) steps, r0 = inout(reg) rs => _, rb = in(reg) all * 64, xs = inout(reg) xs => _, sg = inout(reg) sg => _,
        y = in(reg) y, ta = out(reg) _, ua = out(reg) _, st = in(reg) stride * 4, n = in(reg) n, ad = in(reg) if add { 64usize } else { 0 });
} }

/// The second plane: what the first one's rounding left of x, in steps of s / 254.
pub unsafe fn quant2(x: *const f32, n: usize, q: *const i8, s: *const f32, q2: *mut i8, s2: *mut f32, bs: Option<*mut i32>) { unsafe {
    let sg = seg(n);
    for i in (0..n).step_by(16) {
        let s = *s.add(i / sg);
        let k = if s > 0.0 { 254.0 / s } else { 0.0 };
        if i % sg == 0 { *s2.add(i / sg) = s / 254.0; }
        let v = vld1q_s8(q.add(i));
        let (a, b) = (vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
        let w = [vmovl_s16(vget_low_s16(a)), vmovl_high_s16(a), vmovl_s16(vget_low_s16(b)), vmovl_high_s16(b)];
        let c = |j: usize| vcvtnq_s32_f32(vmulq_n_f32(vfmsq_n_f32(vld1q_f32(x.add(i + 4 * j)), vcvtq_f32_s32(w[j]), s), k));
        let (a, b) = (vcombine_s16(vqmovn_s32(c(0)), vqmovn_s32(c(1))), vcombine_s16(vqmovn_s32(c(2)), vqmovn_s32(c(3))));
        let v = vcombine_s8(vqmovn_s16(a), vqmovn_s16(b));
        vst1q_s8(q2.add(i), v);
        if let Some(b) = bs { *b.add(i / 16) = vaddlvq_s8(v) as i32; }
    }
} }
/// Symmetric int8, a scale per SEG values (to s), and the sums of 16 when asked for.
pub unsafe fn quant(x: *const f32, n: usize, q: *mut i8, s: *mut f32, bs: Option<*mut i32>) { unsafe {
    let sg = seg(n);
    for g in 0..n / sg {
        let (x, q) = (x.add(g * sg), q.add(g * sg));
        let mut m = [vdupq_n_f32(0.0); 4];
        for i in (0..sg).step_by(16) { for j in 0..4 { m[j] = vmaxq_f32(m[j], vabsq_f32(vld1q_f32(x.add(i + 4 * j)))); } }
        let mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])));
        let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
        for i in (0..sg).step_by(16) {
            let c = |j: usize| vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x.add(i + 4 * j)), inv));
            let (a, b) = (vcombine_s16(vmovn_s32(c(0)), vmovn_s32(c(1))), vcombine_s16(vmovn_s32(c(2)), vmovn_s32(c(3))));
            let v = vcombine_s8(vmovn_s16(a), vmovn_s16(b));
            vst1q_s8(q.add(i), v);
            if let Some(b) = bs { *b.add((g * sg + i) / 16) = vaddlvq_s8(v) as i32; }
        }
        *s.add(g) = mx / 127.0;
    }
} }

#[inline(always)]
pub unsafe fn exp4(x: float32x4_t) -> float32x4_t { unsafe {
    let x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0)), vdupq_n_f32(-87.0));
    let n = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
    let r = vfmsq_n_f32(vfmsq_n_f32(x, n, 0.693_145_75), n, 1.428_606_8e-6);
    let mut p = vdupq_n_f32(1.987_569_1e-4 * 7.0);
    for c in [8.333_333e-3, 4.166_666_6e-2, 1.666_666_7e-1, 0.5, 1.0, 1.0] { p = vfmaq_f32(vdupq_n_f32(c), p, r); }
    vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32::<23>(vcvtq_s32_f32(n))))
} }
#[inline(always)]
pub unsafe fn sig4(x: float32x4_t) -> float32x4_t { unsafe {
    let o = vdupq_n_f32(1.0);
    vdivq_f32(o, vaddq_f32(o, exp4(vnegq_f32(x))))
} }
/// x = silu(k x)
pub unsafe fn silu(x: *mut f32, n: usize, k: f32) { unsafe {
    for i in (0..n).step_by(4) { let v = vmulq_n_f32(vld1q_f32(x.add(i)), k); vst1q_f32(x.add(i), vmulq_f32(v, sig4(v))); }
} }
/// g = silu(g) u
pub unsafe fn silu_mul(g: *mut f32, u: *const f32, n: usize) { unsafe {
    for i in (0..n).step_by(4) { let v = vld1q_f32(g.add(i)); vst1q_f32(g.add(i), vmulq_f32(vmulq_f32(v, sig4(v)), vld1q_f32(u.add(i)))); }
} }
/// x *= sigmoid(g)
pub unsafe fn sig_mul(x: *mut f32, g: *const f32, n: usize) { unsafe {
    for i in (0..n).step_by(4) { vst1q_f32(x.add(i), vmulq_f32(vld1q_f32(x.add(i)), sig4(vld1q_f32(g.add(i))))); }
} }
pub unsafe fn axpy(y: *mut f32, a: f32, x: *const f32, n: usize) { unsafe {
    for i in (0..n).step_by(16) { for j in [0, 4, 8, 12] { vst1q_f32(y.add(i + j), vfmaq_n_f32(vld1q_f32(y.add(i + j)), vld1q_f32(x.add(i + j)), a)); } }
} }
pub unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 { unsafe {
    let mut s = [vdupq_n_f32(0.0); 8];
    let mut i = 0;
    while i + 32 <= n { for j in 0..8 { s[j] = vfmaq_f32(s[j], vld1q_f32(a.add(i + 4 * j)), vld1q_f32(b.add(i + 4 * j))); } i += 32; }
    let mut t = s[0];
    for v in &s[1..] { t = vaddq_f32(t, *v); }
    let mut t = vaddvq_f32(t);
    while i < n { t += *a.add(i) * *b.add(i); i += 1; }
    t
} }
/// o[v][r] = the product of a's rows r0..r1 with x's rows 0..n (f32, cols wide), four by four.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm(a: *const f32, cols: usize, r0: usize, r1: usize, x: *const f32, n: usize, o: *mut f32, stride: usize) { unsafe {
    for v in (0..n).step_by(4) {
        let nv = (n - v).min(4);
        for r in (r0..r1).step_by(4) {
            let mut s = [[vdupq_n_f32(0.0); 4]; 4];
            for c in (0..cols).step_by(4) {
                let w = [0, 1, 2, 3].map(|i| vld1q_f32(a.add((r + i) * cols + c)));
                for j in 0..4 {
                    let y = vld1q_f32(x.add((v + j.min(nv - 1)) * cols + c));
                    for i in 0..4 { s[j][i] = vfmaq_f32(s[j][i], w[i], y); }
                }
            }
            for j in 0..nv {
                let t = vpaddq_f32(vpaddq_f32(s[j][0], s[j][1]), vpaddq_f32(s[j][2], s[j][3]));
                vst1q_f32(o.add((v + j) * stride + r), t);
            }
        }
    }
} }
/// out = x w / rms(x)
pub unsafe fn rms(out: *mut f32, x: *const f32, w: *const f32, n: usize) { unsafe {
    let s = vdupq_n_f32(1.0 / (dot(x, x, n) / n as f32 + 1e-6).sqrt());
    for i in (0..n).step_by(4) { vst1q_f32(out.add(i), vmulq_f32(vmulq_f32(vld1q_f32(x.add(i)), s), vld1q_f32(w.add(i)))); }
} }
/// One gated DeltaNet step over `rows` rows of a head's 128-wide state: S = alpha S + beta (v - alpha S k) k', o = S q / sqrt(128).
/// The base state is read from `s` and the new one written to `d` (they may be the same).
#[allow(clippy::too_many_arguments)]
pub unsafe fn delta(s: *const f32, d: *mut f32, rows: usize, q: *const f32, k: *const f32, v: *const f32, alpha: f32, beta: f32, o: *mut f32) { unsafe {
    let kq = dot(k, q, 128);
    let sc = 1.0 / 128f32.sqrt();
    for r in 0..rows {
        let (a, b) = (s.add(r * 128), d.add(r * 128));
        let (mut sk, mut sq) = ([vdupq_n_f32(0.0); 8], [vdupq_n_f32(0.0); 8]);
        for i in (0..128).step_by(32) { for j in 0..8 {
            let x = vld1q_f32(a.add(i + 4 * j));
            sk[j] = vfmaq_f32(sk[j], x, vld1q_f32(k.add(i + 4 * j)));
            sq[j] = vfmaq_f32(sq[j], x, vld1q_f32(q.add(i + 4 * j)));
        } }
        let sum = |s: [float32x4_t; 8]| vaddvq_f32(vaddq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])), vaddq_f32(vaddq_f32(s[4], s[5]), vaddq_f32(s[6], s[7]))));
        let e = (*v.add(r) - alpha * sum(sk)) * beta;
        for i in (0..128).step_by(16) { for j in [0, 4, 8, 12] {
            vst1q_f32(b.add(i + j), vfmaq_n_f32(vmulq_n_f32(vld1q_f32(a.add(i + j)), alpha), vld1q_f32(k.add(i + j)), e));
        } }
        *o.add(r) = (alpha * sum(sq) + e * kq) * sc;
    }
} }
/// y = silu of the 4-tap convolution of the rows a with the taps w (`ws` apart), n channels.
pub unsafe fn taps4(a: [*const f32; 4], w: *const f32, ws: usize, y: *mut f32, n: usize) {
    unsafe {
        for c in (0..n).step_by(4) {
            let mut s = vmulq_f32(vld1q_f32(a[0].add(c)), vld1q_f32(w.add(c)));
            for k in 1..4 {
                s = vfmaq_f32(s, vld1q_f32(a[k].add(c)), vld1q_f32(w.add(k * ws + c)));
            }
            vst1q_f32(y.add(c), vmulq_f32(s, sig4(s)));
        }
    }
}
/// o = the mean of the four streams x (`xs` apart), each times the sigmoid of its gate (`gs` apart), w positions.
pub unsafe fn gate4(x: *const f32, xs: usize, g: *const f32, gs: usize, o: *mut f32, w: usize) {
    unsafe {
        for i in (0..w).step_by(4) {
            let mut a = vdupq_n_f32(0.0);
            for s in 0..4 {
                a = vfmaq_f32(a, vld1q_f32(x.add(s * xs + i)), sig4(vld1q_f32(g.add(s * gs + i))));
            }
            vst1q_f32(o.add(i), vmulq_n_f32(a, 0.25));
        }
    }
}
/// r += k + silu(the 4-tap convolution of the rows x with the taps w), n channels; a null row is all zeros.
pub unsafe fn ngram_add(r: *mut f32, k: *const f32, x: [*const f32; 4], w: *const f32, n: usize) {
    unsafe {
        for c in (0..n).step_by(4) {
            let mut a = vdupq_n_f32(0.0);
            for j in 0..4 {
                let x = if x[j].is_null() { vdupq_n_f32(0.0) } else { vld1q_f32(x[j].add(c)) };
                a = vfmaq_f32(a, x, vld1q_f32(w.add(j * n + c)));
            }
            let y = vaddq_f32(vld1q_f32(k.add(c)), vmulq_f32(a, sig4(a)));
            vst1q_f32(r.add(c), vaddq_f32(vld1q_f32(r.add(c)), y));
        }
    }
}
pub unsafe fn to_f16(d: *mut u16, s: *const f32, n: usize) {
    unsafe {
        for i in (0..n).step_by(4) {
            let h: uint16x4_t;
            let x = vld1q_f32(s.add(i));
            asm!("fcvtn {0:v}.4h, {1:v}.4s", out(vreg) h, in(vreg) x, options(pure, nomem, nostack));
            vst1_u16(d.add(i), h);
        }
    }
}
/// The sum of exp(x - mx).
pub unsafe fn sum_exp(l: &[f32], mx: f32) -> f32 {
    unsafe {
        let mut s = vdupq_n_f32(0.0);
        for c in l.chunks_exact(4) {
            s = vaddq_f32(s, exp4(vsubq_f32(vld1q_f32(c.as_ptr()), vdupq_n_f32(mx))));
        }
        vaddvq_f32(s)
    }
}
