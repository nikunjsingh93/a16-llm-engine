//! Kernels. Every weight matrix is stored in panels of 16 rows, 4 columns of each row at a time (64 bytes a step).
//! One step is one SME register for SMOPA and four NEON registers for SDOT-by-lane, so both units read the same bytes
//! and form the same exact integer sums.
use std::arch::{aarch64::*, asm};

/// Weights and activations have one scale per SEG columns. Scales lie as [panel or group][segment][16].
pub const SEG: usize = 256;

/// A dense matrix as int8.
pub struct W8 { pub f: *mut f32, pub rows: usize, pub cols: usize, pub p: *mut i8, pub rs: Vec<f32> }
unsafe impl Sync for W8 {}
unsafe impl Send for W8 {}
impl W8 {
    pub fn new(rows: usize, cols: usize) -> W8 {
        let r = rows.div_ceil(32) * 32;
        W8 { f: crate::sys::alloc(r * cols), rows, cols, p: crate::sys::alloc(r * cols), rs: vec![0.0; r * cols / SEG] }
    }
    pub fn padded(&self) -> usize { self.rows.div_ceil(32) * 32 }
    /// Writes row r from f32.
    ///
    /// # Safety
    /// One writer a row.
    pub unsafe fn set_row(&self, r: usize, v: &[f32]) { unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr(), self.f.add(r * self.cols), self.cols);
        let b = self.p.add(r / 16 * 16 * self.cols + r % 16 * 4);
        for (s, v) in v.chunks_exact(SEG).enumerate() {
            let mx = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
            *(self.rs.as_ptr().add(r / 16 * 16 * (self.cols / SEG) + s * 16 + r % 16) as *mut f32) = mx / 127.0;
            for (c, x) in v.iter().enumerate() { let c = c + s * SEG; *b.add(c / 4 * 64 + c % 4) = (x * inv).round_ties_even() as i8; }
        }
    } }
}
/// K-quant experts (4, 5 or 6 bits): w = rs (m q - o), with m and o small integers for every 32 (6 bits: 16) columns.
pub struct Kq { pub src: Vec<(usize, usize, usize, u32)>, pub bits: usize, pub rows: usize, pub cols: usize, pub stride: usize, pub p: *mut u8, pub rs: Vec<f32> }
unsafe impl Sync for Kq {}
unsafe impl Send for Kq {}
pub const fn sub_bytes(bits: usize) -> usize { match bits { 4 => 48 + 256, 5 => 48 + 256 + 64, _ => 32 + 256 + 128 } }
pub const fn shift(bits: usize) -> i32 { if bits == 5 { 6 } else { 5 } }
impl Kq {
    pub fn new(bits: usize, rows: usize, cols: usize, n: usize) -> Kq {
        let stride = rows / 16 * (cols / 32) * sub_bytes(bits);
        Kq { src: vec![], bits, rows, cols, stride, p: crate::sys::alloc(stride * n), rs: vec![0.0; rows * n * cols / SEG] }
    }
    /// Writes 16 rows of expert e: their integers, and their steps and offsets per 16 columns.
    ///
    /// # Safety
    /// One writer a panel.
    pub unsafe fn set_panel(&self, e: usize, r0: usize, q: &[u8], st: &[f32], off: &[f32]) { unsafe {
        let (c, g) = (self.cols, self.cols / 16);
        let ns = c / SEG;
        let mut rs = vec![[0f32; 16]; ns];
        for r in 0..16 { for s in 0..ns {
            let mx = st[r * g + s * 16..][..16].iter().fold(0f32, |m, x| m.max(x.abs()));
            rs[s][r] = mx / if self.bits == 6 { 127.0 } else { 255.0 };
            *(self.rs.as_ptr().add((e * self.rows + r0) * ns + s * 16 + r) as *mut f32) = rs[s][r];
        } }
        let sb = sub_bytes(self.bits);
        for b in 0..c / 32 {
            let p = self.p.add(e * self.stride + (r0 / 16 * (c / 32) + b) * sb);
            let rs = &rs[b / 8];
            let dv = |x: f32, r: usize| if rs[r] > 0.0 { (x / rs[r]).round() } else { 0.0 };
            for r in 0..16 {
                if self.bits == 6 {
                    *p.add(r) = dv(st[r * g + 2 * b], r) as i8 as u8;
                    *p.add(16 + r) = dv(st[r * g + 2 * b + 1], r) as i8 as u8;
                } else {
                    *p.add(r) = dv(st[r * g + 2 * b], r) as u8;
                    (p.add(16) as *mut i16).add(r).write_unaligned(dv(off[r * g + 2 * b], r) as i16);
                }
            }
            let (nib, ext) = (p.add(if self.bits == 6 { 32 } else { 48 }), p.add(if self.bits == 6 { 288 } else { 304 }));
            for cg in 0..8 { for r in 0..16 { for k in 0..4 {
                let v = q[r * c + b * 32 + cg * 4 + k];
                let i = r * 4 + k; // 0..64 inside the step
                *nib.add(cg * 32 + i / 32 * 16 + i % 16) |= (v & 15) << (i / 16 % 2 * 4);
                if self.bits == 5 { *ext.add(cg * 8 + i / 8) |= (v >> 4) << (i % 8); }
                if self.bits == 6 { *ext.add(cg * 16 + i % 16) |= (v >> 4) << (i / 16 * 2); }
            } } }
        }
    } }
}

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

/// One dense panel times NV plain vectors.
unsafe fn w8_panel<const NV: usize>(w: *const i8, cols: usize, rs: *const f32, x: &[*const i8], xs: &[*const f32], y: &[*mut f32]) { unsafe {
    let mut f = [[vdupq_n_f32(0.0); 4]; NV];
    for s in 0..cols / SEG {
        let mut acc = [[vdupq_n_s32(0); 4]; NV];
        for c in s * 16..s * 16 + 16 {
            let p = w.add(c * 256);
            let mut xv = [vdupq_n_s8(0); NV];
            for v in 0..NV { xv[v] = vld1q_s8(x[v].add(c * 16)); }
            for l in 0..4 {
                let q = p.add(l * 64);
                let ws = [vld1q_s8(q), vld1q_s8(q.add(16)), vld1q_s8(q.add(32)), vld1q_s8(q.add(48))];
                for v in 0..NV { dot4(&mut acc[v], &ws, xv[v], l); }
            }
        }
        for v in 0..NV { fold(&mut f[v], &acc[v], rs.add(s * 16), *xs[v].add(s)); }
    }
    for v in 0..NV { put(&f[v], y[v]); }
} }
/// One K-quant panel times NV plain vectors; bs holds each vector's sums of 16.
unsafe fn kq_panel<const B: usize, const NV: usize>(w: *const u8, cols: usize, rs: *const f32, x: &[*const i8], bs: &[*const i32], xs: &[*const f32], y: &[*mut f32]) { unsafe {
    let z = vdupq_n_s32(0);
    let mut tot = [[z; 4]; NV];
    let mut f = [[vdupq_n_f32(0.0); 4]; NV];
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
        if b % 8 == 7 {
            for v in 0..NV { fold(&mut f[v], &tot[v], rs.add(b / 8 * 16), *xs[v].add(b / 8)); }
            tot = [[z; 4]; NV];
        }
    }
    for v in 0..NV { put(&f[v], y[v]); }
} }
fn gold(n: &str) -> bool { GOLD.get_or_init(|| std::env::var("GOLD").unwrap_or_default().split(',').map(|s| s.to_string()).collect()).iter().any(|s| n.contains(s.as_str())) }
fn nm(rows: usize, cols: usize, r: usize) -> &'static str { match (rows, cols) {
    (12352, _) => ["rec q", "rec k", "rec v", "rec v", "rec z", "rec z", if r < 12320 { "rec beta" } else { "rec alpha" }][r / 2048],
    (9856, _) => if r >= 9216 { "att index" } else if r >= 8704 { "att v" } else if r >= 8192 { "att k" } else if r % 512 < 256 { "att q" } else { "att gate" },
    (260, _) => if r < 256 { "mixdown" } else { "inject" }, (8192, 256) => "mixup", (2048, 4096) => "rec out", (2048, 2048) => "att out", (1024, 2048) => "shared gu", (2048, 512) => "shared down", (248320, _) => "head", _ => "other" } }
unsafe fn err(name: &'static str, f: *const f32, n: usize, x: &Vx, got: &mut f32) { unsafe {
    let hp = HP.load(Relaxed);
    let g = dot(f, x.f, n);
    if hp & 1 != 0 {
        let h: Vec<f32> = (0..n).map(|c| *x.q.add(c) as f32 * *x.s.add(c / SEG)).collect();
        let a = dot(f, h.as_ptr(), n);
        let mut e = ERR.lock().unwrap();
        let e = e.entry(name.to_string()).or_default();
        e[0] += (g * g) as f64; e[1] += ((*got - g) as f64).powi(2); e[2] += ((a - g) as f64).powi(2); e[3] += ((*got - a) as f64).powi(2);
    }
    if hp & 2 != 0 && gold(name) { *got = g; }
} }
/// Vectors as the decode kernels read them: the int8s, their scales (one per SEG) and their sums of 16.
#[derive(Clone, Copy)]
pub struct Vx { pub q: *const i8, pub s: *const f32, pub b: *const i32, pub f: *const f32 }
pub static ERR: std::sync::Mutex<std::collections::BTreeMap<String, [f64; 4]>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
use std::sync::atomic::Ordering::Relaxed;
pub static GOLD: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
pub static HP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
unsafe impl Sync for Vx {}
unsafe impl Send for Vx {}

/// Panels a..b of a dense matrix times 1 to 4 vectors; y[v] is vector v's whole output.
pub unsafe fn w8_vec(w: &W8, a: usize, b: usize, x: &[Vx], y: &[*mut f32]) { unsafe {
    w8_vec_(w, a, b, x, y);
    if HP.load(Relaxed) != 0 {
        for r in a * 16..(b * 16).min(w.rows) { for (x, y) in x.iter().zip(y) {
            let n = nm(w.rows, w.cols, r);
            if HP.load(Relaxed) & 1 != 0 || gold(n) { err(n, w.f.add(r * w.cols), w.cols, x, &mut *y.add(r)); }
        } }
    }
} }
unsafe fn w8_vec_(w: &W8, a: usize, b: usize, x: &[Vx], y: &[*mut f32]) { unsafe {
    let n = x.len();
    let (mut q, mut s, mut o) = ([std::ptr::null(); 4], [std::ptr::null::<f32>(); 4], [std::ptr::null_mut(); 4]);
    for v in 0..n { q[v] = x[v].q; s[v] = x[v].s; }
    for p in a..b {
        for v in 0..n { o[v] = y[v].add(p * 16); }
        let (wp, rs) = (w.p.add(p * 16 * w.cols), w.rs.as_ptr().add(p * 16 * (w.cols / SEG)));
        match n {
            1 => w8_panel::<1>(wp, w.cols, rs, &q, &s, &o), 2 => w8_panel::<2>(wp, w.cols, rs, &q, &s, &o),
            3 => w8_panel::<3>(wp, w.cols, rs, &q, &s, &o), _ => w8_panel::<4>(wp, w.cols, rs, &q, &s, &o),
        }
    }
} }
pub unsafe fn kq_vec(w: &Kq, e: usize, a: usize, b: usize, x: &[Vx], y: &[*mut f32]) { unsafe {
    kq_vec_(w, e, a, b, x, y);
    if HP.load(Relaxed) != 0 {
        let nme = if w.cols == 2048 { "expert gu" } else { "expert down" };
        if HP.load(Relaxed) & 1 == 0 && !gold(nme) { return; }
        let (mut q, mut st, mut of, mut f) = (vec![0u8; w.cols], vec![0f32; w.cols], vec![0f32; w.cols], vec![0f32; w.cols]);
        for r in a * 16..b * 16 {
            let s = w.src[r * w.src.len() / w.rows];
            let d = std::slice::from_raw_parts((s.0 as *const u8).add((e * s.1 + r % s.1) * s.2), s.2);
            crate::gguf::krow(s.3, d, &mut q, &mut st[..w.cols / 16], &mut of[..w.cols / 16]);
            for c in 0..w.cols { f[c] = st[c / 16] * q[c] as f32 - of[c / 16]; }
            for (x, y) in x.iter().zip(y) { err(nme, f.as_ptr(), w.cols, x, &mut *y.add(r)); }
        }
    }
} }
unsafe fn kq_vec_(w: &Kq, e: usize, a: usize, b: usize, x: &[Vx], y: &[*mut f32]) { unsafe {
    let n = x.len();
    let (mut q, mut s, mut o, mut bs) = ([std::ptr::null(); 4], [std::ptr::null::<f32>(); 4], [std::ptr::null_mut(); 4], [std::ptr::null(); 4]);
    for v in 0..n { q[v] = x[v].q; s[v] = x[v].s; bs[v] = x[v].b; }
    for p in a..b {
        for v in 0..n { o[v] = y[v].add(p * 16); }
        let (wp, rs) = (w.p.add(e * w.stride + p * (w.cols / 32) * sub_bytes(w.bits)), w.rs.as_ptr().add((e * w.rows + p * 16) * (w.cols / SEG)));
        macro_rules! go { ($b:literal) => { match n {
            1 => kq_panel::<$b, 1>(wp, w.cols, rs, &q, &bs, &s, &o), 2 => kq_panel::<$b, 2>(wp, w.cols, rs, &q, &bs, &s, &o),
            3 => kq_panel::<$b, 3>(wp, w.cols, rs, &q, &bs, &s, &o), _ => kq_panel::<$b, 4>(wp, w.cols, rs, &q, &bs, &s, &o),
        } } }
        match w.bits { 4 => go!(4), 5 => go!(5), _ => go!(6) }
    }
} }

/// Expands one K-quant matrix into int8 panels (w8 = (m q - o) >> shift), for the batch kernels.
pub unsafe fn expand(w: &Kq, e: usize, out: *mut i8, rs: &mut [f32]) { unsafe {
    match w.bits { 4 => expand_b::<4, 5>(w, e, out, rs), 5 => expand_b::<5, 6>(w, e, out, rs), _ => expand_b::<6, 5>(w, e, out, rs) }
} }
unsafe fn expand_b<const B: usize, const S: i32>(w: &Kq, e: usize, out: *mut i8, rs: &mut [f32]) { unsafe {
    let k = (1 << S) as f32;
    let n = w.rows * (w.cols / SEG);
    for (o, r) in rs[..n].iter_mut().zip(&w.rs[e * n..]) { *o = r * k; }
    let nsub = w.rows / 16 * (w.cols / 32);
    const IX: [[u8; 16]; 4] = { let mut t = [[0; 16]; 4]; let mut i = 0; while i < 64 { t[i / 16][i % 16] = (i / 4) as u8; i += 1; } t };
    for b in 0..nsub {
        let p = w.p.add(e * w.stride + b * sub_bytes(B));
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
    for g in 0..cols / SEG { for i in 0..16 { *out.add(g * 16 + i) = *s[i].add(g); } }
} }

/// int8 panels: data, columns, scales.
#[derive(Clone, Copy)]
pub struct Pan { pub p: *const i8, pub cols: usize, pub rs: *const f32 }
/// Packed vectors: groups of 16 (16 cols bytes each), their scales, and how many are real.
#[derive(Clone, Copy)]
pub struct Pk { pub p: *const i8, pub xs: *const f32, pub n: usize }
unsafe impl Sync for Pk {}

/// Rows r0..r1 (multiples of 32) times the packed vectors; row r of vector v goes to y[v stride + r - r0].
pub unsafe fn mul(sme: bool, w: Pan, r0: usize, r1: usize, x: Pk, y: *mut f32, stride: usize) { unsafe {
    let (pb, sg, g) = (16 * w.cols, w.cols / SEG, x.n.div_ceil(16));
    let mut v = 0;
    while v < g {
        let n = x.n - v * 16;
        let (xp, xs, yo) = (x.p.add(v * pb), x.xs.add(v * 16 * sg), y.add(v * 16 * stride));
        let (wp, rs) = (|r: usize| w.p.add(r * w.cols) as *const i8, |r: usize| w.rs.add(r * sg));
        if sme && n > 16 {
            for r in (r0..r1).step_by(32) { sme_32x32(wp(r), pb, xp, sg, rs(r), xs, yo.add(r - r0), stride, 16, (n - 16).min(16)); }
            v += 2;
            continue;
        }
        let n = n.min(16);
        let mut r = r0;
        while sme && r + 64 <= r1 { sme_64x16(wp(r), pb, xp, sg, rs(r), xs, yo.add(r - r0), stride, n); r += 64; }
        while sme && r < r1 { sme_32x32(wp(r), pb, xp, sg, rs(r), xs, yo.add(r - r0), stride, n, 0); r += 32; }
        while r < r1 { neon_16x16(wp(r), xp, sg, rs(r), xs, yo.add(r - r0), stride, n); r += 16; }
        v += 1;
    }
} }
unsafe fn neon_16x16(w: *const i8, x: *const i8, sg: usize, rs: *const f32, xs: *const f32, y: *mut f32, stride: usize, n: usize) { unsafe {
    for g in 0..n.div_ceil(4) {
        let mut f = [[vdupq_n_f32(0.0); 4]; 4];
        for s in 0..sg {
            let mut acc = [[vdupq_n_s32(0); 4]; 4];
            for k in s * 64..s * 64 + 64 {
                let p = w.add(k * 64);
                let ws = [vld1q_s8(p), vld1q_s8(p.add(16)), vld1q_s8(p.add(32)), vld1q_s8(p.add(48))];
                let xv = vld1q_s8(x.add(k * 64 + g * 16));
                for v in 0..4 { dot4(&mut acc[v], &ws, xv, v); }
            }
            for v in 0..4 { fold(&mut f[v], &acc[v], rs.add(s * 16), *xs.add(s * 16 + g * 4 + v)); }
        }
        for v in 0..4.min(n - g * 4) { put(&f[v], y.add((g * 4 + v) * stride)); }
    }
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
unsafe fn sme_32x32(w: *const i8, pb: usize, x: *const i8, sg: usize, rs: *const f32, xs: *const f32, y: *mut f32, stride: usize, na: usize, nb: usize) { unsafe {
    sme!("pfalse p1.b", "1:", "zero {{za}}", "mov {k}, #64",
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
        x1 = inout(reg) if nb > 0 { x.add(pb) } else { x } => _, k = out(reg) _, r0 = inout(reg) rs => _, r1 = inout(reg) rs.add(16 * sg) => _,
        sa = inout(reg) xs => _, sb = inout(reg) if nb > 0 { xs.add(16 * sg) } else { xs } => _, sg = inout(reg) sg => _,
        ya = in(reg) y, yb = in(reg) y.wrapping_add(16 * stride), ta = out(reg) _, tb = out(reg) _, ua = out(reg) _, ub = out(reg) _,
        st = in(reg) stride * 4, na = in(reg) na, nb = in(reg) nb);
} }
#[allow(clippy::too_many_arguments)]
unsafe fn sme_64x16(w: *const i8, pb: usize, x: *const i8, sg: usize, rs: *const f32, xs: *const f32, y: *mut f32, stride: usize, n: usize) { unsafe {
    sme!("pfalse p1.b", "1:", "zero {{za}}", "mov {k}, #64",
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
        x0 = inout(reg) x => _, k = out(reg) _, r0 = inout(reg) rs => _, rb = in(reg) sg * 64, xs = inout(reg) xs => _, sg = inout(reg) sg => _,
        y = in(reg) y, ta = out(reg) _, ua = out(reg) _, st = in(reg) stride * 4, n = in(reg) n);
} }

/// Symmetric int8, a scale per SEG values (to s), and the sums of 16 when asked for.
pub unsafe fn quant(x: *const f32, n: usize, q: *mut i8, s: *mut f32, bs: Option<*mut i32>) { unsafe {
    for g in 0..n / SEG {
        let (x, q) = (x.add(g * SEG), q.add(g * SEG));
        let mut m = [vdupq_n_f32(0.0); 4];
        for i in (0..SEG).step_by(16) { for j in 0..4 { m[j] = vmaxq_f32(m[j], vabsq_f32(vld1q_f32(x.add(i + 4 * j)))); } }
        let mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])));
        let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
        for i in (0..SEG).step_by(16) {
            let c = |j: usize| vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x.add(i + 4 * j)), inv));
            let (a, b) = (vcombine_s16(vmovn_s32(c(0)), vmovn_s32(c(1))), vcombine_s16(vmovn_s32(c(2)), vmovn_s32(c(3))));
            let v = vcombine_s8(vmovn_s16(a), vmovn_s16(b));
            vst1q_s8(q.add(i), v);
            if let Some(b) = bs { *b.add((g * SEG + i) / 16) = vaddlvq_s8(v) as i32; }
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
pub fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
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
