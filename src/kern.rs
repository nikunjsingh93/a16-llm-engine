//! Kernels. Every weight matrix is stored in panels of 16 rows, 4 columns of each row at a time (64 bytes a step).
//! One step is one SME register for SMOPA and four NEON registers for SDOT-by-lane, so both units read the same bytes
//! and form the same exact integer sums.

/// Weights and activations have one scale per SEG columns. Scales lie as [panel or group][segment][16].
pub const SEG: usize = 512;
pub const fn seg(cols: usize) -> usize { if cols < SEG { cols } else { SEG } }
pub const fn segs(cols: usize) -> usize { cols / seg(cols) }

/// A dense matrix as int8.
#[cfg_attr(not(gpu), allow(dead_code))]
pub struct W8 { pub rows: usize, pub cols: usize, pub p: *mut i8, pub rs: Vec<f32>,
    /// where it lies on a graphics card, if there is one; then p and rs are empty
    pub dev: crate::model::card::Dev }
unsafe impl Sync for W8 {}
unsafe impl Send for W8 {}
impl W8 {
    pub fn new(rows: usize, cols: usize) -> W8 {
        let r = rows.div_ceil(32) * 32;
        #[allow(unused_mut)]
        let mut p = None;
        #[cfg(gpu)]
        if crate::radeon::vk::vk().is_some() { p = crate::radeon::vk::weights(r, cols); }
        W8 { rows, cols, p: p.unwrap_or_else(|| crate::sys::alloc(r * cols)), rs: vec![0.0; r * segs(cols)], dev: Default::default() }
    }
    pub fn padded(&self) -> usize { self.rows.div_ceil(32) * 32 }
    /// Writes row r from f32.
    ///
    /// # Safety
    /// One writer a row.
    pub unsafe fn set_row(&self, r: usize, v: &[f32]) { unsafe {
        let b = self.p.add(r / 16 * 16 * self.cols + r % 16 * 4);
        for (s, v) in v.chunks_exact(seg(self.cols)).enumerate() {
            let mx = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
            *(self.rs.as_ptr().add(r / 16 * 16 * segs(self.cols) + s * 16 + r % 16) as *mut f32) = mx / 127.0;
            for (c, x) in v.iter().enumerate() { let c = c + s * seg(self.cols); *b.add(c / 4 * 64 + c % 4) = (x * inv).round_ties_even() as i8; }
        }
    } }
}
/// K-quant experts (4, 5 or 6 bits): w = rs (m q - o), with m and o small integers for every 32 (6 bits: 16) columns.
#[cfg_attr(not(gpu), allow(dead_code))]
pub struct Kq { pub bits: usize, pub rows: usize, pub cols: usize, pub stride: usize, pub p: *mut u8, pub rs: Vec<f32>,
    /// where not all experts are in memory: their records, and where in one this matrix begins (its scales follow it)
    pub tab: Option<&'static Tab>, pub off: usize }
/// A layer's experts' records (gpu/cache.rs); null while one is not in memory.
pub type Tab = [std::sync::atomic::AtomicPtr<u8>; 256];
/// An expert's record. Waits for it if it is still on its way.
#[inline]
#[cfg_attr(not(gpu), allow(dead_code))]
pub fn record(t: &Tab, e: usize) -> *const u8 {
    loop {
        let p = t[e].load(std::sync::atomic::Ordering::Acquire);
        if !p.is_null() { return p; }
        std::hint::spin_loop();
    }
}
unsafe impl Sync for Kq {}
unsafe impl Send for Kq {}
pub const fn sub_bytes(bits: usize) -> usize { match bits { 4 => 48 + 256, 5 => 48 + 256 + 64, _ => 32 + 256 + 128 } }
pub const fn shift(bits: usize) -> i32 { if bits == 5 { 6 } else { 5 } }
impl Kq {
    pub fn new(bits: usize, rows: usize, cols: usize, n: usize) -> Kq {
        let stride = rows / 16 * (cols / 32) * sub_bytes(bits);
        #[allow(unused_mut)]
        let mut p = None;
        #[cfg(gpu)]
        if crate::radeon::vk::vk().is_some() { p = crate::radeon::vk::experts(stride * n, rows * n * segs(cols)); }
        Kq { bits, rows, cols, stride, p: p.unwrap_or_else(|| crate::sys::alloc(stride * n)), rs: vec![0.0; rows * n * segs(cols)], tab: None, off: 0 }
    }
    /// Expert e's data and scales.
    ///
    /// # Safety
    /// e is one of them.
    #[inline(always)]
    #[cfg_attr(not(gpu), allow(dead_code))]
    pub unsafe fn ex(&self, e: usize) -> (*const u8, *const f32) { unsafe {
        match self.tab {
            None => (self.p.add(e * self.stride), self.rs.as_ptr().add(e * self.rows * segs(self.cols))),
            Some(t) => { let p = record(t, e).add(self.off); (p, p.add(self.stride) as *const f32) }
        }
    } }
    /// Writes 16 rows of expert e: their integers, and their steps and offsets per 16 columns.
    ///
    /// # Safety
    /// One writer a panel.
    pub unsafe fn set_panel(&self, e: usize, r0: usize, q: &[u8], st: &[f32], off: &[f32]) { unsafe {
        let (c, g) = (self.cols, self.cols / 16);
        let (ns, ps) = (segs(c), seg(c) / 16);
        let mut rs = vec![[0f32; 16]; ns];
        for r in 0..16 { for s in 0..ns {
            let mx = st[r * g + s * ps..][..ps].iter().fold(0f32, |m, x| m.max(x.abs()));
            rs[s][r] = mx / if self.bits == 6 { 127.0 } else { 255.0 };
            *(self.rs.as_ptr().add((e * self.rows + r0) * ns + s * 16 + r) as *mut f32) = rs[s][r];
        } }
        let sb = sub_bytes(self.bits);
        for b in 0..c / 32 {
            let p = self.p.add(e * self.stride + (r0 / 16 * (c / 32) + b) * sb);
            let rs = &rs[b * 2 / ps];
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

/// Vectors as the decode kernels read them: the int8s, their scales (one per SEG) and their sums of 16.
#[derive(Clone, Copy)]
pub struct Vx { pub q: *const i8, pub s: *const f32, pub b: *const i32,
    /// a second plane, for what the first one's rounding left (null if there is none)
    pub q2: *const i8, pub s2: *const f32, pub b2: *const i32 }
unsafe impl Sync for Vx {}
unsafe impl Send for Vx {}
/// int8 panels: data, columns, scales.
#[derive(Clone, Copy)]
pub struct Pan { pub p: *const i8, pub cols: usize, pub rs: *const f32 }
pub fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

/// The kernels themselves, for each kind of processor: the same names, and the same integer sums.
#[cfg(target_arch = "aarch64")]
#[path = "arm/kern.rs"]
mod arch;
#[cfg(target_arch = "x86_64")]
#[path = "x86/kern.rs"]
mod arch;
pub use arch::*;
