//! Attention kernels: the 8 query heads that share a key/value head go over its positions together, so each key and
//! value is loaded and widened from f16 once for all of them.
#[cfg(target_arch = "aarch64")]
#[path = "arm/attn.rs"]
mod arch;
#[cfg(target_arch = "x86_64")]
#[path = "x86/attn.rs"]
mod arch;
pub use arch::*;

pub const HD: usize = 256;

/// Eight queries (stride apart) as [8 channels][head][8].
pub unsafe fn pack_q(q: *const f32, stride: usize, o: *mut f32) {
    unsafe {
        for c in 0..HD / 8 {
            for h in 0..8 {
                std::ptr::copy_nonoverlapping(q.add(h * stride + c * 8), o.add(c * 64 + h * 8), 8);
            }
        }
    }
}
/// Asks for n numbers from p on: the chosen positions are scattered, and the hardware can't guess the next.
#[inline(always)]
unsafe fn fetch(p: *const u16, n: usize) {
    for i in (0..n).step_by(32) {
        #[cfg(target_arch = "aarch64")]
        unsafe { std::arch::asm!("prfm pldl1keep, [{}]", in(reg) p.add(i), options(nostack, preserves_flags)) };
        #[cfg(target_arch = "x86_64")]
        unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.add(i) as *const i8) };
    }
}
/// A pool's index key in 8 bits, for a first look: x ~ s q, with its length and the length of what rounding lost.
#[derive(Clone, Copy, Default)]
pub struct Rough {
    pub s: f32,
    len: f32,
    lost: f32,
}
/// n numbers as int8 with one scale.
pub unsafe fn rough(x: *const f32, n: usize, mut o: impl FnMut(usize, i8)) -> Rough {
    let x = unsafe { std::slice::from_raw_parts(x, n) };
    let s = x.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-20) / 127.0;
    let (mut len, mut lost) = (0f32, 0f32);
    for (i, &x) in x.iter().enumerate() {
        let q = (x / s).round_ties_even();
        o(i, q as i8);
        len += x * x;
        lost += (x - q * s) * (x - q * s);
    }
    Rough { s, len: len.sqrt(), lost: lost.sqrt() }
}
/// The TOP best of the pools by `pool_scores`, from their rough scores f. Rounding errors of 128 channels add up like a
/// random walk: `doubt` is over 6 times their deviation. Pools that are surely not among the best are passed over, the
/// others scored exactly.
pub fn pick<const N: usize>(b: &mut Best<N>, q: *const f32, qr: Rough, p: *const f32, r: &[Rough], f: &[f32]) {
    const C: f32 = 0.4;
    let doubt = |r: &Rough| C * (qr.lost * r.len + qr.len * r.lost);
    let mut x = [0f32; 64];
    b.clear();
    for (i, (f, r)) in f.chunks(64).zip(r.chunks(64)).enumerate() {
        for ((x, f), r) in x.iter_mut().zip(f).zip(r) {
            *x = (f - doubt(r)).max(0.0);
        }
        b.offer(i * 64, &x[..f.len()]);
    }
    b.cut();
    let least = b.floor;
    b.clear();
    for (i, (f, r)) in f.chunks(64).zip(r.chunks(64)).enumerate() {
        for ((x, f), r) in x.iter_mut().zip(f).zip(r) {
            *x = f + doubt(r);
        }
        if x[..f.len()].iter().fold(0f32, |m, &x| m.max(x)) >= least {
            b.near.extend(x[..f.len()].iter().enumerate().filter(|x| *x.1 >= least).map(|x| (i * 64 + x.0) as u32));
        }
    }
    let near = std::mem::take(&mut b.near);
    for (i, &k) in near.iter().enumerate() {
        if let Some(&k) = near.get(i + 12) {
            unsafe { fetch(p.add(k as usize * 128) as *const u16, 256) };
        }
        let mut e = [0f32];
        unsafe { pool_scores(q, p.add(k as usize * 128), &mut e) };
        b.offer(k as usize, &e);
    }
    b.near = near;
    b.cut();
}
/// The N best of the pools offered: the larger score first, then the earlier pool. Keeps up to 2 N and drops the worse
/// half when full; after that most pools fail one comparison.
pub struct Best<const N: usize> {
    pub k: Vec<u64>,
    least: u64,
    /// the least score kept, once N are
    floor: f32,
    /// `pick`'s pools to score exactly
    near: Vec<u32>,
}
impl<const N: usize> Best<N> {
    pub fn new() -> Self {
        Best { k: Vec::with_capacity(2 * N), least: u64::MAX, floor: 0.0, near: vec![] }
    }
    /// Scores of the pools from `at` on.
    #[inline]
    pub fn offer(&mut self, at: usize, f: &[f32]) {
        for (j, f) in f.chunks(8).enumerate() {
            if f.iter().fold(0f32, |m, &f| m.max(f)) < self.floor {
                continue;
            }
            for (i, f) in f.iter().enumerate() {
                // (scores are never negative, so their bits sort)
                let k = ((!f.to_bits()) as u64) << 32 | (at + j * 8 + i) as u64;
                if k < self.least {
                    self.k.push(k);
                    if self.k.len() == 2 * N {
                        self.cut();
                    }
                }
            }
        }
    }
    pub fn cut(&mut self) {
        if self.k.len() >= N {
            self.least = *self.k.select_nth_unstable(N - 1).1;
            self.floor = f32::from_bits(!((self.least >> 32) as u32));
            self.k.truncate(N);
        }
    }
    pub fn clear(&mut self) {
        self.k.clear();
        self.near.clear();
        (self.least, self.floor) = (u64::MAX, 0.0);
    }
}
#[cfg(test)]
mod test {
    use super::*;
    use crate::kern::dot;
    /// The shared scan against one product at a time and a full sort, ties included.
    #[test]
    fn pools_picked() {
        let mut r = 1u32;
        let mut f = || {
            r = r.wrapping_mul(1664525).wrapping_add(1013904223);
            (r >> 16) as f32 / 32768.0 - 1.0
        };
        let q: Vec<f32> = (0..512).map(|_| f()).collect();
        let mut p: Vec<f32> = (0..5000 * 128).map(|_| f()).collect();
        for i in 0..40 {
            p.copy_within(i * 128..(i + 1) * 128, (4000 + i) * 128);
        }
        let mut o = vec![0f32; 5000];
        unsafe { pool_scores(q.as_ptr(), p.as_ptr(), &mut o) };
        for i in 0..5000 {
            let x = (0..4).fold(0f32, |s, h| s + unsafe { dot(q.as_ptr().add(h * 128), p.as_ptr().add(i * 128), 128) }.max(0.0));
            assert_eq!(x.to_bits(), o[i].to_bits());
        }
        let mut all: Vec<u64> = o.iter().enumerate().map(|(i, f)| ((!f.to_bits()) as u64) << 32 | i as u64).collect();
        all.sort();
        let mut b = Best::<512>::new();
        for (i, o) in o.chunks(64).enumerate() {
            b.offer(i * 64, o);
        }
        b.cut();
        b.k.sort();
        assert_eq!(b.k, all[..512]);
        // and by way of the rough scores
        let (mut q8, mut p8) = (vec![0i8; 512], vec![0i8; 5000 * 128]);
        let qr = unsafe { rough(q.as_ptr(), 512, |i, x| q8[paired(i / 128, i % 128)] = x) };
        let r: Vec<Rough> = (0..5000).map(|i| unsafe { rough(p.as_ptr().add(i * 128), 128, |c, x| p8[paired(i, c)] = x) }).collect();
        for n in [5000, 4999, 513] {
            let mut g = vec![0f32; n];
            unsafe { rough_scores(q8.as_ptr(), qr.s, p8.as_ptr(), &r[..n], g.as_mut_ptr()) };
            let far = (0..n).map(|i| (g[i] - o[i]).abs() / (0.4 * (qr.lost * r[i].len + qr.len * r[i].lost))).fold(0f32, f32::max);
            assert!(far < 0.9, "{far}");
            pick(&mut b, q.as_ptr(), qr, p.as_ptr(), &r[..n], &g);
            b.k.sort();
            let mut all: Vec<u64> = all.iter().copied().filter(|k| ((*k as u32) as usize) < n).collect();
            all.truncate(512);
            assert_eq!(b.k, all);
        }
    }
}
