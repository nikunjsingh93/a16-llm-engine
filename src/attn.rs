//! Attention kernels: the 8 query heads that share a key/value head go over its positions together, so each key and
//! value is loaded and widened from f16 once for all of them.
use crate::kern::exp4;
use std::arch::{aarch64::*, asm};

pub const HD: usize = 256;

#[inline(always)]
pub unsafe fn ld16(p: *const u16) -> [float32x4_t; 2] {
    unsafe {
        let x = vld1q_u16(p);
        let (a, b): (float32x4_t, float32x4_t);
        asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) a, in(vreg) x, options(pure, nomem, nostack));
        asm!("fcvtl2 {0:v}.4s, {1:v}.8h", out(vreg) b, in(vreg) x, options(pure, nomem, nostack));
        [a, b]
    }
}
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
        unsafe { asm!("prfm pldl1keep, [{}]", in(reg) p.add(i), options(nostack, preserves_flags)) };
    }
}
/// w[i][head] = the product of the key at position pos[i] with each query.
pub unsafe fn scores(k: *const u16, pos: &[u32], q: *const f32, w: *mut f32) {
    unsafe {
        for (i, &p) in pos.iter().enumerate() {
            if let Some(&p) = pos.get(i + 12) {
                fetch(k.add(p as usize * HD), HD);
            }
            let k = k.add(p as usize * HD);
            let mut a = [[vdupq_n_f32(0.0); 2]; 8];
            for c in 0..HD / 8 {
                let x = ld16(k.add(c * 8));
                let q = q.add(c * 64);
                for h in 0..8 {
                    a[h][0] = vfmaq_f32(a[h][0], x[0], vld1q_f32(q.add(h * 8)));
                    a[h][1] = vfmaq_f32(a[h][1], x[1], vld1q_f32(q.add(h * 8 + 4)));
                }
            }
            for g in 0..2 {
                let s = |h: usize| vaddq_f32(a[g * 4 + h][0], a[g * 4 + h][1]);
                let t = vpaddq_f32(vpaddq_f32(s(0), s(1)), vpaddq_f32(s(2), s(3)));
                vst1q_f32(w.add(i * 8 + g * 4), t);
            }
        }
    }
}
/// The eight heads' scores over n positions to weights: exp(s / 16), then divided by their sum.
pub unsafe fn softmax(w: *mut f32, n: usize) {
    unsafe {
        for g in [0, 4] {
            let w = w.add(g);
            let mut m = vdupq_n_f32(f32::MIN);
            for i in 0..n {
                m = vmaxq_f32(m, vld1q_f32(w.add(i * 8)));
            }
            let mut s = vdupq_n_f32(0.0);
            for i in 0..n {
                let e = exp4(vmulq_n_f32(vsubq_f32(vld1q_f32(w.add(i * 8)), m), 1.0 / 16.0));
                s = vaddq_f32(s, e);
                vst1q_f32(w.add(i * 8), e);
            }
            let s = vdivq_f32(vdupq_n_f32(1.0), s);
            for i in 0..n {
                vst1q_f32(w.add(i * 8), vmulq_f32(vld1q_f32(w.add(i * 8)), s));
            }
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
                let mut a: [[float32x4_t; 2]; 8] =
                    std::array::from_fn(|h| [vld1q_f32(o.add(h * HD + c)), vld1q_f32(o.add(h * HD + c + 4))]);
                for (i, &p) in pos.iter().enumerate() {
                    let x = ld16(v.add(p as usize * HD + c));
                    let (u, t) = (vld1q_f32(w.add(i * 8)), vld1q_f32(w.add(i * 8 + 4)));
                    macro_rules! lane {
                        ($l:literal) => {
                            a[$l][0] = vfmaq_laneq_f32::<$l>(a[$l][0], x[0], u);
                            a[$l][1] = vfmaq_laneq_f32::<$l>(a[$l][1], x[1], u);
                            a[4 + $l][0] = vfmaq_laneq_f32::<$l>(a[4 + $l][0], x[0], t);
                            a[4 + $l][1] = vfmaq_laneq_f32::<$l>(a[4 + $l][1], x[1], t);
                        };
                    }
                    lane!(0);
                    lane!(1);
                    lane!(2);
                    lane!(3);
                }
                for h in 0..8 {
                    vst1q_f32(o.add(h * HD + c), a[h][0]);
                    vst1q_f32(o.add(h * HD + c + 4), a[h][1]);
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
            let mut t = [vdupq_n_f32(0.0); 4];
            for j in 0..8 {
                let x: [float32x4_t; 4] = std::array::from_fn(|k| vld1q_f32(p.add(j * 4 + k * 32)));
                for h in 0..4 {
                    let q = q.add(h * 128 + j * 4);
                    let mut s = vmulq_f32(vld1q_f32(q), x[0]);
                    s = vfmaq_f32(s, vld1q_f32(q.add(32)), x[1]);
                    s = vfmaq_f32(s, vld1q_f32(q.add(64)), x[2]);
                    s = vfmaq_f32(s, vld1q_f32(q.add(96)), x[3]);
                    t[h] = if j == 0 { s } else { vaddq_f32(t[h], s) };
                }
            }
            let t = vmaxnmq_f32(vpaddq_f32(vpaddq_f32(t[0], t[1]), vpaddq_f32(t[2], t[3])), vdupq_n_f32(0.0));
            let mut m = [0f32; 4];
            vst1q_f32(m.as_mut_ptr(), t);
            *o = m[0] + m[1] + m[2] + m[3];
        }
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
/// Where channel c of row r goes: rows in pairs, 8 channels of each in turn, as SMMLA reads them.
pub fn paired(r: usize, c: usize) -> usize {
    r / 2 * 256 + c / 8 * 16 + r % 2 * 8 + c % 8
}
/// `pool_scores` from 8 bits, for the pools of whole pairs: o[i] ~ the score, to within `doubt`.
pub unsafe fn rough_scores(q: *const i8, qs: f32, p: *const i8, r: &[Rough], o: *mut f32) {
    unsafe {
        for i in (0..r.len()).step_by(2) {
            let p = p.add(i * 128);
            let mut t = [[vdupq_n_s32(0); 2]; 2];
            for j in 0..8 {
                let x = [vld1q_s8(p.add(j * 32)), vld1q_s8(p.add(j * 32 + 16))];
                for g in 0..2 {
                    for k in 0..2 {
                        let y = vld1q_s8(q.add(g * 256 + j * 32 + k * 16));
                        asm!(".arch_extension i8mm", "smmla {a:v}.4s, {b:v}.16b, {c:v}.16b", a = inout(vreg) t[g][k],
                            b = in(vreg) x[k], c = in(vreg) y, options(pure, nomem, nostack));
                    }
                }
            }
            let z = vdupq_n_s32(0);
            let a = t.map(|t| vmaxq_s32(vaddq_s32(t[0], t[1]), z));
            let v = vcvtq_f32_s32(vpaddq_s32(a[0], a[1]));
            // (the first pool's two pairs of heads are in lanes 0 and 2, the second's in 1 and 3)
            let v = vadd_f32(vget_low_f32(v), vget_high_f32(v));
            *o.add(i) = vget_lane_f32::<0>(v) * qs * r[i].s;
            if i + 1 < r.len() {
                *o.add(i + 1) = vget_lane_f32::<1>(v) * qs * r[i + 1].s;
            }
        }
    }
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
