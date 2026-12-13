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
/// w[i][head] = the product of the key at position pos[i] with each query.
pub unsafe fn scores(k: *const u16, pos: &[u32], q: *const f32, w: *mut f32) {
    unsafe {
        for (i, &p) in pos.iter().enumerate() {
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
        for (b, pos) in pos.chunks(32).enumerate() {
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
