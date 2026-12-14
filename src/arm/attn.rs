//! The attention kernels in NEON.
use super::*;
use crate::kern::exp4;
use std::arch::{aarch64::*, asm};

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
