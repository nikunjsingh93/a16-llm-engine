//! Attention over keys and values kept in bf16, for Muse Glimmer 1.5 and its drafter: heads of 128 channels, several
//! query heads to a key head. ARM only (BFMMLA).
//!
//! Positions are taken in fours that begin at multiples of four, and what a query may not see in its first and last four
//! gets the weight 0. So a query's result depends on its position and on what it sees, not on what else is in the pass.
use crate::kern::exp4;
use crate::load::P;
use std::arch::{aarch64::*, asm};

/// A head's channels.
pub const HD: usize = 128;

/// The keys and values of one key head at some positions (a multiple of 4).
/// Keys: two positions, 4 channels of each in turn. Values: for each 8 channels, two channels, 4 positions of each in turn.
#[derive(Clone, Copy)]
pub struct Kv {
    pub k: P<u16>,
    pub v: P<u16>,
    pub cap: usize,
}
impl Kv {
    pub fn new(cap: usize) -> Kv {
        let cap = cap.div_ceil(4) * 4;
        Kv { k: P::new(cap * HD), v: P::new(cap * HD), cap }
    }
    /// Stores a position's key and value (bf16).
    #[inline]
    pub unsafe fn put(&self, p: usize, k: *const u16, v: *const u16) {
        unsafe {
            debug_assert!(p < self.cap);
            let o = self.k.at(p / 2 * 2 * HD + p % 2 * 4);
            for c in 0..HD / 4 {
                (o.add(c * 8) as *mut u64).write_unaligned((k.add(c * 4) as *const u64).read_unaligned());
            }
            for b in 0..HD / 8 {
                let o = self.v.at(b * 8 * self.cap + p / 4 * 32 + p % 4);
                for c in 0..8 {
                    *o.add(c * 4) = *v.add(b * 8 + c);
                }
            }
        }
    }
    /// The key and value of a position.
    pub unsafe fn get(&self, p: usize, k: *mut u16, v: *mut u16) {
        unsafe {
            let o = self.k.at(p / 2 * 2 * HD + p % 2 * 4);
            for c in 0..HD / 4 {
                (k.add(c * 4) as *mut u64).write_unaligned((o.add(c * 8) as *const u64).read_unaligned());
            }
            for b in 0..HD / 8 {
                let o = self.v.at(b * 8 * self.cap + p / 4 * 32 + p % 4);
                for c in 0..8 {
                    *v.add(b * 8 + c) = *o.add(c * 4);
                }
            }
        }
    }
}
/// f32 to bf16, rounded to the nearest.
pub unsafe fn to_bf16(d: *mut u16, s: *const f32, n: usize) {
    unsafe {
        for i in (0..n).step_by(8) {
            let (a, b) = (vld1q_f32(s.add(i)), vld1q_f32(s.add(i + 4)));
            vst1q_u16(d.add(i), bf8(a, b));
        }
    }
}
#[inline(always)]
unsafe fn bf8(a: float32x4_t, b: float32x4_t) -> uint16x8_t {
    let h: uint16x8_t;
    unsafe { asm!(".arch_extension bf16", "bfcvtn {0:v}.4h, {1:v}.4s", "bfcvtn2 {0:v}.8h, {2:v}.4s", out(vreg) h, in(vreg) a, in(vreg) b, options(pure, nomem, nostack)) };
    h
}
#[inline(always)]
unsafe fn mmla(a: float32x4_t, x: uint16x8_t, y: uint16x8_t) -> float32x4_t {
    let mut a = a;
    unsafe { asm!(".arch_extension bf16", "bfmmla {0:v}.4s, {1:v}.8h, {2:v}.8h", inout(vreg) a, in(vreg) x, in(vreg) y, options(pure, nomem, nostack)) };
    a
}
/// Two queries side by side, 4 channels of each in turn (as keys are).
pub unsafe fn pair(a: *const f32, b: *const f32, o: *mut u16) {
    unsafe {
        for c in 0..HD / 4 {
            vst1q_u16(o.add(c * 8), bf8(vld1q_f32(a.add(c * 4)), vld1q_f32(b.add(c * 4))));
        }
    }
}
/// A run of positions: where they are stored, the first and one past the last four there.
#[derive(Clone, Copy)]
pub struct Run {
    pub kv: Kv,
    pub a: usize,
    pub b: usize,
}
/// Working memory for `attend` over n positions.
pub fn room(n: usize) -> usize {
    (n + 16) * 8 * 2 + 64
}
/// QP pairs of query heads (as `pair` leaves them) over the positions of `runs`, one run after the other. Of all those,
/// the first `skip` and those from `n` on are not seen. o: the heads' results, HD apart.
pub unsafe fn attend<const QP: usize>(q: *const u16, runs: &[Run], skip: usize, n: usize, tmp: *mut f32, o: *mut f32) {
    unsafe {
        let all: usize = runs.iter().map(|r| (r.b - r.a) * 4).sum();
        // [head][position]
        let s = tmp;
        let w = tmp.add(QP * 2 * all) as *mut u16;
        let mut at = 0;
        for r in runs {
            let mut g = r.a;
            while g < r.b {
                let k = r.kv.k.at(g * 4 * HD) as *const u16;
                if g + 2 <= r.b {
                    scores::<QP, 4>(q, k, s.add(at), all);
                    (g, at) = (g + 2, at + 8);
                } else {
                    scores::<QP, 2>(q, k, s.add(at), all);
                    (g, at) = (g + 1, at + 4);
                }
            }
        }
        for h in 0..QP * 2 {
            soft(s.add(h * all), all, skip, n);
        }
        // the weights as the products take them: [four][pair of heads][head][position]
        for g in 0..all / 4 {
            for h in 0..QP {
                let at = |i: usize| vld1q_f32(s.add((h * 2 + i) * all + g * 4));
                vst1q_u16(w.add((g * QP + h) * 8), bf8(at(0), at(1)));
            }
        }
        for b in 0..HD / 8 {
            let mut a = [[vdupq_n_f32(0.0); 4]; QP];
            let mut w = w as *const u16;
            for r in runs {
                let mut v = r.kv.v.at(b * 8 * r.kv.cap + r.a * 32) as *const u16;
                for _ in r.a..r.b {
                    let x = [vld1q_u16(v), vld1q_u16(v.add(8)), vld1q_u16(v.add(16)), vld1q_u16(v.add(24))];
                    for h in 0..QP {
                        let y = vld1q_u16(w.add(h * 8));
                        for c in 0..4 {
                            a[h][c] = mmla(a[h][c], y, x[c]);
                        }
                    }
                    (v, w) = (v.add(32), w.add(QP * 8));
                }
            }
            for h in 0..QP {
                for i in 0..2 {
                    let at = |c: usize| if i == 0 { vget_low_f32(a[h][c]) } else { vget_high_f32(a[h][c]) };
                    let o = o.add((h * 2 + i) * HD + b * 8);
                    vst1q_f32(o, vcombine_f32(at(0), at(1)));
                    vst1q_f32(o.add(4), vcombine_f32(at(2), at(3)));
                }
            }
        }
    }
}
/// The products of KP pairs of keys with the queries.
#[inline(always)]
unsafe fn scores<const QP: usize, const KP: usize>(q: *const u16, k: *const u16, s: *mut f32, all: usize) {
    unsafe {
        let mut a = [[vdupq_n_f32(0.0); KP]; QP];
        for c in 0..HD / 4 {
            let mut x = [vdupq_n_u16(0); KP];
            for i in 0..KP {
                x[i] = vld1q_u16(k.add(i * 2 * HD + c * 8));
            }
            for h in 0..QP {
                let y = vld1q_u16(q.add(h * 2 * HD + c * 8));
                for i in 0..KP {
                    a[h][i] = mmla(a[h][i], y, x[i]);
                }
            }
        }
        for h in 0..QP {
            for i in 0..KP {
                vst1_f32(s.add(h * 2 * all + i * 2), vget_low_f32(a[h][i]));
                vst1_f32(s.add((h * 2 + 1) * all + i * 2), vget_high_f32(a[h][i]));
            }
        }
    }
}
/// Scores to weights, n a multiple of 4; only those from `a` to `b` count.
unsafe fn soft(s: *mut f32, n: usize, a: usize, b: usize) {
    unsafe {
        for i in (0..a).chain(b..n) {
            *s.add(i) = f32::MIN;
        }
        let mut m = vdupq_n_f32(f32::MIN);
        for i in (0..n).step_by(4) {
            m = vmaxq_f32(m, vld1q_f32(s.add(i)));
        }
        let m = vdupq_n_f32(vmaxvq_f32(m));
        for i in (0..n).step_by(4) {
            // 1 / sqrt(128)
            vst1q_f32(s.add(i), exp4(vmulq_n_f32(vsubq_f32(vld1q_f32(s.add(i)), m), 0.088_388_35)));
        }
        for i in (0..a).chain(b..n) {
            *s.add(i) = 0.0;
        }
        let mut t = vdupq_n_f32(0.0);
        for i in (0..n).step_by(4) {
            t = vaddq_f32(t, vld1q_f32(s.add(i)));
        }
        let t = 1.0 / vaddvq_f32(t);
        for i in (0..n).step_by(4) {
            vst1q_f32(s.add(i), vmulq_n_f32(vld1q_f32(s.add(i)), t));
        }
    }
}
/// The turns of a position for `rope`: cosines, then sines, of HD / 2 angles.
pub fn turns(p: usize, base: f64, o: &mut [f32]) {
    for i in 0..HD / 2 {
        let a = p as f64 * base.powf(-((2 * i) as f64) / HD as f64);
        (o[i], o[HD / 2 + i]) = (a.cos() as f32, a.sin() as f32);
    }
}
/// Turns a head's channels in pairs: neighbours (`near`), or the first half with the second.
pub fn rope(x: &mut [f32], t: &[f32], near: bool) {
    let (c, s) = t.split_at(HD / 2);
    for i in 0..HD / 2 {
        let (a, b) = if near { (2 * i, 2 * i + 1) } else { (i, i + HD / 2) };
        let (u, v) = (x[a], x[b]);
        (x[a], x[b]) = (u * c[i] - v * s[i], u * s[i] + v * c[i]);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn against_plain_sums_and_split_runs() {
        let f = |i: usize| ((i * 7919 % 1009) as f32 - 500.0) / 500.0;
        let (n, at, skip) = (45usize, 24usize, 2usize);
        let b = |x: f32| { let mut o = [0u16; 8]; unsafe { to_bf16(o.as_mut_ptr(), [x; 8].as_ptr(), 8) }; f32::from_bits((o[0] as u32) << 16) };
        let (kv, tail) = (Kv::new(64), Kv::new(32));
        let (k, v): (Vec<f32>, Vec<f32>) = (0..n * HD).map(|i| (b(f(i)), b(f(i + 777)))).unzip();
        let q: Vec<f32> = (0..8 * HD).map(|i| b(f(i + 31) * 4.0)).collect();
        let h = |x: &[f32]| x.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>();
        let mut qp = vec![0u16; 8 * HD];
        let mut tmp = vec![0f32; room(64)];
        let (mut o1, mut o2) = (vec![0f32; 8 * HD], vec![0f32; 8 * HD]);
        unsafe {
            for p in 0..n {
                let (k, v) = (h(&k[p * HD..][..HD]), h(&v[p * HD..][..HD]));
                kv.put(p, k.as_ptr(), v.as_ptr());
                if p >= at {
                    tail.put(p - at, k.as_ptr(), v.as_ptr());
                }
                let (mut a, mut c) = (vec![0; HD], vec![0; HD]);
                kv.get(p, a.as_mut_ptr(), c.as_mut_ptr());
                assert!(a == k && c == v);
            }
            for i in 0..4 {
                pair(&q[i * 2 * HD], &q[(i * 2 + 1) * HD], qp.as_mut_ptr().add(i * 2 * HD));
            }
            attend::<4>(qp.as_ptr(), &[Run { kv, a: 0, b: 12 }], skip, n, tmp.as_mut_ptr(), o1.as_mut_ptr());
            attend::<4>(qp.as_ptr(), &[Run { kv, a: 0, b: at / 4 }, Run { kv: tail, a: 0, b: 6 }], skip, n, tmp.as_mut_ptr(), o2.as_mut_ptr());
        }
        assert!(o1.iter().zip(&o2).all(|(a, b)| a.to_bits() == b.to_bits()));
        for j in 0..8 {
            let s: Vec<f64> = (skip..n).map(|p| (0..HD).map(|c| (q[j * HD + c] * k[p * HD + c]) as f64).sum::<f64>() / 128f64.sqrt()).collect();
            let z: f64 = s.iter().map(|s| s.exp()).sum();
            for c in 0..HD {
                let y: f64 = (skip..n).map(|p| s[p - skip].exp() / z * v[p * HD + c] as f64).sum();
                assert!((y - o1[j * HD + c] as f64).abs() < 3e-3, "{j} {c}: {y} {}", o1[j * HD + c]);
            }
        }
    }
}
