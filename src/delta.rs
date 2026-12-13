//! Gated DeltaNet over many tokens: 16 of them at a time against the state, as matrix products.
//!
//! One token does S = a S + e k', with e = b (v - a S k), and gives S q / sqrt(128). Over a block, every product with S
//! is a product with the block's first S plus small corrections from the e's so far, weighted by the products of the
//! keys and queries among themselves. So S is read once and written once a block, not three times a token.
use crate::kern::{axpy, dot, sig4, sigmoid};
use std::arch::aarch64::*;

pub const B: usize = 16;
/// a key head's block: X' (the keys and queries, [128][32]), their products with the keys ([16][32]), the keys
pub const KB: usize = 128 * 32 + 16 * 32 + 16 * 128;

unsafe fn tr4(a: [float32x4_t; 4]) -> [float32x4_t; 4] {
    unsafe {
        let (x, y) = (vtrnq_f32(a[0], a[1]), vtrnq_f32(a[2], a[3]));
        let lo = |p, q| vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(p), vreinterpretq_f64_f32(q)));
        let hi = |p, q| vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(p), vreinterpretq_f64_f32(q)));
        [lo(x.0, y.0), lo(x.1, y.1), hi(x.0, y.0), hi(x.1, y.1)]
    }
}
/// o[c][r] = x[r][c], both sizes multiples of 4.
unsafe fn transpose(x: *const f32, xs: usize, rows: usize, cols: usize, o: *mut f32, os: usize) {
    unsafe {
        for r in (0..rows).step_by(4) {
            for c in (0..cols).step_by(4) {
                let t = tr4([0, 1, 2, 3].map(|i| vld1q_f32(x.add((r + i) * xs + c))));
                for i in 0..4 {
                    vst1q_f32(o.add((c + i) * os + r), t[i]);
                }
            }
        }
    }
}
/// m[r][0..32] = s[r][0..128] x xt[128][32], for an even number of rows.
unsafe fn mul32(s: *const f32, rows: usize, xt: *const f32, m: *mut f32) {
    unsafe {
        for r in (0..rows).step_by(2) {
            let (s0, s1) = (s.add(r * 128), s.add(r * 128 + 128));
            let mut a = [[vdupq_n_f32(0.0); 8]; 2];
            for c in (0..128).step_by(4) {
                let (u, v) = (vld1q_f32(s0.add(c)), vld1q_f32(s1.add(c)));
                macro_rules! lane {
                    ($l:literal) => {
                        for j in 0..8 {
                            let x = vld1q_f32(xt.add((c + $l) * 32 + j * 4));
                            a[0][j] = vfmaq_laneq_f32::<$l>(a[0][j], x, u);
                            a[1][j] = vfmaq_laneq_f32::<$l>(a[1][j], x, v);
                        }
                    };
                }
                lane!(0);
                lane!(1);
                lane!(2);
                lane!(3);
            }
            for j in 0..8 {
                vst1q_f32(m.add(r * 32 + j * 4), a[0][j]);
                vst1q_f32(m.add(r * 32 + 32 + j * 4), a[1][j]);
            }
        }
    }
}
/// d = a s + e' k, over rows of 128: e is [16][rows], k [16][128].
unsafe fn update(s: *const f32, d: *mut f32, rows: usize, a: f32, e: *const f32, k: *const f32, m: usize) {
    unsafe {
        for r in (0..rows).step_by(4) {
            for c in (0..128).step_by(16) {
                let mut y = [[vdupq_n_f32(0.0); 4]; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        y[i][j] = vmulq_n_f32(vld1q_f32(s.add((r + i) * 128 + c + j * 4)), a);
                    }
                }
                for t in 0..m {
                    let w = vld1q_f32(e.add(t * rows + r));
                    for j in 0..4 {
                        let x = vld1q_f32(k.add(t * 128 + c + j * 4));
                        y[0][j] = vfmaq_laneq_f32::<0>(y[0][j], x, w);
                        y[1][j] = vfmaq_laneq_f32::<1>(y[1][j], x, w);
                        y[2][j] = vfmaq_laneq_f32::<2>(y[2][j], x, w);
                        y[3][j] = vfmaq_laneq_f32::<3>(y[3][j], x, w);
                    }
                }
                for i in 0..4 {
                    for j in 0..4 {
                        vst1q_f32(d.add((r + i) * 128 + c + j * 4), y[i][j]);
                    }
                }
            }
        }
    }
}
/// The causal convolution of token t over 64 channels, then SiLU. Rows are at x + t 64, the three before at h[0..3].
pub unsafe fn conv64(t: usize, x: *const f32, step: usize, h: [*const f32; 3], w: [*const f32; 4], y: *mut f32) {
    unsafe {
        let a: [*const f32; 4] = std::array::from_fn(|i| if t + i < 3 { h[t + i] } else { x.add((t + i - 3) * step) });
        for c in (0..64).step_by(4) {
            let mut s = vmulq_f32(vld1q_f32(a[0].add(c)), vld1q_f32(w[0].add(c)));
            for k in 1..4 {
                s = vfmaq_f32(s, vld1q_f32(a[k].add(c)), vld1q_f32(w[k].add(c)));
            }
            vst1q_f32(y.add(c), vmulq_f32(s, sig4(s)));
        }
    }
}
/// Prepares a key head's block of m tokens: k and q are its rows ([16][128] each, what is past m zero).
pub unsafe fn keys(q: *mut f32, k: *mut f32, m: usize, o: *mut f32) {
    unsafe {
        for t in 0..m {
            for y in [q.add(t * 128), k.add(t * 128)] {
                let i = vdupq_n_f32(1.0 / (dot(y, y, 128) + 1e-6).sqrt());
                for c in (0..128).step_by(4) {
                    vst1q_f32(y.add(c), vmulq_f32(vld1q_f32(y.add(c)), i));
                }
            }
        }
        transpose(k, 128, 16, 128, o, 32);
        transpose(q, 128, 16, 128, o.add(16), 32);
        mul32(k, 16, o, o.add(128 * 32));
        std::ptr::copy_nonoverlapping(k, o.add(128 * 32 + 16 * 32), 16 * 128);
    }
}
/// A block of m tokens over 64 rows of a value head's state: v and o are [t][64], beta and alpha a value a token.
#[allow(clippy::too_many_arguments)]
pub unsafe fn block(
    s: *const f32,
    d: *mut f32,
    kb: *const f32,
    v: *const f32,
    beta: &[f32; B],
    alpha: &[f32; B],
    m: usize,
    o: *mut f32,
) {
    const R: usize = 64;
    unsafe {
        let (xt, g, k) = (kb, kb.add(128 * 32), kb.add(128 * 32 + 16 * 32));
        let (mut p, mut pt, mut e) = ([0f32; R * 32], [0f32; R * 32], [0f32; B * R]);
        mul32(s, R, xt, p.as_mut_ptr());
        transpose(p.as_ptr(), 32, R, 32, pt.as_mut_ptr(), R);
        // what is left, after the tokens so far, of the first state and of each token's contribution
        let (mut a, mut c) = (1f32, [0f32; B]);
        let sc = vdupq_n_f32(1.0 / 128f32.sqrt());
        for t in 0..m {
            a *= alpha[t];
            for c in &mut c[..t] {
                *c *= alpha[t];
            }
            let (sk, sq) = (pt.as_mut_ptr().add(t * R), pt.as_mut_ptr().add((16 + t) * R));
            for i in (0..R).step_by(4) {
                vst1q_f32(sk.add(i), vmulq_n_f32(vld1q_f32(sk.add(i)), a));
                vst1q_f32(sq.add(i), vmulq_n_f32(vld1q_f32(sq.add(i)), a));
            }
            for j in 0..t {
                let ej = e.as_ptr().add(j * R);
                axpy(sk, c[j] * *g.add(j * 32 + t), ej, R);
                axpy(sq, c[j] * *g.add(j * 32 + 16 + t), ej, R);
            }
            let (et, gq) = (e.as_mut_ptr().add(t * R), *g.add(t * 32 + 16 + t));
            for i in (0..R).step_by(4) {
                let x = vmulq_n_f32(vsubq_f32(vld1q_f32(v.add(t * R + i)), vld1q_f32(sk.add(i))), beta[t]);
                vst1q_f32(et.add(i), x);
                vst1q_f32(o.add(t * R + i), vmulq_f32(vfmaq_n_f32(vld1q_f32(sq.add(i)), x, gq), sc));
            }
            c[t] = 1.0;
        }
        for t in 0..m {
            for i in (0..R).step_by(4) {
                let x = e.as_mut_ptr().add(t * R + i);
                vst1q_f32(x, vmulq_n_f32(vld1q_f32(x), c[t]));
            }
        }
        update(s, d, R, a, e.as_ptr(), k, m);
    }
}
/// beta and alpha of value head h for the m tokens whose 64 raw values are at ba
pub unsafe fn gates(ba: *const f32, step: usize, h: usize, dt: f32, a: f32, m: usize) -> ([f32; B], [f32; B]) {
    let (mut be, mut al) = ([0f32; B], [0f32; B]);
    for t in 0..m {
        let (b, x) = unsafe { (*ba.add(t * step + h), *ba.add(t * step + 32 + h) + dt) };
        be[t] = sigmoid(b);
        al[t] = ((if x > 20.0 { x } else { x.exp().ln_1p() }) * a).exp();
    }
    (be, al)
}
