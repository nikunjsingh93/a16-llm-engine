//! The vision tower's kernels in NEON and SME.
use super::*;
use crate::kern::exp4;
use std::arch::aarch64::*;
use std::arch::asm;

/// y[t][r] = the sum over c of a's row r by b's row t, for 32 r and 32 t. a and b are 32 rows of f16 as `pack` leaves
/// them, `pairs` pairs of columns long; y's rows are `stride` apart.
pub unsafe fn tile(a: *const u32, b: *const u32, pairs: usize, y: *mut f32, stride: usize) {
    unsafe {
        asm!(".arch_extension sme", "smstart", "ptrue p0.b", "zero {{za}}",
            "2:", "ld1h z0.h, p0/z, [{a}]", "ld1h z1.h, p0/z, [{a}, #1, mul vl]",
            "ld1h z2.h, p0/z, [{b}]", "ld1h z3.h, p0/z, [{b}, #1, mul vl]",
            "fmopa za0.s, p0/m, p0/m, z2.h, z0.h", "fmopa za1.s, p0/m, p0/m, z2.h, z1.h",
            "fmopa za2.s, p0/m, p0/m, z3.h, z0.h", "fmopa za3.s, p0/m, p0/m, z3.h, z1.h",
            "add {a}, {a}, #128", "add {b}, {b}, #128", "subs {k}, {k}, #1", "b.ne 2b",
            "mov w12, #0",
            "3:", "st1w {{za0h.s[w12, 0]}}, p0, [{y0}]", "st1w {{za1h.s[w12, 0]}}, p0, [{y0}, {q}, lsl #2]",
            "st1w {{za2h.s[w12, 0]}}, p0, [{y1}]", "st1w {{za3h.s[w12, 0]}}, p0, [{y1}, {q}, lsl #2]",
            "add {y0}, {y0}, {st}", "add {y1}, {y1}, {st}", "add x12, x12, #1", "cmp x12, #16", "b.lt 3b",
            "smstop",
            a = inout(reg) a => _, b = inout(reg) b => _, k = inout(reg) pairs => _,
            y0 = inout(reg) y => _, y1 = inout(reg) y.add(16 * stride) => _, st = in(reg) stride * 4, q = in(reg) 16usize,
            out("x12") _, out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _,
            out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _,
            out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
            out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _,
            out("v29") _, out("v30") _, out("v31") _, out("p0") _, out("p1") _,
            // smstart and smstop clear every predicate register, so p2 to p15 are lost too
            out("p2") _, out("p3") _, out("p4") _, out("p5") _, out("p6") _, out("p7") _, out("p8") _, out("p9") _,
            out("p10") _, out("p11") _, out("p12") _, out("p13") _, out("p14") _, out("p15") _, options(nostack));
    }
}
/// 32 rows of `pairs` pairs of f16 (`stride` pairs apart) side by side: o[pair][row].
pub unsafe fn pack(x: *const u32, stride: usize, pairs: usize, o: *mut u32) {
    unsafe {
        for r in (0..32).step_by(4) {
            let p = [0, 1, 2, 3].map(|i| x.add((r + i) * stride));
            for c in (0..pairs).step_by(4) {
                let v = p.map(|p| vld1q_u32(p.add(c)));
                let (a, b) = (vtrnq_u32(v[0], v[1]), vtrnq_u32(v[2], v[3]));
                let d = |x| vreinterpretq_u64_u32(x);
                let w = [
                    vtrn1q_u64(d(a.0), d(b.0)),
                    vtrn1q_u64(d(a.1), d(b.1)),
                    vtrn2q_u64(d(a.0), d(b.0)),
                    vtrn2q_u64(d(a.1), d(b.1)),
                ];
                for (i, w) in w.into_iter().enumerate().take(pairs - c) {
                    vst1q_u32(o.add((c + i) * 32 + r), vreinterpretq_u32_u64(w));
                }
            }
        }
    }
}
/// Eight f32s as f16.
#[inline(always)]
unsafe fn half(s: *const f32) -> uint16x8_t {
    unsafe {
        let (a, b) = (vld1q_f32(s), vld1q_f32(s.add(4)));
        let h: uint16x8_t;
        asm!("fcvtn {0:v}.4h, {1:v}.4s", "fcvtn2 {0:v}.8h, {2:v}.4s", out(vreg) h, in(vreg) a, in(vreg) b,
            options(pure, nomem, nostack));
        h
    }
}
/// Puts eight rows (r on) of columns t and t + 1 (t even) into packed rows.
pub unsafe fn put2(a: *const f32, b: *const f32, o: *mut u32, t: usize, r: usize) {
    unsafe {
        let v = vzipq_u16(half(a), half(b));
        let o = o.add(t * 16 + r) as *mut u16;
        vst1q_u16(o, v.0);
        vst1q_u16(o.add(8), v.1);
    }
}
pub unsafe fn norm(x: *const f32, o: *mut f32, w: &[Vec<f32>; 2]) {
    unsafe {
        let x = std::slice::from_raw_parts(x, N);
        let four = |f: &dyn Fn(float32x4_t) -> float32x4_t| {
            let s = x.chunks_exact(4).fold(vdupq_n_f32(0.0), |s, c| vaddq_f32(s, f(vld1q_f32(c.as_ptr()))));
            vaddvq_f32(s) / N as f32
        };
        let mean = four(&|v| v);
        let m = vdupq_n_f32(mean);
        let var = four(&|v| vmulq_f32(vsubq_f32(v, m), vsubq_f32(v, m)));
        let inv = 1.0 / (var + 1e-6).sqrt();
        for i in 0..N {
            *o.add(i) = (x[i] - mean) * inv * w[0][i] + w[1][i];
        }
    }
}
/// x = gelu(x + b), by the usual tanh formula
pub unsafe fn gelu(x: *mut f32, b: &[f32]) {
    unsafe {
        let one = vdupq_n_f32(1.0);
        for i in (0..b.len()).step_by(4) {
            let v = vaddq_f32(vld1q_f32(x.add(i)), vld1q_f32(b.as_ptr().add(i)));
            let t = vmulq_f32(vmulq_n_f32(v, 0.797_884_6), vfmaq_n_f32(one, vmulq_f32(v, v), 0.044_715));
            // (1 + tanh t) / 2 = 1 / (1 + exp(-2t))
            let s = vdivq_f32(one, vaddq_f32(one, exp4(vmulq_n_f32(t, -2.0))));
            vst1q_f32(x.add(i), vmulq_f32(v, s));
        }
    }
}
/// A softmax down each of the 32 columns of s, n rows: packed into w but for the division by the sums, whose inverses go
/// to inv (the largest score of a column is 1 here, so f16 holds them well).
pub unsafe fn softmax(s: *mut f32, n: usize, scale: f32, inv: *mut f32, w: *mut u32) {
    unsafe {
        for c in (0..32).step_by(8) {
            let at = |k: usize| s.add(k * 32 + c);
            let mut m = [vdupq_n_f32(f32::MIN); 2];
            for k in 0..n {
                m = [0, 1].map(|j| vmaxq_f32(m[j], vld1q_f32(at(k).add(4 * j))));
            }
            let mut sum = [vdupq_n_f32(0.0); 2];
            for k in 0..n {
                for j in 0..2 {
                    let p = at(k).add(4 * j);
                    let e = exp4(vmulq_n_f32(vsubq_f32(vld1q_f32(p), m[j]), scale));
                    vst1q_f32(p, e);
                    sum[j] = vaddq_f32(sum[j], e);
                }
            }
            let i = sum.map(|s| vdivq_f32(vdupq_n_f32(1.0), s));
            vst1q_f32(inv.add(c), i[0]);
            vst1q_f32(inv.add(c + 4), i[1]);
            if n % 2 == 1 {
                // the pair of the last token is empty (the image transformer reads it)
                vst1q_f32(at(n), vdupq_n_f32(0.0));
                vst1q_f32(at(n).add(4), vdupq_n_f32(0.0));
            }
            for k in (0..n).step_by(2) {
                put2(at(k), at(k + 1), w, k, c);
            }
        }
    }
}
