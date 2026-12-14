//! DeltaNet's block kernels in AVX2.
use super::*;
use crate::kern::{axpy, dot, ld, sig8, st};
use std::arch::x86_64::*;

/// o[c][r] = x[r][c], both sizes multiples of 8.
unsafe fn transpose(x: *const f32, xs: usize, rows: usize, cols: usize, o: *mut f32, os: usize) {
    unsafe {
        for r in (0..rows).step_by(8) {
            for c in (0..cols).step_by(8) {
                let a: [__m256; 8] = std::array::from_fn(|i| ld(x.add((r + i) * xs + c)));
                let mut b = a;
                for i in 0..4 {
                    b[i * 2] = _mm256_unpacklo_ps(a[i * 2], a[i * 2 + 1]);
                    b[i * 2 + 1] = _mm256_unpackhi_ps(a[i * 2], a[i * 2 + 1]);
                }
                let mut d = b;
                for i in [0, 4] {
                    d[i] = _mm256_shuffle_ps::<0x44>(b[i], b[i + 2]);
                    d[i + 1] = _mm256_shuffle_ps::<0xee>(b[i], b[i + 2]);
                    d[i + 2] = _mm256_shuffle_ps::<0x44>(b[i + 1], b[i + 3]);
                    d[i + 3] = _mm256_shuffle_ps::<0xee>(b[i + 1], b[i + 3]);
                }
                for i in 0..4 {
                    st(o.add((c + i) * os + r), _mm256_permute2f128_ps::<0x20>(d[i], d[i + 4]));
                    st(o.add((c + i + 4) * os + r), _mm256_permute2f128_ps::<0x31>(d[i], d[i + 4]));
                }
            }
        }
    }
}
/// m[r][0..32] = s[r][0..128] x xt[128][32], for an even number of rows.
unsafe fn mul32(s: *const f32, rows: usize, xt: *const f32, m: *mut f32) {
    unsafe {
        for r in (0..rows).step_by(2) {
            let s = [s.add(r * 128), s.add(r * 128 + 128)];
            let mut a = [[_mm256_setzero_ps(); 4]; 2];
            for c in 0..128 {
                let w = s.map(|s| _mm256_broadcast_ss(&*s.add(c)));
                for j in 0..4 {
                    let x = ld(xt.add(c * 32 + j * 8));
                    a[0][j] = _mm256_fmadd_ps(x, w[0], a[0][j]);
                    a[1][j] = _mm256_fmadd_ps(x, w[1], a[1][j]);
                }
            }
            for i in 0..2 {
                for j in 0..4 {
                    st(m.add((r + i) * 32 + j * 8), a[i][j]);
                }
            }
        }
    }
}
/// d = a s + e' k, over rows of 128: e is [16][rows], k [16][128].
unsafe fn update(s: *const f32, d: *mut f32, rows: usize, a: f32, e: *const f32, k: *const f32, m: usize) {
    unsafe {
        let a = _mm256_set1_ps(a);
        for r in (0..rows).step_by(4) {
            for c in (0..128).step_by(16) {
                let mut y = [[_mm256_setzero_ps(); 2]; 4];
                for i in 0..4 {
                    for j in 0..2 {
                        y[i][j] = _mm256_mul_ps(ld(s.add((r + i) * 128 + c + j * 8)), a);
                    }
                }
                for t in 0..m {
                    let x = [ld(k.add(t * 128 + c)), ld(k.add(t * 128 + c + 8))];
                    for i in 0..4 {
                        let w = _mm256_broadcast_ss(&*e.add(t * rows + r + i));
                        y[i][0] = _mm256_fmadd_ps(x[0], w, y[i][0]);
                        y[i][1] = _mm256_fmadd_ps(x[1], w, y[i][1]);
                    }
                }
                for i in 0..4 {
                    for j in 0..2 {
                        st(d.add((r + i) * 128 + c + j * 8), y[i][j]);
                    }
                }
            }
        }
    }
}
/// The causal convolution of token t over 64 channels, then SiLU. Rows are at x + t 64, the three before at h[0..3].
pub unsafe fn conv64(t: usize, x: *const f32, h: [*const f32; 3], w: [*const f32; 4], y: *mut f32) {
    unsafe {
        let a: [*const f32; 4] = std::array::from_fn(|i| if t + i < 3 { h[t + i] } else { x.add((t + i - 3) * 64) });
        for c in (0..64).step_by(8) {
            let mut s = _mm256_mul_ps(ld(a[0].add(c)), ld(w[0].add(c)));
            for k in 1..4 {
                s = _mm256_fmadd_ps(ld(a[k].add(c)), ld(w[k].add(c)), s);
            }
            st(y.add(c), _mm256_mul_ps(s, sig8(s)));
        }
    }
}
/// Prepares a key head's block of m tokens: k and q are its rows ([16][128] each, what is past m zero).
pub unsafe fn keys(q: *mut f32, k: *mut f32, m: usize, o: *mut f32) {
    unsafe {
        for t in 0..m {
            for y in [q.add(t * 128), k.add(t * 128)] {
                let i = _mm256_set1_ps(1.0 / (dot(y, y, 128) + 1e-6).sqrt());
                for c in (0..128).step_by(8) {
                    st(y.add(c), _mm256_mul_ps(ld(y.add(c)), i));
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
        let sc = _mm256_set1_ps(1.0 / 128f32.sqrt());
        for t in 0..m {
            a *= alpha[t];
            for c in &mut c[..t] {
                *c *= alpha[t];
            }
            let (sk, sq) = (pt.as_mut_ptr().add(t * R), pt.as_mut_ptr().add((16 + t) * R));
            let av = _mm256_set1_ps(a);
            for i in (0..R).step_by(8) {
                st(sk.add(i), _mm256_mul_ps(ld(sk.add(i)), av));
                st(sq.add(i), _mm256_mul_ps(ld(sq.add(i)), av));
            }
            for j in 0..t {
                let ej = e.as_ptr().add(j * R);
                axpy(sk, c[j] * *g.add(j * 32 + t), ej, R);
                axpy(sq, c[j] * *g.add(j * 32 + 16 + t), ej, R);
            }
            let (et, gq) = (e.as_mut_ptr().add(t * R), _mm256_set1_ps(*g.add(t * 32 + 16 + t)));
            let be = _mm256_set1_ps(beta[t]);
            for i in (0..R).step_by(8) {
                let x = _mm256_mul_ps(_mm256_sub_ps(ld(v.add(t * R + i)), ld(sk.add(i))), be);
                st(et.add(i), x);
                st(o.add(t * R + i), _mm256_mul_ps(_mm256_fmadd_ps(x, gq, ld(sq.add(i))), sc));
            }
            c[t] = 1.0;
        }
        for t in 0..m {
            for i in (0..R).step_by(8) {
                let x = e.as_mut_ptr().add(t * R + i);
                st(x, _mm256_mul_ps(ld(x), _mm256_set1_ps(c[t])));
            }
        }
        update(s, d, R, a, e.as_ptr(), k, m);
    }
}
#[cfg(test)]
mod test {
    use super::*;
    use crate::kern::delta;
    /// A block of 16 tokens, and of 5, against one token at a time.
    #[test]
    fn blocks() {
        let mut r = 1u32;
        let mut f = || {
            r = r.wrapping_mul(1664525).wrapping_add(1013904223);
            (r >> 16) as f32 / 32768.0 - 1.0
        };
        for m in [16, 5] {
            let mut new = |n: usize| (0..n).map(|_| f()).collect::<Vec<f32>>();
            let (s, v) = (new(64 * 128), new(16 * 64));
            let (mut q, mut k) = (new(16 * 128), new(16 * 128));
            q[m * 128..].fill(0.0);
            k[m * 128..].fill(0.0);
            let be: [f32; B] = std::array::from_fn(|i| 0.3 + i as f32 / 40.0);
            let al: [f32; B] = std::array::from_fn(|i| 0.99 - i as f32 / 100.0);
            let mut kb = vec![0f32; KB];
            let (mut d, mut o) = (vec![0f32; 64 * 128], vec![0f32; 16 * 64]);
            let (mut s1, mut o1) = (s.clone(), vec![0f32; 64]);
            unsafe {
                keys(q.as_mut_ptr(), k.as_mut_ptr(), m, kb.as_mut_ptr());
                block(s.as_ptr(), d.as_mut_ptr(), kb.as_ptr(), v.as_ptr(), &be, &al, m, o.as_mut_ptr());
                for t in 0..m {
                    let p = s1.as_mut_ptr();
                    delta(p, p, 64, q[t * 128..].as_ptr(), k[t * 128..].as_ptr(), v[t * 64..].as_ptr(), al[t], be[t], o1.as_mut_ptr());
                    for i in 0..64 {
                        assert!((o1[i] - o[t * 64 + i]).abs() < 2e-6, "{t} {i}: {} {}", o1[i], o[t * 64 + i]);
                    }
                }
            }
            assert!(s1.iter().zip(&d).all(|(a, b)| (a - b).abs() < 5e-6));
        }
    }
}
