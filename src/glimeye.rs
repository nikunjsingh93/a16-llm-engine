//! Muse Glimmer 1.5's vision tower: a picture to rows the language model reads in place of its tokens' embeddings. 50 blocks
//! over patches of 14 x 14; in three of four blocks a patch attends only to its window of 32 x 32 patches. Then a row for
//! every four patches.
//!
//! The weights stay in the projector file (mapped) and are laid out 32 rows at a time as they are used. The products are
//! those of `vision.rs`: tiles of 32 x 32, f16 in and f32 out.
use crate::gguf::{Gguf, T};
use crate::image::Pixmap;
use crate::kern::{exp4, to_f16};
use crate::load::P;
use crate::model::scratch;
use crate::pool::{Pool, Th};
use crate::vision::arch::{pack, put2, softmax, tile};
use std::arch::aarch64::*;
use std::path::Path;

const N: usize = 1536;
const NH: usize = 16;
const HW: usize = N / NH;
const NB: usize = 50;
const FF: usize = 8960;
const PS: usize = 14;
/// the side of a window, and of the learned table of places
const SIDE: usize = 32;
const MID: usize = 4096;
const OUT: usize = crate::glimmer::D;
/// pixels a token covers, each way
pub const CELL: usize = 2 * PS;
const C: usize = 3 * PS * PS;
/// How many rows a product takes at once: what the clusters' caches hold.
const BATCH: usize = 1024;

struct Block {
    ln: [[Vec<f32>; 2]; 2],
    /// q, k, v, out, up, down
    w: [T; 6],
    b: [Vec<f32>; 6],
}
pub struct Tower {
    g: Gguf,
    conv: Vec<f32>,
    pos: Vec<f32>,
    pre: [Vec<f32>; 2],
    post: [Vec<f32>; 2],
    blk: Vec<Block>,
    mm: [T; 3],
}
/// The size a picture is read at: whole cells, at most `most`, of the four nearest grids the one closest to its shape.
pub fn fit(w: usize, h: usize, most: usize) -> (usize, usize) {
    let (fw, fh) = (w as f64 / CELL as f64, h as f64 / CELL as f64);
    let s = (most as f64 / (fw * fh)).sqrt().min(1.0);
    let (a, b) = (fw * s, fh * s);
    let mut best: Option<(f64, usize, usize)> = None;
    for y in [b.floor(), b.ceil()] {
        for x in [a.floor(), a.ceil()] {
            let n = (x * y) as usize;
            if x < 1.0 || y < 1.0 || n > most {
                continue;
            }
            let d = (y / x - h as f64 / w as f64).abs();
            if best.is_none_or(|m| d < m.0 || (d == m.0 && n > m.1 * m.2)) {
                best = Some((d, x as usize, y as usize));
            }
        }
    }
    let near = |x: f64| (x.round() as usize).clamp(1, most);
    let (x, y) = best.map_or_else(|| (near(a), near(b)), |m| (m.1, m.2));
    (x * CELL, y * CELL)
}
/// Where a product's weights are: in the file, or in memory.
enum W<'a> {
    File(&'a Gguf, &'a T),
    Mem(&'a [f32]),
}
impl W<'_> {
    fn row(&self, r: usize, o: &mut [f32]) {
        let c = o.len();
        match self {
            W::Mem(w) => o.copy_from_slice(&w[r * c..][..c]),
            W::File(g, t) => {
                let d = g.data(t);
                match t.ty {
                    // Q4_1: a step, an offset and 32 integers
                    3 => for (b, o) in d[r * c / 32 * 20..][..c / 32 * 20].chunks_exact(20).zip(o.chunks_exact_mut(32)) {
                        let f = |i: usize| crate::gguf::f16(u16::from_le_bytes([b[i], b[i + 1]]));
                        let (s, m) = (f(0), f(2));
                        for i in 0..16 {
                            o[i] = (b[4 + i] & 15) as f32 * s + m;
                            o[16 + i] = (b[4 + i] >> 4) as f32 * s + m;
                        }
                    },
                    8 => crate::gguf::row(8, &d[r * c / 32 * 34..][..c / 32 * 34], o),
                    30 => crate::gguf::row(30, &d[r * c * 2..][..c * 2], o),
                    x => panic!("vision: type {x}"),
                }
            }
        }
    }
}
/// `pack` for 32 rows of f32, `stride` apart; t holds 32 x cols values.
unsafe fn pack_f(x: *const f32, stride: usize, cols: usize, t: *mut u16, o: *mut u32) {
    unsafe {
        for r in 0..32 {
            to_f16(t.add(r * cols), x.add(r * stride), cols);
        }
        pack(t as *const u32, cols / 2, cols / 2, o);
    }
}
/// y = x w' for n rows of x. x and y have room for rows up to the next multiple of 32.
#[allow(clippy::too_many_arguments)]
fn product(th: &Th, w: W, rows: usize, cols: usize, x: P<f32>, n: usize, y: P<f32>, ys: usize, pk: P<u32>) {
    let size = 32 * cols / 2;
    for n0 in (0..n).step_by(BATCH) {
        let (x, y, g) = (P(x.at(n0 * cols)), P(y.at(n0 * ys)), (n - n0).min(BATCH).div_ceil(32));
        th.each(g, |g| scratch(64 * cols, |t| unsafe { pack_f(x.at(g * 32 * cols), cols, cols, t as *mut u16, pk.at(g * size)) }));
        th.each(rows / 32, |p| {
            scratch(size * 4 * 4, |a| unsafe {
                let a = a as *mut u32;
                let f = std::slice::from_raw_parts_mut(a.add(2 * size) as *mut f32, 32 * cols);
                for r in 0..32 {
                    w.row(p * 32 + r, &mut f[r * cols..][..cols]);
                }
                pack_f(f.as_ptr(), cols, cols, a.add(size) as *mut u16, a);
                for g in 0..g {
                    tile(a, pk.at(g * size), cols / 2, y.at(g * 32 * ys + p * 32), ys);
                }
            })
        });
    }
}
unsafe fn add(x: *mut f32, y: *const f32, b: &[f32]) {
    for (i, b) in b.iter().enumerate() {
        unsafe { *x.add(i) += *y.add(i) + b };
    }
}
unsafe fn norm(x: *const f32, o: *mut f32, w: &[Vec<f32>; 2]) {
    unsafe {
        let x = std::slice::from_raw_parts(x, N);
        let sum = |f: &dyn Fn(float32x4_t) -> float32x4_t| {
            vaddvq_f32(x.chunks_exact(4).fold(vdupq_n_f32(0.0), |s, c| vaddq_f32(s, f(vld1q_f32(c.as_ptr()))))) / N as f32
        };
        let mean = sum(&|v| v);
        let m = vdupq_n_f32(mean);
        let inv = 1.0 / (sum(&|v| vmulq_f32(vsubq_f32(v, m), vsubq_f32(v, m))) + 1e-5).sqrt();
        for i in 0..N {
            *o.add(i) = (x[i] - mean) * inv * w[0][i] + w[1][i];
        }
    }
}
/// x = gelu(x + b), the exact one: the error function by Abramowitz and Stegun's 7.1.26 (off by 1.5e-7 at most).
unsafe fn gelu(x: *mut f32, n: usize, b: Option<&[f32]>) {
    unsafe {
        let (one, zero) = (vdupq_n_f32(1.0), vdupq_n_f32(0.0));
        for i in (0..n).step_by(4) {
            let v = vld1q_f32(x.add(i));
            let v = b.map_or(v, |b| vaddq_f32(v, vld1q_f32(b.as_ptr().add(i))));
            let a = vmulq_n_f32(vabsq_f32(v), std::f32::consts::FRAC_1_SQRT_2);
            let t = vdivq_f32(one, vfmaq_n_f32(one, a, 0.327_591_1));
            let p = [1.421_413_7, -0.284_496_74, 0.254_829_6].iter().fold(vfmaq_n_f32(vdupq_n_f32(-1.453_152), t, 1.061_405_4), |p, &c| vfmaq_f32(vdupq_n_f32(c), p, t));
            // half of 1 - erf |a|: what the curve is below x for positive x, and all there is for negative x
            let tail = vmulq_n_f32(vmulq_f32(vmulq_f32(p, t), exp4(vnegq_f32(vmulq_f32(a, a)))), 0.5);
            let s = vbslq_f32(vcgeq_f32(v, zero), vsubq_f32(one, tail), tail);
            vst1q_f32(x.add(i), vmulq_f32(v, s));
        }
    }
}
/// The n patches from n0 on attend to each other. z: queries, keys and values, each N wide, one after another.
fn attend(th: &Th, z: &[P<f32>; 3], n0: usize, n: usize, o: P<f32>, pk: P<u32>) {
    let g = n.div_ceil(32);
    // for each head: the keys packed by patches, then the values' channels 32 at a time, packed by pairs of patches
    let kp = |h: usize| pk.at(h * g * 32 * HW);
    let vp = |h: usize, c: usize| pk.at((h * 2 * HW + HW + c) * g * 16);
    th.each(NH * g, |i| {
        scratch(64 * HW, |t| unsafe {
            let (h, g0) = (i / g, i % g * 32);
            let at = |t: usize, c: usize| z[c].at((n0 + t) * N + h * HW) as *const f32;
            pack_f(at(g0, 1), N, HW, t as *mut u16, kp(h).add(g0 * HW / 2));
            for t in (g0..(g0 + 32).min(n)).step_by(2) {
                for c in (0..HW).step_by(8) {
                    put2(at(t, 2).add(c), at(t + 1, 2).add(c), vp(h, c / 32 * 32), t, c % 32);
                }
            }
        })
    });
    th.each(NH * g, |i| {
        scratch((2 * HW + g * 32 + g * 16) * 32 * 4, |b| unsafe {
            let (h, q0) = (i / g, i % g * 32);
            let q = b as *mut u32;
            let y = q.add(HW * 32) as *mut f32;
            let s = y.add(HW * 32);
            let w = s.add(g * 32 * 32) as *mut u32;
            pack_f(z[0].at((n0 + q0) * N + h * HW), N, HW, y as *mut u16, q);
            for k in 0..g {
                tile(q, kp(h).add(k * 16 * HW), HW / 2, s.add(k * 32 * 32), 32);
            }
            softmax(s, n, 1.0 / (HW as f32).sqrt(), q as *mut f32, w);
            for c in (0..HW).step_by(32) {
                tile(vp(h, c), w, n / 2, y.add(c), HW);
            }
            for t in 0..32.min(n - q0) {
                let (a, d, o) = (*(q.add(t) as *const f32), y.add(t * HW), o.at((n0 + q0 + t) * N + h * HW));
                for c in 0..HW {
                    *o.add(c) = *d.add(c) * a;
                }
            }
        })
    });
}
impl Tower {
    pub fn open(p: &Path) -> Result<Tower, String> {
        let g = Gguf::open(p);
        // this tower only: every size is fixed above
        let is = |k: &str, v: usize| g.int(&format!("clip.vision.{k}")) == Some(v as i64);
        let same = is("embedding_length", N) && is("block_count", NB) && is("feed_forward_length", FF) && is("spatial_merge_size", 2);
        if !same || !is("projection_dim", OUT) || !is("patch_size", PS) || !is("attention.head_count", NH) {
            return Err(format!("{} is not this model's vision file", p.display()));
        }
        let two = |n: &str| [g.f32s(&format!("{n}.weight")), g.f32s(&format!("{n}.bias"))];
        let t = |n: String, cols: usize, rows: usize| {
            let t = g.tensor(&n).clone();
            assert!((t.cols, t.rows) == (cols, rows), "{n}: another size");
            t
        };
        let blk = (0..NB).map(|l| {
            let w = [("attn_q", N, N), ("attn_k", N, N), ("attn_v", N, N), ("attn_out", N, N), ("ffn_up", N, FF), ("ffn_down", FF, N)];
            Block {
                ln: ["ln1", "ln2"].map(|x| two(&format!("v.blk.{l}.{x}"))),
                b: w.map(|x| g.f32s(&format!("v.blk.{l}.{}.bias", x.0))),
                w: w.map(|x| t(format!("v.blk.{l}.{}.weight", x.0), x.1, x.2)),
            }
        });
        // the convolution has a kernel for each of two frames; a still picture is both
        let conv = g.f32s("v.patch_embd.weight").into_iter().zip(g.f32s("v.patch_embd.weight.1")).map(|(a, b)| a + b);
        Ok(Tower {
            blk: blk.collect(),
            conv: conv.collect(),
            pos: g.f32s("v.position_embd.weight"),
            pre: two("v.pre_ln"),
            post: two("v.post_ln"),
            mm: [t("mm.0.weight".into(), 4 * N, MID), t("mm.1.weight".into(), MID, MID), t("mm.2.weight".into(), MID, OUT)],
            g,
        })
    }
    /// The learned place of patch (x, y) of a pw x ph picture: the table stretched over it, edges on edges.
    fn place(&self, x: usize, y: usize, pw: usize, ph: usize, o: &mut [f32]) {
        let at = |i: usize, d: usize| {
            let s = (i as f32 + 0.5) * SIDE as f32 / d as f32 - 0.5;
            let a = s.floor().clamp(0.0, SIDE as f32 - 1.0);
            (a as usize, (a as usize + 1).min(SIDE - 1), (s - a).clamp(0.0, 1.0))
        };
        let ((x0, x1, fx), (y0, y1, fy)) = (at(x, pw), at(y, ph));
        let row = |x: usize, y: usize| &self.pos[(y * SIDE + x) * N..][..N];
        let (a, b, c, d) = (row(x0, y0), row(x1, y0), row(x0, y1), row(x1, y1));
        for i in 0..N {
            o[i] += (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (c[i] * (1.0 - fx) + d[i] * fx) * fy;
        }
    }
    /// The rows of a picture whose sides are whole cells: one for each, left to right and top to bottom.
    pub fn see(&self, pool: &Pool, nt: usize, p: &Pixmap) -> Vec<f32> {
        assert!(p.w % CELL == 0 && p.h % CELL == 0 && p.w * p.h > 0);
        let (pw, ph) = (p.w / PS, p.h / PS);
        let n = pw * ph;
        // the patches of a window stand together
        let (mut xy, mut wins) = (vec![], vec![]);
        for wy in (0..ph).step_by(SIDE) {
            for wx in (0..pw).step_by(SIDE) {
                let from = xy.len();
                xy.extend((wy..(wy + SIDE).min(ph)).flat_map(|y| (wx..(wx + SIDE).min(pw)).map(move |x| (x, y))));
                wins.push((from, xy.len() - from));
            }
        }
        let mut at = vec![0; n];
        xy.iter().enumerate().for_each(|(i, &(x, y))| at[y * pw + x] = i);
        let np = n.div_ceil(32) * 32 + 32;
        let nm = (n / 4).div_ceil(32) * 32;
        // (a head's channels are turned in pairs: the first half of them by the column, the others by the row)
        let turns: Vec<[(f32, f32); HW / 2]> = xy.iter().map(|&(x, y)| std::array::from_fn(|i| {
            const H: usize = HW / 4;
            let a = (if i < H { x } else { y } + 1) as f32 * 10000f32.powf(-((i % H) as f32) / H as f32);
            (a.cos(), a.sin())
        })).collect();
        let mut bufs = [np * N, np * FF, np * N, np * N, np * N, np * N, nm * OUT].map(|n| vec![0f32; n]);
        let mut pk = vec![0u32; (np * NH * HW).max(np.min(BATCH) * FF / 2)];
        let pk = P(pk.as_mut_ptr());
        let [x, f, h, q, k, v, o] = bufs.each_mut().map(|v| P(v.as_mut_ptr()));
        let z = [q, k, v];
        pool.run(nt, &|th: &Th| {
            // a patch's samples: x fastest, then y, then the colour; -1 to 1
            th.each(n, |t| unsafe {
                let (a, b) = xy[t];
                for i in 0..C {
                    let (c, j, k) = (i / (PS * PS), i / PS % PS, i % PS);
                    *f.at(t * C + i) = p.rgb[((b * PS + j) * p.w + a * PS + k) * 3 + c] as f32 / 127.5 - 1.0;
                }
            });
            product(th, W::Mem(&self.conv), N, C, f, n, h, N, pk);
            th.each(n, |t| unsafe {
                self.place(xy[t].0, xy[t].1, pw, ph, h.sl(t * N, N));
                norm(h.at(t * N), x.at(t * N), &self.pre);
            });
            for (l, b) in self.blk.iter().enumerate() {
                let w = |i: usize| W::File(&self.g, &b.w[i]);
                th.each(n, |t| unsafe { norm(x.at(t * N), h.at(t * N), &b.ln[0]) });
                for i in 0..3 {
                    product(th, w(i), N, N, h, n, z[i], N, pk);
                }
                th.each(n, |t| unsafe {
                    for i in 0..3 {
                        let r = z[i].sl(t * N, N);
                        r.iter_mut().zip(&b.b[i]).for_each(|(r, b)| *r += b);
                        if i < 2 {
                            for (j, r) in r.chunks_exact_mut(2).enumerate() {
                                let (c, s) = turns[t][j % (HW / 2)];
                                (r[0], r[1]) = (r[0] * c - r[1] * s, r[0] * s + r[1] * c);
                            }
                        }
                    }
                });
                if l + 1 == NB || (l + 1) % 4 == 0 {
                    attend(th, &z, 0, n, h, pk);
                } else {
                    wins.iter().for_each(|&(from, n)| attend(th, &z, from, n, h, pk));
                }
                product(th, w(3), N, N, h, n, q, N, pk);
                th.each(n, |t| unsafe {
                    add(x.at(t * N), q.at(t * N), &b.b[3]);
                    norm(x.at(t * N), h.at(t * N), &b.ln[1]);
                });
                product(th, w(4), FF, N, h, n, f, FF, pk);
                th.each(n, |t| unsafe { gelu(f.at(t * FF), FF, Some(&b.b[4])) });
                product(th, w(5), N, FF, f, n, h, N, pk);
                th.each(n, |t| unsafe { add(x.at(t * N), h.at(t * N), &b.b[5]) });
            }
            // a cell's four patches are one row, channel by channel
            th.each(n, |t| unsafe { norm(x.at(t * N), h.at(t * N), &self.post) });
            th.each(n / 4, |t| unsafe {
                let (a, b) = (t % (pw / 2) * 2, t / (pw / 2) * 2);
                for s in 0..4 {
                    let r = h.sl(at[(b + s / 2) * pw + a + s % 2] * N, N);
                    for (c, r) in r.iter().enumerate() {
                        *f.at(t * 4 * N + c * 4 + s) = *r;
                    }
                }
            });
            let w = |i: usize| W::File(&self.g, &self.mm[i]);
            product(th, w(0), MID, 4 * N, f, n / 4, h, MID, pk);
            th.each(n / 4, |t| unsafe { gelu(h.at(t * MID), MID, None) });
            product(th, w(1), MID, MID, h, n / 4, f, MID, pk);
            th.each(n / 4, |t| unsafe { gelu(f.at(t * MID), MID, None) });
            product(th, w(2), OUT, MID, f, n / 4, o, OUT, pk);
        });
        let [.., mut o] = bufs;
        o.truncate(n / 4 * OUT);
        o
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes_are_whole_and_within_the_limits() {
        for w in (1..6000).step_by(37) {
            for h in [1, 5, 27, 33, 480, 777, 4000] {
                let (a, b) = fit(w, h, 1024);
                assert!(a % CELL == 0 && b % CELL == 0 && a > 0 && b > 0 && a * b / CELL / CELL <= 1024, "{w} {h}: {a} {b}");
            }
        }
        assert_eq!(fit(896, 896, 1024), (896, 896));
    }
    #[test]
    fn gelu_is_the_exact_one() {
        let mut x = [-3.0f32, -1.0, 0.0, 0.5, 1.0, 2.0, 5.0, -9.0];
        unsafe { gelu(x.as_mut_ptr(), 8, None) };
        let want = [-0.004_049_7, -0.158_655_3, 0.0, 0.345_731_2, 0.841_344_7, 1.954_499_7, 4.999_998_6, 0.0];
        assert!(x.iter().zip(want).all(|(a, b): (&f32, f32)| (a - b).abs() < 3e-6), "{x:?}");
    }
}
