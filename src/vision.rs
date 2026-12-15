//! The vision tower: a picture to rows the language model reads in place of its tokens' embeddings. 27 blocks of plain
//! attention over every 16x16 patch, then a merger that makes one row of four patches.
//!
//! The weights stay in the projector file (f16, mapped) and are laid out 32 rows at a time as they are used, so the
//! tower takes no memory until a picture comes. All products are tiles of 32 x 32 (`tile`), f16 in and f32 out, on the
//! clusters' matrix units: weights by patches, and in the attention queries by keys and scores by values.
use crate::gguf::Gguf;
use crate::image::Pixmap;
use crate::kern::to_f16;
use crate::load::P;
use crate::model::scratch;
use crate::pool::{Pool, Th};
use std::path::Path;

#[cfg(target_arch = "aarch64")]
#[path = "arm/vision.rs"]
pub mod arch;
#[cfg(target_arch = "x86_64")]
#[path = "x86/vision.rs"]
mod arch;
use arch::*;

/// channels, heads' width, heads, blocks, feed-forward width, patch side, merged channels, rows' width
pub const N: usize = 1152;
pub const HW: usize = N / NH;
pub const NH: usize = 16;
const NB: usize = 27;
pub const FF: usize = 4304;
const PS: usize = 16;
pub const M4: usize = 4 * N;
const OUT: usize = crate::load::D;
/// the side of the learned position table
const SIDE: usize = 48;
/// pixels a token covers, each way
pub const CELL: usize = 2 * PS;
/// the fewest tokens a picture gets: smaller ones are enlarged, as the model's own preprocessor does
const LEAST: usize = 64;

/// FF and a head in whole tiles
const FP: usize = FF.div_ceil(32) * 32;
const HP: usize = HW.div_ceil(32) * 32;
/// the pairs of a head's channels that the position turns: the first half of them by the row, the others by the column
const PAIRS: usize = HW / 2;

pub struct Block {
    pub ln1: [Vec<f32>; 2],
    pub ln2: [Vec<f32>; 2],
    pub bias: [Vec<f32>; 4],
    /// where qkv, out, up and down lie in the file
    pub w: [String; 4],
}
pub struct Tower {
    g: Gguf,
    conv: Vec<u16>,
    conv_b: Vec<f32>,
    pos: Vec<f32>,
    pub blk: Vec<Block>,
    pub post: [Vec<f32>; 2],
    pub mm_b: [Vec<f32>; 2],
}
/// The size a picture is read at: whole cells, its shape kept as well as they allow, between LEAST and `most` tokens.
pub fn fit(w: usize, h: usize, most: usize) -> (usize, usize) {
    let c = CELL as f64;
    let (w, h) = (w as f64 / c, h as f64 / c);
    let near = |x: f64| x.round().max(1.0) as usize;
    let (a, b) = (near(w), near(h));
    let (a, b) = if a * b > most {
        let s = (most as f64 / (w * h)).sqrt();
        // a very long picture: its short side is one cell, and the other has the rest
        let f = |x: f64| ((x * s).floor() as usize).clamp(1, most);
        let (a, b) = (f(w), f(h));
        (a.min(most / b), b.min(most / a))
    } else if a * b < LEAST {
        let s = (LEAST as f64 / (w * h)).sqrt();
        let f = |x: f64| ((x * s).ceil() as usize).clamp(1, most);
        let (a, b) = (f(w), f(h));
        (a.min(most / b), b.min(most / a))
    } else {
        (a, b)
    };
    (a.max(1) * CELL, b.max(1) * CELL)
}

/// `pack` for 32 rows of f32, `cols` long and `stride` apart; t holds 32 x cols values.
unsafe fn pack_f(x: *const f32, stride: usize, cols: usize, t: *mut u16, o: *mut u32) {
    unsafe {
        for r in 0..32 {
            to_f16(t.add(r * cols), x.add(r * stride), cols);
        }
        pack(t as *const u32, cols / 2, cols / 2, o);
    }
}
/// How many patches' rows a product takes at once: what the clusters' caches hold.
const BATCH: usize = 1024;
/// y = x w' for n rows of x (rows up to the next multiple of 32 are there too). w: f16, rows x cols; pk holds x packed.
#[allow(clippy::too_many_arguments)]
fn product(th: &Th, w: &[u16], rows: usize, cols: usize, x: P<f32>, xs: usize, n: usize, y: P<f32>, ys: usize, pk: P<u32>) {
    let size = 32 * cols / 2;
    for n0 in (0..n).step_by(BATCH) {
        let (x, y, g) = (P(x.at(n0 * xs)), P(y.at(n0 * ys)), (n - n0).min(BATCH).div_ceil(32));
        th.each(g, |g| scratch(64 * cols, |t| unsafe { pack_f(x.at(g * 32 * xs), xs, cols, t as *mut u16, pk.at(g * size)) }));
        th.each(rows.div_ceil(32), |p| {
            scratch(size * 8, |a| unsafe {
                let (a, w) = (a as *mut u32, &w[p * 32 * cols..]);
                if w.len() >= 32 * cols {
                    pack(w.as_ptr() as *const u32, cols / 2, cols / 2, a);
                } else {
                    // the last rows, filled up to 32
                    let t = std::slice::from_raw_parts_mut(a.add(size) as *mut u16, 32 * cols);
                    t.fill(0);
                    t[..w.len()].copy_from_slice(w);
                    pack(t.as_ptr() as *const u32, cols / 2, cols / 2, a);
                }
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

impl Tower {
    pub fn open(p: &Path) -> Result<Tower, String> {
        let g = Gguf::open(p);
        // this tower only: every size is fixed above
        let is = |k: &str, v: usize| g.int(&format!("clip.vision.{k}")) == Some(v as i64);
        let same = is("embedding_length", N) && is("block_count", NB) && is("feed_forward_length", FF);
        if !same || !is("projection_dim", OUT) || !is("patch_size", PS) || !is("attention.head_count", NH) {
            return Err(format!("{} is not this model's vision file", p.display()));
        }
        let two = |n: &str| [g.f32s(&format!("{n}.weight")), g.f32s(&format!("{n}.bias"))];
        let blk = (0..NB).map(|l| {
            let f = |x: &str| format!("v.blk.{l}.{x}");
            let w = ["attn_qkv", "attn_out", "ffn_up", "ffn_down"];
            Block {
                ln1: two(&f("ln1")),
                ln2: two(&f("ln2")),
                bias: w.map(|x| g.f32s(&f(&format!("{x}.bias")))),
                w: w.map(|x| f(&format!("{x}.weight"))),
            }
        });
        // the convolution has a kernel for each of two frames; a still picture is both
        let sum = g.f32s("v.patch_embd.weight").into_iter().zip(g.f32s("v.patch_embd.weight.1")).map(|(a, b)| a + b);
        let sum: Vec<f32> = sum.collect();
        let mut conv = vec![0; sum.len()];
        for (s, o) in sum.chunks_exact(8).zip(conv.chunks_exact_mut(8)) {
            unsafe { to_f16(o.as_mut_ptr(), s.as_ptr(), 8) };
        }
        Ok(Tower {
            blk: blk.collect(),
            conv,
            conv_b: g.f32s("v.patch_embd.bias"),
            pos: g.f32s("v.position_embd.weight"),
            post: two("v.post_ln"),
            mm_b: [g.f32s("mm.0.bias"), g.f32s("mm.2.bias")],
            g,
        })
    }
    pub fn w(&self, n: &str) -> &[u16] {
        let t = self.g.tensor(n);
        assert_eq!(t.ty, 1, "{n} is not f16");
        unsafe { std::slice::from_raw_parts(self.g.data(t).as_ptr() as *const u16, t.cols * t.rows) }
    }
    /// The learned place of patch (x, y) of a pw x ph picture: the table stretched over it, corners on corners.
    fn place(&self, x: usize, y: usize, pw: usize, ph: usize, o: &mut [f32]) {
        let at = |i: usize, d: usize| {
            let s = if d > 1 { i as f32 * ((SIDE - 1) as f32 / (d - 1) as f32) } else { 0.0 };
            let a = (s as usize).min(SIDE - 1);
            (a, (a + 1).min(SIDE - 1), s - a as f32)
        };
        let ((x0, x1, fx), (y0, y1, fy)) = (at(x, pw), at(y, ph));
        let row = |x: usize, y: usize| &self.pos[(y * SIDE + x) * N..][..N];
        let (a, b, c, d) = (row(x0, y0), row(x1, y0), row(x0, y1), row(x1, y1));
        for i in 0..N {
            o[i] += (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (c[i] * (1.0 - fx) + d[i] * fx) * fy;
        }
    }
    /// The rows of a picture whose sides are whole cells: one for each, left to right and top to bottom.
    /// `card` may do all but the first step: it is given the patches' rows, how many, and the turns of their places.
    pub fn see(&self, pool: &Pool, nt: usize, p: &Pixmap, mut card: impl FnMut(&Tower, P<f32>, usize, &[f32]) -> Option<Vec<f32>>) -> Vec<f32> {
        assert!(p.w % CELL == 0 && p.h % CELL == 0 && p.w * p.h > 0);
        let (pw, ph) = (p.w / PS, p.h / PS);
        let n = pw * ph;
        let np = n.div_ceil(32) * 32;
        // the patches of a cell stand together
        let xy = |t: usize| {
            let (c, i) = (t / 4, t % 4);
            (c % (pw / 2) * 2 + i % 2, c / (pw / 2) * 2 + i / 2)
        };
        let new = |n: usize| vec![0f32; n];
        let (mut x, mut y, mut z) = (new(np * N), new(np * FP), new(np * 3 * N));
        let nm = (n / 4).div_ceil(32) * 32;
        let (mut att, mut emb) = (new(np * N), new(nm * OUT));
        // (the attention's packed keys and values, or a product's rows)
        let mut pk = vec![0u32; (np * NH * (HW + HP) / 2).max(np.min(BATCH) * M4 / 2)];
        let pk = P(pk.as_mut_ptr());
        let [x, y, z, att, o] = [&mut x, &mut y, &mut z, &mut att, &mut emb].map(|v| P(v.as_mut_ptr()));
        let cs: Vec<([f32; PAIRS], [f32; PAIRS])> = (0..n).map(|t| {
            let (a, b) = xy(t);
            let f = |i: usize| {
                const H: usize = PAIRS / 2;
                (if i < H { b } else { a }) as f32 * 10000f32.powf(-((i % H) as f32) / H as f32)
            };
            (std::array::from_fn(|i| f(i).cos()), std::array::from_fn(|i| f(i).sin()))
        }).collect();
        pool.run(nt, &|th: &Th| {
            // a patch's samples: x fastest, then y, then the colour; -1 to 1
            const C: usize = 3 * PS * PS;
            th.each(n, |t| unsafe {
                let (a, b) = xy(t);
                for i in 0..C {
                    let (c, j, k) = (i / (PS * PS), i / PS % PS, i % PS);
                    *y.at(t * C + i) = p.rgb[((b * PS + j) * p.w + a * PS + k) * 3 + c] as f32 / 127.5 - 1.0;
                }
            });
            product(th, &self.conv, N, C, y, C, n, x, N, pk);
            th.each(n, |t| unsafe {
                let (a, b) = xy(t);
                let x = x.sl(t * N, N);
                x.iter_mut().zip(&self.conv_b).for_each(|(x, b)| *x += b);
                self.place(a, b, pw, ph, x);
            });
        });
        let turns: Vec<f32> = cs.iter().flat_map(|(c, s)| c.iter().chain(s).copied()).collect();
        if let Some(v) = card(self, x, n, &turns) {
            return v;
        }
        pool.run(nt, &|th: &Th| {
            for b in &self.blk {
                th.each(n, |t| unsafe { norm(x.at(t * N), y.at(t * N), &b.ln1) });
                product(th, self.w(&b.w[0]), 3 * N, N, y, N, n, z, 3 * N, pk);
                th.each(n, |t| unsafe {
                    let r = z.at(t * 3 * N);
                    for (i, b) in b.bias[0].iter().enumerate() {
                        *r.add(i) += b;
                    }
                    let (c, s) = &cs[t];
                    for h in 0..2 * NH {
                        let q = r.add(h * HW);
                        for i in 0..PAIRS {
                            let (a, b) = (*q.add(i), *q.add(i + PAIRS));
                            *q.add(i) = a * c[i] - b * s[i];
                            *q.add(i + PAIRS) = a * s[i] + b * c[i];
                        }
                    }
                });
                attend(th, z, n, att, pk);
                product(th, self.w(&b.w[1]), N, N, att, N, n, y, N, pk);
                th.each(n, |t| unsafe {
                    add(x.at(t * N), y.at(t * N), &b.bias[1]);
                    norm(x.at(t * N), att.at(t * N), &b.ln2);
                });
                product(th, self.w(&b.w[2]), FF, N, att, N, n, y, FP, pk);
                th.each(n, |t| unsafe { gelu(y.at(t * FP), &b.bias[2]) });
                product(th, self.w(&b.w[3]), N, FF, y, FP, n, att, N, pk);
                th.each(n, |t| unsafe { add(x.at(t * N), att.at(t * N), &b.bias[3]) });
            }
            // a cell's four patches are one row of the merger
            th.each(n, |t| unsafe { norm(x.at(t * N), y.at(t * N), &self.post) });
            product(th, self.w("mm.0.weight"), M4, M4, y, M4, n / 4, z, M4, pk);
            th.each(n / 4, |t| unsafe { gelu(z.at(t * M4), &self.mm_b[0]) });
            product(th, self.w("mm.2.weight"), OUT, M4, z, M4, n / 4, o, OUT, pk);
            th.each(n / 4, |t| unsafe {
                o.sl(t * OUT, OUT).iter_mut().zip(&self.mm_b[1]).for_each(|(x, b)| *x += b);
            });
        });
        emb.truncate(n / 4 * OUT);
        emb
    }
}
/// Every patch attends to every patch. z: each one's queries, keys and values.
fn attend(th: &Th, z: P<f32>, n: usize, o: P<f32>, pk: P<u32>) {
    let g = n.div_ceil(32);
    // for each head: the keys packed by patches, then the values' channels 32 at a time, packed by pairs of patches
    let kp = |h: usize| pk.at(h * g * 16 * (HW + HP));
    let vp = |h: usize, c: usize| pk.at((h * (HW + HP) + HW + c) * g * 16);
    th.each(NH * g, |i| {
        scratch(32 * HW * 2, |t| unsafe {
            let (h, g0) = (i / g, i % g * 32);
            let at = |t: usize, c: usize| z.at(t * 3 * N + c * N + h * HW) as *const f32;
            pack_f(at(g0, 1), 3 * N, HW, t as *mut u16, kp(h).add(g0 * HW / 2));
            for t in (g0..(g0 + 32).min(n)).step_by(2) {
                for c in (0..HW).step_by(8) {
                    put2(at(t, 2).add(c), at(t + 1, 2).add(c), vp(h, c / 32 * 32), t, c % 32);
                }
            }
        })
    });
    th.each(NH * g, |i| {
        scratch((HW + HP + g * 32 + g * 16) * 32 * 4, |b| unsafe {
            let (h, q0) = (i / g, i % g * 32);
            let q = b as *mut u32;
            let y = q.add(HW * 32) as *mut f32;
            let s = y.add(HP * 32);
            let w = s.add(g * 32 * 32) as *mut u32;
            pack_f(z.at(q0 * 3 * N + h * HW), 3 * N, HW, y as *mut u16, q);
            for k in 0..g {
                tile(q, kp(h).add(k * 16 * HW), HW / 2, s.add(k * 32 * 32), 32);
            }
            softmax(s, n, 1.0 / (HW as f32).sqrt(), q as *mut f32, w);
            for c in (0..HP).step_by(32) {
                tile(vp(h, c), w, n / 2, y.add(c), HP);
            }
            for t in 0..32 {
                let (a, d, o) = (*(q.add(t) as *const f32), y.add(t * HP), o.at((q0 + t) * N + h * HW));
                for c in 0..HW {
                    *o.add(c) = *d.add(c) * a;
                }
            }
        })
    });
}
/// Checks `tile` and `pack` against a plain loop.
pub fn test() {
    let f = |i: usize| ((i * 7919 % 1009) as f32 - 500.0) / 256.0;
    for cols in [8, 72, 1152] {
        let (a, b): (Vec<f32>, Vec<f32>) = (0..cols * 32).map(|i| (f(i), f(i + 12345))).unzip();
        let (mut t, mut p, mut q) = (vec![0u16; cols * 32], vec![0u32; cols * 16], vec![0u32; cols * 16]);
        let mut y = vec![0f32; 32 * 40];
        unsafe {
            pack_f(a.as_ptr(), cols, cols, t.as_mut_ptr(), p.as_mut_ptr());
            pack_f(b.as_ptr(), cols, cols, t.as_mut_ptr(), q.as_mut_ptr());
            tile(p.as_ptr(), q.as_ptr(), cols / 2, y.as_mut_ptr(), 40);
        }
        let plain = |t: usize, r: usize| (0..cols).map(|c| (a[r * cols + c] * b[t * cols + c]) as f64).sum::<f64>();
        // (the products are about 1 in size)
        let off = (0..1024).map(|i| (y[i / 32 * 40 + i % 32] as f64 - plain(i / 32, i % 32)).abs()).fold(0.0, f64::max);
        let off = off / cols as f64;
        println!("tile of {cols}: off by {off:.1e} a product at most: {}", if off < 1e-5 { "right" } else { "WRONG" });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes_are_whole_and_within_the_limits() {
        for w in (1..6000).step_by(37) {
            for h in [1, 5, 31, 33, 480, 777, 4000, 60000] {
                let (a, b) = fit(w, h, 1024);
                assert!(a % CELL == 0 && b % CELL == 0 && a > 0 && b > 0 && a * b / CELL / CELL <= 1024, "{w} {h}: {a} {b}");
            }
        }
        assert_eq!(fit(640, 480, 1024), (640, 480));
        assert_eq!(fit(640, 488, 1024), (640, 480));
        assert_eq!(fit(1, 1, 1024), (256, 256));
    }
}
