//! Ideogram 4.6 dev's image transformer (asked for on 2026-12-14): 34 equal blocks over one row of tokens, the prompt's
//! and then the picture's. Only the steps run here; stable-diffusion.cpp reads the prompt and decodes the picture
//! (scripts/ideogram-draw.py joins them). ARM only: attention needs the SME units' f16 products.
use crate::gguf::{Gguf, krow, row};
use crate::kern::*;
use crate::load::P;
use crate::npy::Lora;
use crate::pool::{Pool, Th};
use crate::vision::arch::{pack, put2, softmax, tile};
use std::path::Path;
use std::time::Instant;

pub const D: usize = 4608;
const FF: usize = 12288;
const NH: usize = 18;
const HW: usize = D / NH;
const COND: usize = 53248;
const LLM: usize = 13;
const AD: usize = 512;
pub const CH: usize = 128;
/// Tokens a product takes at once (a multiple of 32).
const BLOCK: usize = 1024;
/// Rows of a matrix a thread takes at once.
const ROWS: usize = 32;

struct Layer { qkv: W8, o: W8, w1: W8, w2: W8, w3: W8, nq: Vec<f32>, nk: Vec<f32>, norm: [Vec<f32>; 4], ad_w: Vec<f32>, ad_b: Vec<f32> }
pub struct Model { g: Gguf, l: Vec<Layer>, lora: Option<Lora>, exact: bool, two: bool,
    /// where to save every layer's tokens, for scripts/check.py
    pub dump: Option<String> }

/// One block's scales and gates for one step.
struct Mods { sa: Vec<f32>, ga: Vec<f32>, sm: Vec<f32>, gm: Vec<f32> }

fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }
/// y = W x + b on one thread, W given row by row
fn affine(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).zip(b).map(|(w, b)| b + unsafe { dot(w.as_ptr(), x.as_ptr(), x.len()) }).collect()
}
/// What an add-on adds to row r of a layer's matrix: the sum of B's row r times A.
struct Add { a: Vec<f32>, b: Vec<f32>, r0: usize }
fn adds(lora: &Option<Lora>, layer: usize, what: &str) -> Vec<Add> {
    let Some(l) = lora else { return vec![] };
    let parts: &[(&str, usize)] = match what { "attention.qkv" => &[("to_q", 0), ("to_k", D), ("to_v", 2 * D)], "attention.o" => &[("to_out.0", 0)], _ => &[] };
    parts.iter().filter_map(|&(n, r0)| {
        let k = format!("transformer.layers.{layer}.attention.{n}");
        Some(Add { a: l.get(&format!("{k}.lora_A.weight"))?, b: l.get(&format!("{k}.lora_B.weight"))?, r0 })
    }).collect()
}
/// Row r of a matrix as f32, with its add-on.
fn plain(g: &Gguf, name: &str, r: usize, ad: &[Add], o: &mut [f32]) {
    let t = g.tensor(name);
    let (bl, bb) = crate::gguf::block(t.ty);
    let n = t.cols / bl * bb;
    let d = &g.data(t)[r * n..][..n];
    match t.ty {
        12 | 13 | 14 => {
            let mut q = [0u8; FF];
            let (mut st, mut off) = ([0f32; FF / 16], [0f32; FF / 16]);
            krow(t.ty, d, &mut q[..t.cols], &mut st, &mut off);
            for (i, o) in o.chunks_exact_mut(16).enumerate() { for (j, o) in o.iter_mut().enumerate() { *o = st[i] * q[i * 16 + j] as f32 - off[i]; } }
        }
        _ => row(t.ty, d, o),
    }
    for a in ad {
        if r >= a.r0 && r < a.r0 + D {
            let k = a.a.len() / t.cols;
            for (i, b) in a.b[(r - a.r0) * k..][..k].iter().enumerate() { unsafe { axpy(o, *b, &a.a[i * t.cols..][..t.cols]); } }
        }
    }
}
/// y += a x
unsafe fn axpy(y: &mut [f32], a: f32, x: &[f32]) { for (y, x) in y.iter_mut().zip(x) { *y += a * x; } }

/// o = x / rms(x) * w * (1 + s)
fn norm(x: *const f32, w: &[f32], s: Option<&[f32]>, o: *mut f32) { unsafe {
    let n = w.len();
    let k = 1.0 / (dot(x, x, n) / n as f32 + 1e-5).sqrt();
    let (x, o) = (std::slice::from_raw_parts(x, n), std::slice::from_raw_parts_mut(o, n));
    match s {
        None => for i in 0..n { o[i] = x[i] * k * w[i]; },
        Some(s) => for i in 0..n { o[i] = x[i] * k * w[i] * (1.0 + s[i]); },
    }
} }
/// h += x / rms(x) * w * g
fn add_norm(h: *mut f32, x: *const f32, w: &[f32], g: &[f32]) { unsafe {
    let n = w.len();
    let k = 1.0 / (dot(x, x, n) / n as f32 + 1e-5).sqrt();
    let (x, h) = (std::slice::from_raw_parts(x, n), std::slice::from_raw_parts_mut(h, n));
    for i in 0..n { h[i] += x[i] * k * w[i] * g[i]; }
} }

/// Working memory for n tokens, `block` at a time.
pub struct Work { n: usize, block: usize, h: P<f32>, z: P<f32>, y: P<f32>, y2: P<f32>, a: P<f32>, qp: P<u32>, kp: P<u32>, vp: P<u32>,
    xp: P<i8>, xs: P<f32>, xp2: P<i8>, xs2: P<f32>, f: P<f32>, tmp: Vec<P<u8>>, tmp_n: usize, cos: Vec<f32>, sin: Vec<f32> }

/// Where the tokens are: the prompt's at 0.., then a reference picture's grid (`rh` x `rw`, none if 0) from where the
/// prompt ends, the picture's far away on a grid.
fn angles(text: usize, rh: usize, rw: usize, gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
    let half = HW / 2;
    let om: Vec<f32> = (0..half).map(|i| 1.0 / 5_000_000f32.powf(2.0 * i as f32 / HW as f32)).collect();
    let (mut c, mut s) = (vec![], vec![]);
    let mut one = |p: [f32; 3]| for (i, om) in om.iter().enumerate() {
        let a = p[if i < 60 { i % 3 } else { 0 }] * om;
        c.push(a.cos());
        s.push(a.sin());
    };
    for i in 0..text { one([i as f32; 3]); }
    for y in 0..rh { for x in 0..rw { one([text as f32, (text + y) as f32, (text + x) as f32]); } }
    for y in 0..gh { for x in 0..gw { one([65536.0, (65536 + y) as f32, (65536 + x) as f32]); } }
    (c, s)
}

impl Work {
    /// `text` tokens, a reference grid of `rh` x `rw` among them at their end (or 0 x 0), then the picture's.
    pub fn new(text: usize, rh: usize, rw: usize, gh: usize, gw: usize, nt: usize) -> Work {
        let n = text + gh * gw;
        let m = n.div_ceil(32) * 32;
        // equal blocks, so that none is a short rest
        let b = m.div_ceil(m.div_ceil(BLOCK)).div_ceil(32) * 32;
        let (cos, sin) = angles(text - rh * rw, rh, rw, gh, gw);
        let hp = NH * HW * m / 2;
        let tmp_n = (32 * HW * 8 + m * 32 * 6 + 4096).max(FF * 16 * 2);
        Work { n, block: b, h: P::new(m * D), z: P::new(b * D), y: P::new(b * 3 * D), y2: P::new(b * FF), a: P::new(m * D), qp: P::new(hp), kp: P::new(hp), vp: P::new(hp),
            xp: P::new(b * FF), xs: P::new(b * FF / SEG), xp2: P::new(b * FF), xs2: P::new(b * FF / SEG), f: P(std::ptr::null_mut()),
            tmp: (0..nt).map(|_| P::new(tmp_n)).collect(), tmp_n, cos, sin }
    }
}

/// Seconds spent in each kind of work, for `time=1`.
#[derive(Default, Clone, Copy)]
pub struct Laps(pub [f64; 6]);
pub const LAPS: [&str; 6] = ["qkv", "split", "attention", "out", "ffn up", "ffn down"];

impl Model {
    pub fn open(p: &Path, lora: Option<Lora>, exact: bool, two: bool, pool: &Pool) -> Model {
        let g = Gguf::open(p);
        let nl = (0..).take_while(|i| g.t.contains_key(&format!("layers.{i}.attention.qkv.weight"))).count();
        let l: Vec<Layer> = (0..nl).map(|i| {
            let n = |s: &str| format!("layers.{i}.{s}");
            let w = |r, c| if exact { W8 { rows: r, cols: c, p: std::ptr::null_mut(), rs: vec![], dev: Default::default() } } else { W8::new(r, c) };
            Layer { qkv: w(3 * D, D), o: w(D, D), w1: w(FF, D), w2: w(D, FF), w3: w(FF, D),
                nq: g.f32s(&n("attention.norm_q.weight")), nk: g.f32s(&n("attention.norm_k.weight")),
                norm: ["attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"].map(|s| g.f32s(&n(&format!("{s}.weight")))),
                ad_w: g.f32s(&n("adaln_modulation.weight")), ad_b: g.f32s(&n("adaln_modulation.bias")) }
        }).collect();
        let m = Model { g, l, lora, exact, two, dump: None };
        if !exact {
            for (i, l) in m.l.iter().enumerate() {
                for (name, w) in l.mats() {
                    let (t, ad) = (format!("layers.{i}.{name}.weight"), adds(&m.lora, i, name));
                    pool.run(pool.n, &|th: &Th| th.each(w.rows / 32, |p| {
                        let mut v = [0f32; FF];
                        for r in p * 32..p * 32 + 32 { plain(&m.g, &t, r, &ad, &mut v[..w.cols]); unsafe { w.set_row(r, &v[..w.cols]); } }
                    }));
                }
            }
        }
        m
    }
    pub fn layers(&self) -> usize { self.l.len() }

    /// The prompt's features as tokens (the same for every step), then what every picture token gets added.
    pub fn prompt(&self, pool: &Pool, c: &[f32]) -> Vec<f32> {
        let n = c.len() / COND;
        let (w, b, nw) = (self.g.f32s("llm_cond_proj.weight"), self.g.f32s("llm_cond_proj.bias"), self.g.f32s("llm_cond_norm.weight"));
        let (ind, rf) = (self.g.f32s("embed_image_indicator.weight"), self.g.f32s("reference_latent_indicator.weight"));
        let mut x = vec![0f32; n * COND];
        for (x, c) in x.chunks_exact_mut(COND).zip(c.chunks_exact(COND)) {
            let k = 1.0 / (c.iter().map(|v| v * v).sum::<f32>() / COND as f32 + 1e-6).sqrt();
            // the 13 layers' values of one feature lie side by side
            for i in 0..COND { x[i] = c[i % LLM * (COND / LLM) + i / LLM] * k * nw[i]; }
        }
        let mut o = vec![0f32; n * D];
        let p = P(o.as_mut_ptr());
        pool.run(pool.n, &|th: &Th| th.each(D / 16, |r| unsafe { gemm(w.as_ptr(), COND, r * 16, r * 16 + 16, x.as_ptr(), n, p.at(0), D) }));
        for o in o.chunks_exact_mut(D) { for i in 0..D { o[i] += b[i] + ind[i] + rf[i]; } }
        o
    }

    /// A picture to edit, from its latent ([128][h][w], as the picture's): tokens of 4 x 4 of the autoencoder's own
    /// cells, a quarter as many as a picture of its size has. Returns them and their grid.
    pub fn reference(&self, pool: &Pool, l: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let (rh, rw) = (h / 2, w / 2);
        let (pw, pb) = (self.g.f32s("ref_latent_proj.weight"), self.g.f32s("ref_latent_proj.bias"));
        let (ind, rf) = (self.g.f32s("embed_image_indicator.weight"), self.g.f32s("reference_latent_indicator.weight"));
        let rc = pw.len() / D;
        // a token's channel [qy][qx][c] is the autoencoder's channel c at (4 Y + qy, 4 X + qx), which the latent keeps as
        // channel c 4 + py 2 + px at (2 Y + qy / 2, 2 X + qx / 2), py = qy % 2, px = qx % 2
        let mut x = vec![0f32; rh * rw * rc];
        for ty in 0..rh { for tx in 0..rw { for k in 0..rc {
            let (q, c) = (k / 32, k % 32);
            let (qy, qx) = (q / 4, q % 4);
            let ch = c * 4 + qy % 2 * 2 + qx % 2;
            x[(ty * rw + tx) * rc + k] = l[(ch * h + 2 * ty + qy / 2) * w + 2 * tx + qx / 2];
        } } }
        let n = rh * rw;
        let mut o = vec![0f32; n * D];
        let p = P(o.as_mut_ptr());
        pool.run(pool.n, &|th: &Th| th.each(D / 16, |r| unsafe { gemm(pw.as_ptr(), rc, r * 16, r * 16 + 16, x.as_ptr(), n, p.at(0), D) }));
        // like the prompt's tokens it is no picture to make (indicator 0), and it is a reference (1)
        for o in o.chunks_exact_mut(D) { for i in 0..D { o[i] += pb[i] + ind[i] + rf[D + i]; } }
        (o, rh, rw)
    }

    /// y = x W' for the n rows of x, each `cols` long.
    #[allow(clippy::too_many_arguments)]
    fn product(&self, th: &Th, k: &Work, i: usize, name: &str, w: &W8, x: P<f32>, n: usize, y: P<f32>, packed: bool) {
        let (c, sg) = (w.cols, segs(w.cols));
        if self.exact {
            let t = format!("layers.{i}.{name}.weight");
            let ad = adds(&self.lora, i, name);
            th.each(w.rows / 16, |p| for r in p * 16..p * 16 + 16 { plain(&self.g, &t, r, &ad, unsafe { std::slice::from_raw_parts_mut(k.f.at(r * c), c) }); });
            th.each(w.rows / 16, |p| unsafe { gemm(k.f.at(0), c, p * 16, p * 16 + 16, x.at(0), n, y.at(0), w.rows) });
            return;
        }
        if !packed {
            th.each(n.div_ceil(16), |g| unsafe {
                let t = k.tmp[th.id];
                let (q, q2) = (t.at(0) as *mut i8, t.at(16 * c) as *mut i8);
                let (mut s, mut s2) = ([0f32; 16 * FF / SEG], [0f32; 16 * FF / SEG]);
                let v = |v: usize| (g * 16 + v).min(n - 1) - g * 16;
                for j in 0..(n - g * 16).min(16) {
                    quant(x.at((g * 16 + j) * c), c, q.add(j * c), s.as_mut_ptr().add(j * sg), None);
                    if self.two { quant2(x.at((g * 16 + j) * c), c, q.add(j * c), s.as_ptr().add(j * sg), q2.add(j * c), s2.as_mut_ptr().add(j * sg), None); }
                }
                pack16(&std::array::from_fn(|j| q.add(v(j) * c) as *const i8), c, k.xp.at(g * 16 * c));
                pack_s(&std::array::from_fn(|j| s.as_ptr().add(v(j) * sg)), c, k.xs.at(g * 16 * sg));
                if self.two {
                    pack16(&std::array::from_fn(|j| q2.add(v(j) * c) as *const i8), c, k.xp2.at(g * 16 * c));
                    pack_s(&std::array::from_fn(|j| s2.as_ptr().add(v(j) * sg)), c, k.xs2.at(g * 16 * sg));
                }
            });
        }
        let none = std::ptr::null_mut();
        let pk = Pk { p: k.xp.0, xs: k.xs.0, n, p2: if self.two { k.xp2.0 } else { none }, xs2: if self.two { k.xs2.0 } else { none as *const f32 } };
        th.each(w.rows / ROWS, |r| unsafe { let r = r * ROWS; mul_strips(th.sme, Pan { p: w.p, cols: w.cols, rs: w.rs.as_ptr() }, r, r + ROWS, pk, y.at(r), w.rows) });
    }

    fn layer(&self, th: &Th, i: usize, k: &Work, m: &Mods, laps: P<f64>) {
        let (l, n) = (&self.l[i], k.n);
        let t = std::cell::Cell::new(Instant::now());
        let lap = |j: usize| if th.id == 0 { unsafe { *laps.at(j) += t.get().elapsed().as_secs_f64() }; t.set(Instant::now()); };
        let gs = n.div_ceil(32);
        // queries, keys and values: normed, turned, and packed by head as f16
        for n0 in (0..n).step_by(k.block) {
            let b = (n - n0).min(k.block);
            th.each(b, |t| norm(k.h.at((n0 + t) * D), &l.norm[0], Some(&m.sa), k.z.at(t * D)));
            self.product(th, k, i, "attention.qkv", &l.qkv, k.z, b, k.y, false);
            lap(0);
            th.each(NH * b.div_ceil(32), |j| unsafe {
                let (h, g) = (j % NH, j / NH * 32);
                let f = k.tmp[th.id].at(0) as *mut f32;
                let t16 = f.add(32 * HW) as *mut u16;
                for (part, w, out) in [(0, &l.nq, k.qp), (1, &l.nk, k.kp)] {
                    for t in 0..32 {
                        let (o, at) = (f.add(t * HW), n0 + g + t);
                        if g + t >= b { std::slice::from_raw_parts_mut(o, HW).fill(0.0); continue; }
                        norm(k.y.at((g + t) * 3 * D + part * D + h * HW), w, None, o);
                        let (a, c) = std::slice::from_raw_parts_mut(o, HW).split_at_mut(HW / 2);
                        let (cs, sn) = (&k.cos[at * HW / 2..][..HW / 2], &k.sin[at * HW / 2..][..HW / 2]);
                        for i in 0..HW / 2 { let (x, y) = (a[i], c[i]); a[i] = x * cs[i] - y * sn[i]; c[i] = x * sn[i] + y * cs[i]; }
                    }
                    for t in 0..32 { to_f16(t16.add(t * HW), f.add(t * HW), HW); }
                    pack(t16 as *const u32, HW / 2, HW / 2, out.at((h * gs + (n0 + g) / 32) * 16 * HW));
                }
                // values: 32 channels at a time, by pairs of tokens
                let zero = [0f32; 8];
                for t in (g..g + 32).step_by(2) { for c in (0..HW).step_by(8) {
                    let v = |t: usize| if t < b { k.y.at(t * 3 * D + 2 * D + h * HW + c) as *const f32 } else { zero.as_ptr() };
                    put2(v(t), v(t + 1), k.vp.at((h * HW + c / 32 * 32) * gs * 16), n0 + t, c % 32);
                } }
            });
            lap(1);
        }
        th.each(NH * gs, |j| unsafe {
            let (h, q0) = (j / gs, j % gs * 32);
            let inv = k.tmp[th.id].at(0) as *mut f32;
            let y = inv.add(32);
            let s = y.add(32 * HW);
            let w = s.add(gs * 32 * 32) as *mut u32;
            let q = k.qp.at((h * gs + q0 / 32) * 16 * HW);
            for g in 0..gs { tile(q, k.kp.at((h * gs + g) * 16 * HW), HW / 2, s.add(g * 32 * 32), 32); }
            softmax(s, n, 1.0 / (HW as f32).sqrt(), inv, w);
            for c in (0..HW).step_by(32) { tile(k.vp.at((h * HW + c) * gs * 16), w, n.div_ceil(2), y.add(c), HW); }
            for t in 0..32.min(n - q0) {
                let (a, o) = (*inv.add(t), k.a.at((q0 + t) * D + h * HW));
                for c in 0..HW { *o.add(c) = *y.add(t * HW + c) * a; }
            }
        });
        lap(2);
        for n0 in (0..n).step_by(k.block) {
            let b = (n - n0).min(k.block);
            self.product(th, k, i, "attention.o", &l.o, P(k.a.at(n0 * D)), b, k.z, false);
            th.each(b, |t| add_norm(k.h.at((n0 + t) * D), k.z.at(t * D), &l.norm[1], &m.ga));
        }
        lap(3);
        for n0 in (0..n).step_by(k.block) {
            let b = (n - n0).min(k.block);
            th.each(b, |t| norm(k.h.at((n0 + t) * D), &l.norm[2], Some(&m.sm), k.z.at(t * D)));
            self.product(th, k, i, "feed_forward.w1", &l.w1, k.z, b, k.y, false);
            self.product(th, k, i, "feed_forward.w3", &l.w3, k.z, b, k.y2, true);
            th.each(b, |t| unsafe { silu_mul(k.y.at(t * FF), k.y2.at(t * FF), FF) });
            lap(4);
            self.product(th, k, i, "feed_forward.w2", &l.w2, k.y, b, k.z, false);
            th.each(b, |t| add_norm(k.h.at((n0 + t) * D), k.z.at(t * D), &l.norm[3], &m.gm));
            lap(5);
        }
    }

    /// The velocity at time 1 - sigma for the picture x ([128][h][w]), as the sampler wants it.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self, pool: &Pool, k: &mut Work, text: &[f32], x: &[f32], gh: usize, gw: usize, sigma: f32, laps: &mut Laps) -> Vec<f32> {
        assert!(self.l.iter().all(|l| l.ad_w.len() == 4 * D * AD) && k.tmp_n > 0);
        if self.exact && k.f.0.is_null() { k.f = P::new(3 * D * D.max(FF)); }
        let g = |n: &str| self.g.f32s(n);
        let (ng, nt) = (gh * gw, text.len() / D);
        // time
        let t = 1.0 - sigma;
        let half = D / 2;
        let ph = |i: usize| (-(10000f32.ln()) / (half - 1) as f32 * i as f32).exp() * t * 10000.0;
        let e: Vec<f32> = (0..D).map(|i| if i < half { ph(i).sin() } else { ph(i - half).cos() }).collect();
        let e: Vec<f32> = affine(&g("t_embedding.mlp_in.weight"), &g("t_embedding.mlp_in.bias"), &e).into_iter().map(silu).collect();
        let e = affine(&g("t_embedding.mlp_out.weight"), &g("t_embedding.mlp_out.bias"), &e);
        let ad: Vec<f32> = affine(&g("adaln_proj.weight"), &g("adaln_proj.bias"), &e).into_iter().map(silu).collect();
        let mods: Vec<Mods> = self.l.iter().map(|l| {
            let v = affine(&l.ad_w, &l.ad_b, &ad);
            let th = |v: &[f32]| v.iter().map(|x| x.tanh()).collect();
            Mods { sa: v[..D].to_vec(), ga: th(&v[D..2 * D]), sm: v[2 * D..3 * D].to_vec(), gm: th(&v[3 * D..]) }
        }).collect();
        // tokens
        let (iw, ib, ind, rf) = (g("input_proj.weight"), g("input_proj.bias"), g("embed_image_indicator.weight"), g("reference_latent_indicator.weight"));
        unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), k.h.0, text.len()); }
        // a token's channel [p2][p1][32] is the picture's [32][p2][p1]
        let chan = |c: usize| c % 32 * 4 + c / 32;
        let (k, l) = (&*k, P(laps.0.as_mut_ptr()));
        pool.run(pool.n, &|th: &Th| {
            th.each(ng, |p| unsafe {
                let v: [f32; CH] = std::array::from_fn(|c| x[chan(c) * ng + p]);
                let h = k.h.at((nt + p) * D);
                for i in 0..D { *h.add(i) = dot(iw.as_ptr().add(i * CH), v.as_ptr(), CH) + ib[i] + ind[D + i] + rf[i]; }
            });
            let save = |name: String| if let Some(d) = &self.dump {
                th.one(|| crate::npy::save(&Path::new(d).join(name + ".npy"), &[k.n, D], unsafe { std::slice::from_raw_parts(k.h.0, k.n * D) }).unwrap());
            };
            save("in".into());
            for (i, m) in mods.iter().enumerate() { self.layer(th, i, k, m, l); save(i.to_string()); }
        });
        // out
        let ad2: Vec<f32> = ad.iter().map(|&x| silu(x)).collect();
        let s = affine(&g("final_layer.adaln_modulation.weight"), &g("final_layer.adaln_modulation.bias"), &ad2);
        let (w, b) = (g("final_layer.linear.weight"), g("final_layer.linear.bias"));
        let mut o = vec![0f32; CH * ng];
        for p in 0..ng {
            let h = unsafe { std::slice::from_raw_parts(k.h.at((nt + p) * D), D) };
            let mean = h.iter().sum::<f32>() / D as f32;
            let k = 1.0 / (h.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / D as f32 + 1e-6).sqrt();
            let h: Vec<f32> = h.iter().zip(&s).map(|(x, s)| (x - mean) * k * (1.0 + s)).collect();
            for (c, v) in affine(&w, &b, &h).into_iter().enumerate() { o[chan(c) * ng + p] = -v; }
        }
        o
    }
}
impl Layer {
    fn mats(&self) -> [(&'static str, &W8); 5] {
        [("attention.qkv", &self.qkv), ("attention.o", &self.o), ("feed_forward.w1", &self.w1), ("feed_forward.w2", &self.w2), ("feed_forward.w3", &self.w3)]
    }
}

const USE: &str = "a16 ideogram run model=<gguf> cond=<npy> start=<npy> sigmas=<npy> out=<npy> [lora=<safetensors>] [steps=<n>] [planes=1|2] [exact=1] [time=1] [threads=18] [dump=<folder>] [ref=<npy>]
a16 ideogram serve model=<gguf> [lora=<safetensors>] [planes=1|2] [exact=1] [threads=18] [idle=<seconds>]
  keeps the model loaded and reads jobs from its input, one a line, settings apart by tabs: cond= start= sigmas= out= [steps=]
  [ref=] [time=1] [dump=]; answers each with \"done\" or \"error: ...\" on a line. Ends at the input's end, or after idle seconds
  without a job.
a16 ideogram cmp <npy> <npy>";
const MODEL_KEYS: [&str; 5] = ["model", "lora", "planes", "exact", "threads"];
const JOB_KEYS: [&str; 8] = ["cond", "start", "sigmas", "out", "steps", "time", "dump", "ref"];

fn setting<'a>(a: &'a [String], k: &str) -> Option<&'a str> { a.iter().find_map(|x| x.strip_prefix(k)?.strip_prefix('=')) }

/// The pool and the model as `model=` and the others ask.
fn open(a: &[String]) -> Result<(Pool, Model, usize), String> {
    let get = |k: &str| setting(a, k);
    let nt = get("threads").map_or(Ok(crate::pool::all()), |v| v.parse().map_err(|_| "threads".to_string()))?.clamp(1, crate::pool::all());
    let lora = get("lora").map(|p| Lora::open(Path::new(p))).transpose()?;
    if let Some(l) = &lora { println!("add-on: {} tensors", l.len()); }
    let pool = Pool::new(nt);
    let t = Instant::now();
    let m = Model::open(Path::new(get("model").ok_or(format!("model= is missing\n{USE}"))?), lora, get("exact") == Some("1"), get("planes") == Some("2"), &pool);
    println!("loaded {} layers in {:.2} s", m.layers(), t.elapsed().as_secs_f64());
    Ok((pool, m, nt))
}

fn run(a: &[String]) -> Result<(), String> {
    for x in a { if !MODEL_KEYS.contains(&x.split('=').next().unwrap()) && !JOB_KEYS.contains(&x.split('=').next().unwrap()) { return Err(format!("unknown setting {x}\n{USE}")); } }
    let (pool, mut m, nt) = open(a)?;
    job(&mut m, &pool, nt, a)
}

/// One picture's steps: cond= start= sigmas= out= and the rest.
fn job(m: &mut Model, pool: &Pool, nt: usize, a: &[String]) -> Result<(), String> {
    let get = |k: &str| setting(a, k);
    let need = |k: &str| get(k).ok_or(format!("{k}= is missing\n{USE}"));
    let (c, x, s) = (crate::npy::load(Path::new(need("cond")?))?, crate::npy::load(Path::new(need("start")?))?, crate::npy::load(Path::new(need("sigmas")?))?);
    let out = need("out")?;
    let [1, CH, gh, gw] = x.shape[..] else { return Err(format!("start: shape {:?}", x.shape)) };
    let steps = get("steps").map_or(Ok(s.d.len() - 1), |v| v.parse().map_err(|_| "steps".to_string()))?.min(s.d.len() - 1);
    m.dump = get("dump").map(String::from);
    let t = Instant::now();
    let mut text = m.prompt(pool, &c.d);
    let (mut rh, mut rw) = (0, 0);
    if let Some(r) = get("ref") {
        let r = crate::npy::load(Path::new(r))?;
        let [1, CH, h, w] = r.shape[..] else { return Err(format!("ref: shape {:?}", r.shape)) };
        if h % 2 + w % 2 > 0 { return Err("ref: its height and width must be even".into()); }
        let (t, a, b) = m.reference(pool, &r.d, h, w);
        text.extend(t);
        (rh, rw) = (a, b);
        println!("picture to edit: {} tokens", rh * rw);
    }
    let mut w = Work::new(text.len() / D, rh, rw, gh, gw, nt);
    println!("prompt: {} tokens in {:.2} s", text.len() / D, t.elapsed().as_secs_f64());
    let mut x = x.d;
    let t0 = Instant::now();
    for i in 0..steps {
        let (t, mut laps) = (Instant::now(), Laps::default());
        let v = m.step(pool, &mut w, &text, &x, gh, gw, s.d[i], &mut laps);
        for (x, v) in x.iter_mut().zip(&v) { *x += (s.d[i + 1] - s.d[i]) * v; }
        println!("step {}/{steps} in {:.2} s", i + 1, t.elapsed().as_secs_f64());
        if get("time") == Some("1") { println!("  {}", LAPS.iter().zip(laps.0).map(|(n, t)| format!("{n} {t:.2}")).collect::<Vec<_>>().join(", ")); }
    }
    println!("{steps} steps in {:.2} s", t0.elapsed().as_secs_f64());
    crate::npy::save(Path::new(out), &[1, CH, gh, gw], &x)
}

/// The model stays loaded; jobs come on the input.
fn serve(a: &[String]) -> Result<(), String> {
    for x in a { if !MODEL_KEYS.contains(&x.split('=').next().unwrap()) && !x.starts_with("idle=") { return Err(format!("unknown setting {x}\n{USE}")); } }
    let idle = setting(a, "idle").map_or(Ok(u64::MAX / 4), |v| v.parse::<u64>().map_err(|_| "idle".to_string()))?;
    let (pool, mut m, nt) = open(a)?;
    println!("ready");
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || for l in std::io::stdin().lines() { if l.is_err() || tx.send(l.unwrap()).is_err() { break; } });
    use std::io::Write;
    loop {
        let Ok(line) = rx.recv_timeout(std::time::Duration::from_secs(idle)) else { break };
        let line = line.trim();
        if line.is_empty() { continue; }
        let args: Vec<String> = line.split('\t').map(String::from).collect();
        let r = match args.iter().find(|x| !JOB_KEYS.contains(&x.split('=').next().unwrap())) {
            Some(x) => Err(format!("unknown setting {x}")),
            None => job(&mut m, &pool, nt, &args),
        };
        match r { Ok(()) => println!("done"), Err(e) => println!("error: {}", e.replace('\n', " ")) }
        let _ = std::io::stdout().flush();
    }
    Ok(())
}
fn cmp(a: &str, b: &str) -> Result<(), String> {
    let (a, b) = (crate::npy::load(Path::new(a))?.d, crate::npy::load(Path::new(b))?.d);
    if a.len() != b.len() { return Err("different sizes".into()); }
    let e = |f: &dyn Fn(f64, f64) -> f64| a.iter().zip(&b).map(|(x, y)| f(*x as f64, *y as f64)).sum::<f64>();
    println!("relative difference {:.5}, cosine {:.6}", (e(&|x, y| (x - y) * (x - y)) / e(&|_, y| y * y)).sqrt(), e(&|x, y| x * y) / (e(&|x, _| x * x) * e(&|_, y| y * y)).sqrt());
    Ok(())
}
/// a16 ideogram run ... | a16 ideogram cmp <a> <b>
pub fn cli() {
    let a: Vec<String> = std::env::args().skip(2).collect();
    let r = match a.first().map(|s| s.as_str()) {
        Some("run") => run(&a[1..]),
        Some("serve") => serve(&a[1..]),
        Some("cmp") if a.len() == 3 => cmp(&a[1], &a[2]),
        _ => Err(USE.into()),
    };
    if let Err(e) = r { eprintln!("{e}"); std::process::exit(1); }
}
