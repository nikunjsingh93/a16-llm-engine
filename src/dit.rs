//! The blocks of an image transformer (a "DiT"), as Ideogram 4.6 and Z-Image have them: attention over one row of tokens
//! and a gated feed-forward, each normed before and after and scaled by the step's time. `ideogram.rs` and `zimage.rs`
//! hold what goes in and comes out. ARM only: attention needs the SME units' f16 products.
use crate::gguf::{Gguf, krow, row};
use crate::kern::*;
use crate::load::P;
use crate::lora::{Add, Lora};
use crate::pool::{Pool, Th};
use crate::vision::arch::{pack, put2, softmax, tile};
use std::path::Path;
use std::time::Instant;

/// The widest matrix.
const WIDE: usize = 12288;
/// Tokens a product takes at once (a multiple of 32).
const BLOCK: usize = 1024;
/// In attention: how many times 32 queries a thread takes at once, and how many times 32 keys at most.
const SIDE: usize = 4;
const KEYS: usize = 40;
/// Rows of a matrix a thread takes at once.
const ROWS: usize = 32;

/// A model's sizes and names.
pub struct Shape {
    /// a token's width, and that width in whole segments of the products (the rest is zeros)
    pub d: usize, pub pd: usize,
    /// the feed-forward's width, the heads and a head's width
    pub ff: usize, pub nh: usize, pub hw: usize,
    /// how a head's channels are turned in pairs: neighbours, or the first half with the second
    pub near: bool,
    /// what the queries' and keys' norm adds to the mean square
    pub eps: f32,
    /// the names of the attention's output, its two norms and the time's matrix
    pub out: &'static str, pub nq: &'static str, pub nk: &'static str, pub ad: &'static str,
}

pub struct Layer { name: String, qkv: W8, o: W8, w1: W8, w2: W8, w3: W8, nq: Vec<f32>, nk: Vec<f32>, norm: [Vec<f32>; 4],
    /// the time's matrix (4 d rows) and what it adds; none in a block without time
    pub ad: Option<(Vec<f32>, Vec<f32>)> }
pub struct Dit { pub s: Shape, pub g: Gguf, pub l: Vec<Layer>, pub lora: Vec<Lora>, exact: bool, two: bool,
    /// where to save every layer's tokens, for a check against another program
    pub dump: Option<String> }

/// One block's scales and gates for one step.
pub struct Mods { sa: Vec<f32>, ga: Vec<f32>, sm: Vec<f32>, gm: Vec<f32> }

pub fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }
/// y = W x + b on one thread, W given row by row
pub fn affine(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).zip(b).map(|(w, b)| b + unsafe { dot(w.as_ptr(), x.as_ptr(), x.len()) }).collect()
}
/// Row r of a matrix as f32, with its add-ons; zeros after its end.
fn plain(g: &Gguf, name: &str, r: usize, ad: &[Add], o: &mut [f32]) {
    let t = g.tensor(name);
    let (bl, bb) = crate::gguf::block(t.ty);
    let n = t.cols / bl * bb;
    let d = &g.data(t)[r * n..][..n];
    let (o, rest) = o.split_at_mut(t.cols);
    rest.fill(0.0);
    match t.ty {
        12..=14 => {
            let mut q = [0u8; WIDE];
            let (mut st, mut off) = ([0f32; WIDE / 16], [0f32; WIDE / 16]);
            krow(t.ty, d, &mut q[..t.cols], &mut st, &mut off);
            for (i, o) in o.chunks_exact_mut(16).enumerate() { for (j, o) in o.iter_mut().enumerate() { *o = st[i] * q[i * 16 + j] as f32 - off[i]; } }
        }
        _ => row(t.ty, d, o),
    }
    for a in ad { a.to_row(r, o); }
}

/// o = x / rms(x) * w * (1 + s)
pub fn norm(x: *const f32, w: &[f32], s: Option<&[f32]>, eps: f32, o: *mut f32) { unsafe {
    let n = w.len();
    let k = 1.0 / (dot(x, x, n) / n as f32 + eps).sqrt();
    let (x, o) = (std::slice::from_raw_parts(x, n), std::slice::from_raw_parts_mut(o, n));
    match s {
        None => for i in 0..n { o[i] = x[i] * k * w[i]; },
        Some(s) => for i in 0..n { o[i] = x[i] * k * w[i] * (1.0 + s[i]); },
    }
} }
/// h += x / rms(x) * w * g
fn add_norm(h: *mut f32, x: *const f32, w: &[f32], g: Option<&[f32]>) { unsafe {
    let n = w.len();
    let k = 1.0 / (dot(x, x, n) / n as f32 + 1e-5).sqrt();
    let (x, h) = (std::slice::from_raw_parts(x, n), std::slice::from_raw_parts_mut(h, n));
    match g {
        None => for i in 0..n { h[i] += x[i] * k * w[i]; },
        Some(g) => for i in 0..n { h[i] += x[i] * k * w[i] * g[i]; },
    }
} }

/// Joins two parts of 32 queries' attention: each has its products y (not divided by the sum), 1 / sum, and the largest
/// score, which its softmax took as 1.
#[allow(clippy::too_many_arguments)]
unsafe fn add(y: *mut f32, inv: &mut [f32], max: &mut [f32; 32], y1: *const f32, inv1: &[f32], max1: &[f32; 32], scale: f32, hw: usize) { unsafe {
    for t in 0..32 {
        let m = max[t].max(max1[t]);
        let (a, b) = (((max[t] - m) * scale).exp(), ((max1[t] - m) * scale).exp());
        let (y, y1) = (std::slice::from_raw_parts_mut(y.add(t * hw), hw), std::slice::from_raw_parts(y1.add(t * hw), hw));
        for (y, y1) in y.iter_mut().zip(y1) { *y = *y * a + y1 * b; }
        inv[t] = 1.0 / (a / inv[t] + b / inv1[t]);
        max[t] = m;
    }
} }

/// Working memory for n tokens, `block` at a time.
pub struct Work { n: usize, block: usize, pub h: P<f32>, z: P<f32>, y: P<f32>, y2: P<f32>, a: P<f32>, qp: P<u32>, kp: P<u32>, vp: P<u32>,
    xp: P<i8>, xs: P<f32>, xp2: P<i8>, xs2: P<f32>, f: P<f32>, tmp: Vec<P<u8>>, cos: Vec<f32>, sin: Vec<f32> }
impl Work {
    /// `turn`: the cosines and sines of every token's angles, hw / 2 each.
    pub fn new(s: &Shape, n: usize, turn: (Vec<f32>, Vec<f32>), nt: usize) -> Work {
        let (pd, ff, hw) = (s.pd, s.ff, s.hw);
        assert!(turn.0.len() == n * hw / 2);
        let m = n.div_ceil(32) * 32;
        // equal blocks, so that none is a short rest
        let b = m.div_ceil(m.div_ceil(BLOCK)).div_ceil(32) * 32;
        let hp = s.nh * hw * m / 2;
        let tmp_n = (32 * hw * 4 * (SIDE + 1).max(8) + (KEYS.min(m / 32) * 32 + 2) * 32 * 6 + SIDE * 128 + 4096).max(ff * 16 * 2);
        Work { n, block: b, h: P::new(m * s.d), z: P::new(b * pd), y: P::new(b * (3 * s.d).max(ff)), y2: P::new(b * ff), a: P::new(m * pd), qp: P::new(hp), kp: P::new(hp), vp: P::new(hp),
            xp: P::new(b * ff), xs: P::new(b * ff / SEG), xp2: P::new(b * ff), xs2: P::new(b * ff / SEG), f: P(std::ptr::null_mut()),
            tmp: (0..nt).map(|_| P::new(tmp_n)).collect(), cos: turn.0, sin: turn.1 }
    }
}

/// Seconds spent in each kind of work, for `time=1`.
#[derive(Default, Clone, Copy)]
pub struct Laps(pub [f64; 6]);
pub const LAPS: [&str; 6] = ["qkv", "split", "attention", "out", "ffn up", "ffn down"];

impl Dit {
    /// The blocks called `names`, with the add-ons worked in.
    pub fn open(g: Gguf, s: Shape, names: Vec<String>, lora: Vec<Lora>, exact: bool, two: bool, pool: &Pool) -> Result<Dit, String> {
        assert!(s.pd.is_multiple_of(SEG) && s.ff.is_multiple_of(SEG) && s.ff <= WIDE);
        let mut m = Dit { s, g, l: vec![], lora, exact, two, dump: None };
        let (d, pd, ff) = (m.s.d, m.s.pd, m.s.ff);
        for name in names {
            let n = |s: &str| format!("{name}.{s}");
            let w = |r, c| if exact { W8 { rows: r, cols: c, p: std::ptr::null_mut(), rs: vec![], dev: Default::default() } } else { W8::new(r, c) };
            let ad = n(m.s.ad);
            let ad = m.g.t.contains_key(&format!("{ad}.weight")).then(|| Ok::<_, String>((m.full(&ad)?, m.g.f32s(&format!("{ad}.bias"))))).transpose()?;
            let l = Layer { qkv: w(3 * d, pd), o: w(d, pd), w1: w(ff, pd), w2: w(d, ff), w3: w(ff, pd),
                nq: m.g.f32s(&n(m.s.nq)), nk: m.g.f32s(&n(m.s.nk)),
                norm: ["attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"].map(|s| m.g.f32s(&n(&format!("{s}.weight")))), ad, name };
            for (part, w) in l.mats(&m.s) {
                let t = format!("{}.{part}", l.name);
                let ad = m.adds(&t)?;
                let t = t + ".weight";
                if !exact {
                    pool.run(pool.n, &|th: &Th| th.each(w.rows / 32, |p| {
                        let mut v = [0f32; WIDE];
                        for r in p * 32..p * 32 + 32 { plain(&m.g, &t, r, &ad, &mut v[..w.cols]); unsafe { w.set_row(r, &v[..w.cols]); } }
                    }));
                }
            }
            m.l.push(l);
        }
        Ok(m)
    }
    /// What the add-ons add to a matrix of the file.
    fn adds(&self, module: &str) -> Result<Vec<Add>, String> {
        let t = self.g.tensor(&format!("{module}.weight"));
        let mut o = vec![];
        for l in &self.lora { l.adds(module, t.rows, t.cols, &mut o)?; }
        Ok(o)
    }
    /// A small matrix as f32, with its add-ons.
    pub fn full(&self, module: &str) -> Result<Vec<f32>, String> {
        let (n, ad) = (format!("{module}.weight"), self.adds(module)?);
        let t = self.g.tensor(&n);
        let mut o = vec![0f32; t.rows * t.cols];
        for (r, o) in o.chunks_exact_mut(t.cols).enumerate() { plain(&self.g, &n, r, &ad, o); }
        Ok(o)
    }
    /// The blocks' scales and gates for what the time is (after the model's own way there).
    pub fn mods(&self, t: &[f32]) -> Vec<Option<Mods>> {
        let d = self.s.d;
        let th = |v: &[f32]| v.iter().map(|x| x.tanh()).collect();
        self.l.iter().map(|l| l.ad.as_ref().map(|(w, b)| {
            let v = affine(w, b, t);
            Mods { sa: v[..d].to_vec(), ga: th(&v[d..2 * d]), sm: v[2 * d..3 * d].to_vec(), gm: th(&v[3 * d..]) }
        })).collect()
    }
    /// `exact` needs room for a whole matrix.
    pub fn ready(&self, k: &mut Work) { if self.exact && k.f.0.is_null() { k.f = P::new(self.s.pd * (3 * self.s.d).max(self.s.ff)); } }
    /// Saves the tokens for a check, where `dump` says.
    pub fn save(&self, th: &Th, k: &Work, name: String) {
        if let Some(d) = &self.dump {
            th.one(|| crate::npy::save(&Path::new(d).join(name + ".npy"), &[k.n, self.s.d], unsafe { std::slice::from_raw_parts(k.h.0, k.n * self.s.d) }).unwrap());
        }
    }

    /// y = x W' for the n rows of x, each `cols` long.
    #[allow(clippy::too_many_arguments)]
    fn product(&self, th: &Th, k: &Work, i: usize, name: &str, w: &W8, x: P<f32>, n: usize, y: P<f32>, packed: bool) {
        let (c, sg) = (w.cols, segs(w.cols));
        if self.exact {
            let t = format!("{}.{name}", self.l[i].name);
            let ad = self.adds(&t).unwrap();
            let t = t + ".weight";
            th.each(w.rows / 16, |p| for r in p * 16..p * 16 + 16 { plain(&self.g, &t, r, &ad, unsafe { std::slice::from_raw_parts_mut(k.f.at(r * c), c) }); });
            th.each(w.rows / 16, |p| unsafe { gemm(k.f.at(0), c, p * 16, p * 16 + 16, x.at(0), n, y.at(0), w.rows) });
            return;
        }
        if !packed {
            th.each(n.div_ceil(16), |g| unsafe {
                let t = k.tmp[th.id];
                let (q, q2) = (t.at(0) as *mut i8, t.at(16 * c) as *mut i8);
                let (mut s, mut s2) = ([0f32; 16 * WIDE / SEG], [0f32; 16 * WIDE / SEG]);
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

    /// Block i over the n tokens from `at` on, with the step's scales and gates if it has them.
    #[allow(clippy::too_many_arguments)]
    pub fn layer(&self, th: &Th, i: usize, k: &Work, m: Option<&Mods>, at: usize, n: usize, laps: P<f64>) {
        let l = &self.l[i];
        let Shape { d, pd, ff, nh, hw, near, eps, .. } = self.s;
        let h0 = P(k.h.at(at * d));
        // a normed token, with zeros up to the products' width
        let normed = |t: usize, w: &[f32], s: Option<&[f32]>, o: usize| unsafe {
            norm(h0.at(t * d), w, s, 1e-5, k.z.at(o * pd));
            std::slice::from_raw_parts_mut(k.z.at(o * pd + d), pd - d).fill(0.0);
        };
        let t = std::cell::Cell::new(Instant::now());
        let lap = |j: usize| if th.id == 0 { unsafe { *laps.at(j) += t.get().elapsed().as_secs_f64() }; t.set(Instant::now()); };
        let gs = n.div_ceil(32);
        // queries, keys and values: normed, turned, and packed by head as f16
        for n0 in (0..n).step_by(k.block) {
            let b = (n - n0).min(k.block);
            th.each(b, |t| normed(n0 + t, &l.norm[0], m.map(|m| &m.sa[..]), t));
            self.product(th, k, i, "attention.qkv", &l.qkv, k.z, b, k.y, false);
            lap(0);
            th.each(nh * b.div_ceil(32), |j| unsafe {
                let (h, g) = (j % nh, j / nh * 32);
                let f = k.tmp[th.id].at(0) as *mut f32;
                let t16 = f.add(32 * hw) as *mut u16;
                for (part, w, out) in [(0, &l.nq, k.qp), (1, &l.nk, k.kp)] {
                    for t in 0..32 {
                        let (o, at) = (f.add(t * hw), at + n0 + g + t);
                        if g + t >= b { std::slice::from_raw_parts_mut(o, hw).fill(0.0); continue; }
                        norm(k.y.at((g + t) * 3 * d + part * d + h * hw), w, None, eps, o);
                        let (cs, sn) = (&k.cos[at * hw / 2..][..hw / 2], &k.sin[at * hw / 2..][..hw / 2]);
                        let o = std::slice::from_raw_parts_mut(o, hw);
                        if near {
                            for (i, o) in o.chunks_exact_mut(2).enumerate() { let (x, y) = (o[0], o[1]); o[0] = x * cs[i] - y * sn[i]; o[1] = x * sn[i] + y * cs[i]; }
                            continue;
                        }
                        let (a, c) = o.split_at_mut(hw / 2);
                        for i in 0..hw / 2 { let (x, y) = (a[i], c[i]); a[i] = x * cs[i] - y * sn[i]; c[i] = x * sn[i] + y * cs[i]; }
                    }
                    for t in 0..32 { to_f16(t16.add(t * hw), f.add(t * hw), hw); }
                    pack(t16 as *const u32, hw / 2, hw / 2, out.at((h * gs + (n0 + g) / 32) * 16 * hw));
                }
                // values: 32 channels at a time, by pairs of tokens
                let zero = [0f32; 8];
                for t in (g..g + 32).step_by(2) { for c in (0..hw).step_by(8) {
                    let v = |t: usize| if t < b { k.y.at(t * 3 * d + 2 * d + h * hw + c) as *const f32 } else { zero.as_ptr() };
                    put2(v(t), v(t + 1), k.vp.at((h * hw + c / 32 * 32) * gs * 16), n0 + t, c % 32);
                } }
            });
            lap(1);
        }
        // `SIDE` queries x 32 at once, and the keys by parts that the caches hold with them: above 1024 px a head's keys,
        // values and scores are many times that. Each part has its own softmax; `add` joins two.
        let part = gs.div_ceil(gs.div_ceil(KEYS));
        th.each(nh * gs.div_ceil(SIDE), |j| unsafe {
            let (h, g0) = (j / gs.div_ceil(SIDE), j % gs.div_ceil(SIDE) * SIDE);
            let scale = 1.0 / (hw as f32).sqrt();
            let mut max = [[0f32; 32]; SIDE];
            let sum = k.tmp[th.id].at(0) as *mut f32;
            let (inv, y) = (sum.add(SIDE * 32), sum.add(SIDE * 32 + 32));
            let y1 = y.add(SIDE * 32 * hw);
            let s = y1.add(32 * hw);
            let w = s.add(part * 32 * 32) as *mut u32;
            let side = SIDE.min(gs - g0);
            for c0 in (0..gs).step_by(part) {
                let (gn, tn) = (part.min(gs - c0), (n - c0 * 32).min(part * 32));
                for i in 0..side {
                    let q = k.qp.at((h * gs + g0 + i) * 16 * hw);
                    for g in 0..gn { tile(q, k.kp.at((h * gs + c0 + g) * 16 * hw), hw / 2, s.add(g * 32 * 32), 32); }
                    let (yi, si) = (y.add(i * 32 * hw), std::slice::from_raw_parts_mut(sum.add(i * 32), 32));
                    let mut m = [f32::MIN; 32];
                    if part < gs { for t in 0..tn { let s = std::slice::from_raw_parts(s.add(t * 32), 32); for (m, s) in m.iter_mut().zip(s) { *m = if *s > *m { *s } else { *m }; } } }
                    softmax(s, tn, scale, inv, w);
                    let o = if c0 == 0 { yi } else { y1 };
                    for c in (0..hw).step_by(32) { tile(k.vp.at((h * hw + c) * gs * 16 + c0 * 512), w, tn.div_ceil(2), o.add(c), hw); }
                    let inv = std::slice::from_raw_parts(inv, 32);
                    if c0 == 0 { si.copy_from_slice(inv); max[i] = m; } else { add(yi, si, &mut max[i], y1, inv, &m, scale, hw); }
                }
            }
            for i in 0..side { for t in 0..32.min(n - (g0 + i) * 32) {
                let (a, o) = (*sum.add(i * 32 + t), k.a.at(((g0 + i) * 32 + t) * pd + h * hw));
                for c in 0..hw { *o.add(c) = *y.add((i * 32 + t) * hw + c) * a; }
            } }
        });
        lap(2);
        for n0 in (0..n).step_by(k.block) {
            let b = (n - n0).min(k.block);
            self.product(th, k, i, self.s.out, &l.o, P(k.a.at(n0 * pd)), b, k.z, false);
            th.each(b, |t| add_norm(h0.at((n0 + t) * d), k.z.at(t * d), &l.norm[1], m.map(|m| &m.ga[..])));
        }
        lap(3);
        for n0 in (0..n).step_by(k.block) {
            let b = (n - n0).min(k.block);
            th.each(b, |t| normed(n0 + t, &l.norm[2], m.map(|m| &m.sm[..]), t));
            self.product(th, k, i, "feed_forward.w1", &l.w1, k.z, b, k.y, false);
            self.product(th, k, i, "feed_forward.w3", &l.w3, k.z, b, k.y2, true);
            th.each(b, |t| unsafe { silu_mul(k.y.at(t * ff), k.y2.at(t * ff), ff) });
            lap(4);
            self.product(th, k, i, "feed_forward.w2", &l.w2, k.y, b, k.z, false);
            th.each(b, |t| add_norm(h0.at((n0 + t) * d), k.z.at(t * d), &l.norm[3], m.map(|m| &m.gm[..])));
            lap(5);
        }
    }
}
impl Layer {
    fn mats(&self, s: &Shape) -> [(&'static str, &W8); 5] {
        [("attention.qkv", &self.qkv), (s.out, &self.o), ("feed_forward.w1", &self.w1), ("feed_forward.w2", &self.w2), ("feed_forward.w3", &self.w3)]
    }
}
