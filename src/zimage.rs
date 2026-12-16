//! Z-Image-Turbo's image transformer (asked for on 2026-12-16): 30 blocks (`dit.rs`) over the prompt's tokens and then the
//! picture's, after two blocks for the prompt alone (without time, so once a picture) and two for the picture alone. Both
//! parts are filled up to 32 tokens with the model's own padding.
use crate::dit::*;
use crate::gguf::Gguf;
use crate::kern::{dot, gemm};
use crate::load::P;
use crate::lora::Lora;
use crate::pool::{Pool, Th};

const D: usize = 3840;
const HW: usize = 128;
const COND: usize = 2560;
pub const CH: usize = 16;
/// a token is 2 x 2 of the latent's cells
const TOK: usize = 4 * CH;
/// the blocks for the prompt, and for the picture, alone
const REFINE: usize = 2;
const SHAPE: Shape = Shape { d: D, pd: 4096, ff: 10240, nh: D / HW, hw: HW, near: true, eps: 1e-6,
    out: "attention.out", nq: "attention.q_norm.weight", nk: "attention.k_norm.weight", ad: "adaLN_modulation.0" };

/// A matrix and what it adds.
type Lin = (Vec<f32>, Vec<f32>);
pub struct Model { pub b: Dit, cap: Lin, x: Lin, t0: Lin, t2: Lin, last_ad: Lin, last: Lin }

fn whole(n: usize) -> usize { n.div_ceil(32) * 32 }
/// Where the tokens are: the prompt's one after the other, the picture's on a grid after them, its padding at 0.
fn angles(text: usize, gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut c, mut s) = (vec![], vec![]);
    let mut one = |p: [usize; 3]| for (p, n) in p.into_iter().zip([32, 48, 48]) { for i in 0..n / 2 {
        let a = p as f32 * (1.0 / 256f64.powf(2.0 * i as f64 / n as f64)) as f32;
        c.push(a.cos());
        s.push(a.sin());
    } };
    for i in 0..text { one([i + 1, 0, 0]); }
    for y in 0..gh { for x in 0..gw { one([text + 1, y, x]); } }
    for _ in gh * gw..whole(gh * gw) { one([0; 3]); }
    (c, s)
}

impl Model {
    pub fn open(g: Gguf, lora: Vec<Lora>, exact: bool, two: bool, pool: &Pool) -> Result<Model, String> {
        let nl = (0..).take_while(|i| g.t.contains_key(&format!("layers.{i}.attention.qkv.weight"))).count();
        let names = ["context_refiner", "noise_refiner"].iter().flat_map(|n| (0..REFINE).map(move |i| format!("{n}.{i}"))).chain((0..nl).map(|i| format!("layers.{i}"))).collect();
        let b = Dit::open(g, SHAPE, names, lora, exact, two, pool)?;
        let lin = |n: &str| Ok::<_, String>((b.full(n)?, b.g.f32s(&format!("{n}.bias"))));
        Ok(Model { cap: lin("cap_embedder.1")?, x: lin("x_embedder")?, t0: lin("t_embedder.mlp.0")?, t2: lin("t_embedder.mlp.2")?,
            last_ad: lin("final_layer.adaLN_modulation.1")?, last: lin("final_layer.linear")?, b })
    }

    /// The prompt's features as tokens, the same for every step, and working memory for a picture of gh x gw tokens.
    pub fn prompt(&self, pool: &Pool, c: &[f32], gh: usize, gw: usize) -> (Vec<f32>, Work) {
        let (n, nt) = (c.len() / COND, whole(c.len() / COND));
        let mut k = Work::new(&SHAPE, nt + whole(gh * gw), angles(nt, gh, gw), pool.n);
        self.b.ready(&mut k);
        let (nw, pad) = (self.b.g.f32s("cap_embedder.0.weight"), self.b.g.f32s("cap_pad_token"));
        let mut x = vec![0f32; n * COND];
        for (x, c) in x.chunks_exact_mut(COND).zip(c.chunks_exact(COND)) { norm(c.as_ptr(), &nw, None, 1e-5, x.as_mut_ptr()); }
        let mut laps = Laps::default();
        let (k1, l) = (&k, P(laps.0.as_mut_ptr()));
        pool.run(pool.n, &|th: &Th| {
            th.each(D / 16, |r| unsafe { gemm(self.cap.0.as_ptr(), COND, r * 16, r * 16 + 16, x.as_ptr(), n, k1.h.at(0), D) });
            th.each(nt, |t| {
                let h = unsafe { std::slice::from_raw_parts_mut(k1.h.at(t * D), D) };
                if t < n { for (h, b) in h.iter_mut().zip(&self.cap.1) { *h += b; } } else { h.copy_from_slice(&pad); }
            });
            for i in 0..REFINE { self.b.layer(th, i, k1, None, 0, nt, l); }
        });
        (unsafe { std::slice::from_raw_parts(k.h.0, nt * D) }.to_vec(), k)
    }

    /// The velocity at `sigma` for the picture x ([16][2 gh][2 gw]), as the sampler wants it.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self, pool: &Pool, k: &mut Work, text: &[f32], x: &[f32], gh: usize, gw: usize, sigma: f32, laps: &mut Laps) -> Vec<f32> {
        let (ng, nt, np) = (gh * gw, text.len() / D, whole(gh * gw));
        // time
        let t = 1000.0 - sigma * 1000.0;
        let ph = |i: usize| (-(10000f32.ln()) * i as f32 / 128.0).exp() * t;
        let e: Vec<f32> = (0..256).map(|i| if i < 128 { ph(i).cos() } else { ph(i - 128).sin() }).collect();
        let e: Vec<f32> = affine(&self.t0.0, &self.t0.1, &e).into_iter().map(silu).collect();
        let t = affine(&self.t2.0, &self.t2.1, &e);
        let mods = self.b.mods(&t);
        let s = affine(&self.last_ad.0, &self.last_ad.1, &t.iter().map(|&x| silu(x)).collect::<Vec<_>>());
        let pad = self.b.g.f32s("x_pad_token");
        // a token's channel [py][px][c] is the picture's c at (2 y + py, 2 x + px)
        let at = |p: usize, i: usize| (i % CH * 2 * gh + 2 * (p / gw) + i / CH / 2) * 2 * gw + 2 * (p % gw) + i / CH % 2;
        let mut o = vec![0f32; TOK * ng];
        let (k, l, op) = (&*k, P(laps.0.as_mut_ptr()), P(o.as_mut_ptr()));
        pool.run(pool.n, &|th: &Th| {
            th.one(|| unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), k.h.0, text.len()) });
            th.each(np, |p| {
                let h = unsafe { std::slice::from_raw_parts_mut(k.h.at((nt + p) * D), D) };
                if p >= ng { return h.copy_from_slice(&pad); }
                let v: [f32; TOK] = std::array::from_fn(|i| x[at(p, i)]);
                for (i, h) in h.iter_mut().enumerate() { *h = unsafe { dot(self.x.0.as_ptr().add(i * TOK), v.as_ptr(), TOK) } + self.x.1[i]; }
            });
            self.b.save(th, k, "in".into());
            for (i, m) in mods.iter().enumerate().skip(REFINE) {
                let (at, n) = if i < 2 * REFINE { (nt, np) } else { (0, nt + np) };
                self.b.layer(th, i, k, m.as_ref(), at, n, l);
                self.b.save(th, k, (i - REFINE).to_string());
            }
            // out
            th.each(ng, |p| {
                let h = unsafe { std::slice::from_raw_parts(k.h.at((nt + p) * D), D) };
                let mean = h.iter().sum::<f32>() / D as f32;
                let r = 1.0 / (h.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / D as f32 + 1e-6).sqrt();
                let h: Vec<f32> = h.iter().zip(&s).map(|(x, s)| (x - mean) * r * (1.0 + s)).collect();
                for (i, v) in affine(&self.last.0, &self.last.1, &h).into_iter().enumerate() { unsafe { *op.at(at(p, i)) = -v; } }
            });
        });
        o
    }
}
