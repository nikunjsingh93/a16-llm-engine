//! Ideogram 4.6 dev's image transformer (asked for on 2026-12-14): 34 equal blocks (`dit.rs`) over one row of tokens, the
//! prompt's and then the picture's.
use crate::dit::*;
use crate::gguf::Gguf;
use crate::kern::{dot, gemm};
use crate::load::P;
use crate::lora::Lora;
use crate::pool::{Pool, Th};

pub const D: usize = 4608;
const HW: usize = 256;
const COND: usize = 53248;
const LLM: usize = 13;
pub const CH: usize = 128;

pub struct Model { pub b: Dit }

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

/// Working memory for `text` tokens, a reference grid of `rh` x `rw` among them at their end (or 0 x 0), then the picture's.
pub fn work(text: usize, rh: usize, rw: usize, gh: usize, gw: usize, nt: usize) -> Work {
    Work::new(&SHAPE, text + gh * gw, angles(text - rh * rw, rh, rw, gh, gw), nt)
}
const SHAPE: Shape = Shape { d: D, pd: D, ff: 12288, nh: D / HW, hw: HW, near: false, eps: 1e-5,
    out: "attention.o", nq: "attention.norm_q.weight", nk: "attention.norm_k.weight", ad: "adaln_modulation" };

impl Model {
    pub fn open(g: Gguf, lora: Vec<Lora>, exact: bool, two: bool, pool: &Pool) -> Result<Model, String> {
        let nl = (0..).take_while(|i| g.t.contains_key(&format!("layers.{i}.attention.qkv.weight"))).count();
        Ok(Model { b: Dit::open(g, SHAPE, (0..nl).map(|i| format!("layers.{i}")).collect(), lora, exact, two, pool)? })
    }

    /// The prompt's features as tokens (the same for every step), then what every picture token gets added.
    pub fn prompt(&self, pool: &Pool, c: &[f32]) -> Vec<f32> {
        let n = c.len() / COND;
        let (w, b, nw) = (self.b.g.f32s("llm_cond_proj.weight"), self.b.g.f32s("llm_cond_proj.bias"), self.b.g.f32s("llm_cond_norm.weight"));
        let (ind, rf) = (self.b.g.f32s("embed_image_indicator.weight"), self.b.g.f32s("reference_latent_indicator.weight"));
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
        let (pw, pb) = (self.b.g.f32s("ref_latent_proj.weight"), self.b.g.f32s("ref_latent_proj.bias"));
        let (ind, rf) = (self.b.g.f32s("embed_image_indicator.weight"), self.b.g.f32s("reference_latent_indicator.weight"));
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

    /// The velocity at time 1 - sigma for the picture x ([128][h][w]), as the sampler wants it.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self, pool: &Pool, k: &mut Work, text: &[f32], x: &[f32], gh: usize, gw: usize, sigma: f32, laps: &mut Laps) -> Vec<f32> {
        self.b.ready(k);
        let g = |n: &str| self.b.g.f32s(n);
        let (ng, nt) = (gh * gw, text.len() / D);
        // time
        let t = 1.0 - sigma;
        let half = D / 2;
        let ph = |i: usize| (-(10000f32.ln()) / (half - 1) as f32 * i as f32).exp() * t * 10000.0;
        let e: Vec<f32> = (0..D).map(|i| if i < half { ph(i).sin() } else { ph(i - half).cos() }).collect();
        let e: Vec<f32> = affine(&g("t_embedding.mlp_in.weight"), &g("t_embedding.mlp_in.bias"), &e).into_iter().map(silu).collect();
        let e = affine(&g("t_embedding.mlp_out.weight"), &g("t_embedding.mlp_out.bias"), &e);
        let ad: Vec<f32> = affine(&g("adaln_proj.weight"), &g("adaln_proj.bias"), &e).into_iter().map(silu).collect();
        let mods = self.b.mods(&ad);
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
            self.b.save(th, k, "in".into());
            for (i, m) in mods.iter().enumerate() { self.b.layer(th, i, k, m.as_ref(), 0, nt + ng, l); self.b.save(th, k, i.to_string()); }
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
