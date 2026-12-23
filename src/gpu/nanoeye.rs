//! Pictures for Mistral 5 Nano: its vision tower (Pixtral's) on the first computer's card. 30 blocks of plain attention over all
//! patches of 14 x 14, then a merger that makes one row of 2 x 2 patches; a row of its own ends each line but the last.
//! The weights stay in the file and go to the card block by block, in memory that is only lent (see `Pair::see`).
use super::b32;
use super::card::{Room, exact, open as card, put};
use crate::gguf::Gguf;
use crate::gpu::cuda::{Cu, Event};
use crate::image::Pixmap;
use crate::load::P;
use std::path::Path;

/// channels, feed-forward width, heads and their width, blocks, patch side, the language model's width
const N: usize = 2048;
const FF: usize = 6144;
const NH: usize = 16;
const HW: usize = N / NH;
const NB: usize = 30;
const PS: usize = 14;
const D: usize = super::D;
/// pixels a token covers, each way; a picture's longest side; the most tokens it can have so
pub const CELL: usize = 2 * PS;
const LONGEST: usize = 1540;
pub const MOST: usize = (LONGEST / CELL) * (LONGEST / CELL);
/// patches whose scores, or whose middle of the feed-forward, are there at once
const PART: usize = 1024;
/// a block's weights on the card: the attention's four matrices, the feed-forward's three (int8, and an f16 for 32), and vectors
const WA: usize = 4 * N * N / 32 * 34 + (1 << 16);
const WF: usize = 3 * N * FF / 32 * 34 + (1 << 16);

/// The size a picture is read at, as Mistral's own preprocessor has it: at most LONGEST a side, whole cells (rounded up), and
/// no more than `most` of these.
pub fn fit(w: usize, h: usize, most: usize) -> (usize, usize) {
    let r = w.max(h) as f64 / LONGEST as f64;
    let side = |x: usize| if r > 1.0 { ((x as f64 / r).round_ties_even() as usize).max(1) } else { x };
    let (w, h) = (side(w), side(h));
    let (a, b) = (w.div_ceil(CELL), h.div_ceil(CELL));
    let (a, b) = if a * b > most {
        let s = (most as f64 * (CELL * CELL) as f64 / (w * h) as f64).sqrt() / CELL as f64;
        // (no side grows: of a very narrow picture the short one is a whole cell already)
        let (x, y) = (((w as f64 * s) as usize).clamp(1, a), ((h as f64 * s) as usize).clamp(1, b));
        (x.min(most / y).max(1), y.min(most / x).max(1))
    } else { (a, b) };
    (a * CELL, b * CELL)
}
/// How many rows a picture read at this size becomes.
pub fn rows((w, h): (usize, usize)) -> usize { (w / CELL + 1) * (h / CELL) - 1 }

pub struct Eye { g: Gguf, stage: P<u8>, ev: [Event; 2], mean: [f32; 3], std: [f32; 3] }
impl Eye {
    pub fn open(p: &Path) -> Result<Eye, String> {
        let g = Gguf::open(p);
        // this tower only: every size is fixed above
        let is = |k: &str, v: usize| g.int(&format!("clip.vision.{k}")) == Some(v as i64);
        if !(is("embedding_length", N) && is("block_count", NB) && is("feed_forward_length", FF) && is("projection_dim", D) && is("patch_size", PS) && is("attention.head_count", NH) && is("spatial_merge_size", 2)) {
            return Err(format!("{} is not this model's vision file", p.display()));
        }
        if g.tensor("v.blk.0.attn_q.weight").ty != b32::Q8 { return Err(format!("{}: only the Q8_0 vision file is supported", p.display())); }
        let cu = card().ok_or("this needs an NVIDIA card")?;
        cu.here();
        // (Pixtral's, which are CLIP's)
        let (mean, std) = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.261_302_6, 0.275_777_1]);
        Ok(Eye { stage: P(cu.host(2 * N * FF / 32 * 34)), ev: [cu.event(), cu.event()], g, mean, std })
    }
    /// The card's memory that a picture read at this size needs.
    pub fn room((w, h): (usize, usize)) -> usize {
        let n = w / PS * (h / PS);
        // (patches; normed; queries, keys and values; the attention's rows; then a block's weights and its parts)
        n * (N * 4 + N * 4 + 3 * N * 4 + N * 4) + (WA + WF + PART * (4 * n).max(2 * FF * 4)).max(4 * N * N * 4 + n * 3 * PS * PS * 4) + (1 << 20)
    }
    /// The rows of a picture read at a size of whole cells, with the card's memory from `at` on.
    pub fn see(&self, cu: &'static Cu, at: u64, p: &Pixmap, (w, h): (usize, usize)) -> Vec<f32> {
        assert!(w % CELL == 0 && h % CELL == 0 && w * h > 0);
        let px = p.cubic(w, h);
        let (g, pw, n) = (&self.g, w / PS, w / PS * (h / PS));
        let name = |l: usize, s: &str| format!("v.blk.{l}.{s}.weight");
        let ro = Room::over(cu, at, Eye::room((w, h)));
        // (the file is read ahead, three blocks at a time)
        let ahead = |l: usize| if l < NB { for s in ["attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"] { crate::sys::ahead(g.data(g.tensor(&name(l, s)))); } };
        (0..3).for_each(ahead);
        let (x, y, big, out) = (ro.alloc(n * N * 4), ro.alloc(n * N * 4), ro.alloc(n * 3 * N * 4), ro.alloc(n * N * 4));
        let wa = ro.at.get();
        let (wf, some) = (wa + WA as u64, wa + (WA + WF) as u64);
        let gemm = |k: &str, w: u64, x: u64, y: u64, [rows, cols, n]: [usize; 3], [ws, xs, ys]: [usize; 3]| {
            cu.go(k, rows.div_ceil(64), n.div_ceil(128), 256, &[w, x, y, rows as u64, cols as u64, n as u64, ws as u64, xs as u64, ys as u64]);
        };
        // the patches' samples: x fastest, then y, then the colour
        const C: usize = 3 * PS * PS;
        let mut v = vec![0f32; n * C];
        for (t, v) in v.chunks_exact_mut(C).enumerate() {
            let (a, b) = (t % pw * PS, t / pw * PS);
            for (i, v) in v.iter_mut().enumerate() {
                let (c, j, k) = (i / (PS * PS), i / PS % PS, i % PS);
                *v = (px[((b + j) * w + a + k) * 3 + c] / 255.0 - self.mean[c]) / self.std[c];
            }
        }
        let (e, s) = (ro.put(&g.f32s("v.patch_embd.weight")), ro.put(&v));
        gemm("escore", e, s, big, [N, C, n], [C, C, N]);
        let e = ro.put(&g.f32s("v.pre_ln.weight"));
        cu.go("enorm", n, 1, 64, &[big, e, x]);
        cu.mark(self.ev[0]);
        cu.mark(self.ev[1]);
        let [ea, ef] = self.ev;
        for l in 0..NB {
            // (the weights of one half go to the card while it works on the other)
            ahead(l + 3);
            cu.wait(ea);
            if l == 0 { cu.sync(); }
            ro.at.set(wa);
            let v = ro.put(&g.f32s(&name(l, "ln1")));
            let qkv = put(&ro, g, &["attn_q", "attn_k", "attn_v"].map(|s| (name(l, s), 0, usize::MAX)), (0, usize::MAX), self.stage);
            let o = put(&ro, g, &[(name(l, "attn_out"), 0, usize::MAX)], (0, usize::MAX), self.stage);
            assert!(ro.at.get() <= wf);
            cu.go("enorm", n, 1, 64, &[x, v, y]);
            exact(cu, &qkv, y, N, big, 3 * N, n);
            cu.go("eturn", n, 1, 128, &[big, pw as u64]);
            for h in 0..NH { for t in (0..n).step_by(PART) {
                let (m, at) = ((n - t).min(PART), |k: usize, t: usize| big + ((t * 3 * N + k * N + h * HW) * 4) as u64);
                gemm("escore", at(1, 0), at(0, t), some, [n, HW, m], [3 * N, 3 * N, n]);
                cu.go("esoft", m, 1, 256, &[some, n as u64]);
                gemm("eval", at(2, 0), some, out + ((t * N + h * HW) * 4) as u64, [HW, n, m], [3 * N, n, N]);
            } }
            exact(cu, &o, out, N, y, N, n);
            cu.go("eadd", n, 1, 128, &[x, y]);
            cu.mark(ea);
            cu.wait(ef);
            ro.at.set(wf);
            let v = ro.put(&g.f32s(&name(l, "ln2")));
            let up = put(&ro, g, &["ffn_gate", "ffn_up"].map(|s| (name(l, s), 0, usize::MAX)), (0, usize::MAX), self.stage);
            let down = put(&ro, g, &[(name(l, "ffn_down"), 0, usize::MAX)], (0, usize::MAX), self.stage);
            assert!(ro.at.get() <= some);
            cu.go("enorm", n, 1, 64, &[x, v, y]);
            for t in (0..n).step_by(PART) {
                let m = (n - t).min(PART);
                exact(cu, &up, y + (t * N * 4) as u64, N, some, 2 * FF, m);
                cu.go("eswi", m, 1, 256, &[some, FF as u64]);
                exact(cu, &down, some, 2 * FF, out, N, m);
                cu.go("eadd", m, 1, 128, &[x + (t * N * 4) as u64, out]);
            }
            cu.mark(ef);
        }
        cu.sync();
        // the merger: a cell's four patches are one row
        let m = n / 4;
        ro.at.set(wa);
        let (v, e) = (ro.put(&g.f32s("mm.input_norm.weight")), ro.put(&g.f32s("mm.patch_merger.weight")));
        cu.go("enorm", n, 1, 64, &[x, v, out]);
        cu.go("emerge", m, 1, 256, &[out, big, pw as u64]);
        gemm("escore", e, big, out, [N, 4 * N, m], [4 * N, 4 * N, N]);
        cu.sync();
        ro.at.set(wa);
        let [a, b] = ["mm.1.weight", "mm.2.weight"].map(|s| put(&ro, g, &[(s.into(), 0, usize::MAX)], (0, usize::MAX), self.stage));
        exact(cu, &a, out, N, big, D, m);
        cu.go("egelu", m, 1, 256, &[big, D as u64]);
        exact(cu, &b, big, D, y, D, m);
        cu.sync();
        let mut v = vec![0f32; m * D];
        cu.down(&mut v, y);
        let end = g.f32s("v.token_embd.img_break");
        let mut o = Vec::with_capacity(rows((w, h)) * D);
        for (i, r) in v.chunks_exact(pw / 2 * D).enumerate() { if i > 0 { o.extend(&end); } o.extend(r); }
        o
    }
}

/// a16 nano-see <mmproj.gguf> image=<file> [out=<f32 file>] [most=1024]: the tower alone, on a card with nothing else.
pub fn alone(path: &str, image: &str, out: Option<&str>, most: usize) {
    let e = Eye::open(Path::new(path)).unwrap_or_else(|e| panic!("{e}"));
    let p = crate::image::decode(&std::fs::read(image).unwrap()).unwrap();
    let (to, cu) = (fit(p.w, p.h, most), card().unwrap());
    println!("{} x {} read at {} x {}: {} rows, {} MB of the card", p.w, p.h, to.0, to.1, rows(to), Eye::room(to) >> 20);
    let at = cu.alloc(Eye::room(to));
    for _ in 0..2 {
        let t = std::time::Instant::now();
        let v = e.see(cu, at, &p, to);
        println!("{:.2} s", t.elapsed().as_secs_f64());
        cu.tell();
        if let Some(o) = out { std::fs::write(o, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes_are_whole_and_within_the_limits() {
        for w in (1..6000).step_by(37) { for h in [1, 5, 27, 29, 480, 777, 1540, 4000, 60000] { for most in [64, 1024, MOST] {
            let (a, b) = fit(w, h, most);
            assert!(a % CELL == 0 && b % CELL == 0 && a > 0 && b > 0 && a * b / CELL / CELL <= most && a.max(b) <= LONGEST, "{w} {h} {most}: {a} {b}");
        } } }
        assert_eq!(fit(560, 420, 1024), (560, 420));
        assert_eq!(fit(561, 1, 1024), (588, 28));
        assert_eq!(fit(3080, 1540, MOST), (1540, 784));
    }
}
