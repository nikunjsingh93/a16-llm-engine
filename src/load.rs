//! Qwen4-35B-A3B's weights, read from the GGUF into this engine's layout.
use crate::gguf::{self, Gguf};
use crate::kern::*;
use crate::sys;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::*};

pub const L: usize = 40;
pub const D: usize = 2048;
pub const D4: usize = 4 * D;
pub const VOCAB: usize = 248320;
pub const NE: usize = 256;

#[derive(Debug)]
pub struct P<T>(pub *mut T);
impl<T> Clone for P<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for P<T> {}
unsafe impl<T> Sync for P<T> {}
unsafe impl<T> Send for P<T> {}
impl<T> P<T> {
    pub fn new(n: usize) -> P<T> {
        P(sys::alloc(n))
    }
    /// Memory that a graphics chip beside the processor works on too, if there is one.
    pub fn shared(n: usize) -> P<T> {
        #[cfg(gpu)]
        if let Some(v) = crate::radeon::vk::vk() {
            return P(v.alloc(n));
        }
        P::new(n)
    }
    #[inline(always)]
    pub fn at(&self, i: usize) -> *mut T {
        self.0.wrapping_add(i)
    }
    /// # Safety
    /// The caller is the only writer of this range while it is used.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn sl(&self, i: usize, n: usize) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(i), n) }
    }
}

pub struct Mixer {
    pub norm: Vec<f32>,
    pub down: W8,
    pub up: W8,
}
pub struct Rec {
    pub qkvz: W8,
    pub out: W8,
    pub conv: Vec<f32>,
    pub dt: Vec<f32>,
    pub a: Vec<f32>,
    pub norm: Vec<f32>,
}
pub struct Att {
    pub qkv: W8,
    pub out: W8,
    pub qn: Vec<f32>,
    pub kn: Vec<f32>,
    pub iqn: Vec<f32>,
    pub ikn: Vec<f32>,
}
#[cfg_attr(not(gpu), allow(dead_code))]
pub enum Ex {
    K { gu: Kq, down: Kq },
    W { gu: Vec<W8>, down: Vec<W8> },
    /// int8 ones, as the records of gpu/cache.rs
    R(&'static Tab),
}
impl Ex {
    /// Gives their memory back.
    #[cfg_attr(not(gpu), allow(dead_code))]
    pub fn free(self) {
        match self {
            Ex::K { gu, down } => [gu, down].iter().for_each(|w| sys::free(w.p, w.stride * NE)),
            Ex::W { gu, down } => gu.iter().chain(&down).for_each(|w| sys::free(w.p, w.padded() * w.cols)),
            Ex::R(_) => {}
        }
    }
}
pub struct Moe {
    pub router: Vec<f32>,
    pub sgate: Vec<f32>,
    pub sgu: W8,
    pub sdown: W8,
    pub ex: Ex,
}
pub enum Tok {
    R(Rec),
    A(Att),
}
pub struct Layer {
    pub m1: Mixer,
    pub m2: Mixer,
    pub tok: Tok,
    pub moe: Moe,
}
pub struct Ngram {
    pub mult: Vec<u64>,
    pub off: Vec<u64>,
    pub voc: Vec<u64>,
    pub eos: i64,
    pub key: W8,
    pub val: W8,
    pub nk: Vec<f32>,
    pub nq: Vec<f32>,
    pub nc: Vec<f32>,
    pub conv: Vec<f32>,
    pub part: usize,
    pub at: usize,
}
/// The draft block (layer 40) and what joins it to the model.
pub struct Mtp {
    pub eh: W8,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub head: Mixer,
    pub ly: Layer,
}
pub struct Model {
    pub g: Gguf,
    pub layers: Vec<Layer>,
    pub head: Mixer,
    pub out: W8,
    pub embd: P<u8>,
    pub ng: Ngram,
    pub freq: [f32; 32],
    pub mtp: Mtp,
}

pub fn each_par(n: usize, f: impl Fn(usize) + Sync) {
    #[allow(unused_mut)]
    let mut most = crate::pool::all();
    // (a laptop with a graphics card gets too hot with all)
    #[cfg(gpu)]
    if crate::gpu::cuda::cu().is_some() {
        most = most.min(3);
    }
    let i = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..most.min(n) {
            s.spawn(|| {
                loop {
                    let k = i.fetch_add(1, Relaxed);
                    if k >= n {
                        break;
                    }
                    f(k);
                }
            });
        }
    });
}
/// Several tensors with the same columns as one matrix, their rows one after another.
fn dense(g: &Gguf, names: &[String]) -> W8 {
    let ts: Vec<_> = names.iter().map(|n| g.tensor(n)).collect();
    let cols = ts[0].cols;
    let mut w = W8::new(ts.iter().map(|t| t.rows).sum(), cols);
    let mut r0 = 0;
    for t in ts {
        assert_eq!(t.cols, cols);
        let d = g.data(t);
        let (bl, bb) = gguf::block(t.ty);
        let rb = cols / bl * bb;
        each_par(t.rows.div_ceil(64), |c| {
            let mut o = vec![0f32; cols];
            for r in c * 64..(c * 64 + 64).min(t.rows) {
                let s = &d[r * rb..][..rb];
                if t.ty == 30 {
                    for (o, c) in o.iter_mut().zip(s.chunks_exact(2)) {
                        *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                    }
                } else {
                    gguf::row(t.ty, s, &mut o);
                }
                unsafe { w.set_row(r0 + r, &o) };
            }
        });
        g.done(t);
        r0 += t.rows;
    }
    crate::model::card::lift(&mut w);
    #[cfg(gpu)]
    crate::radeon::vk::finish(&w);
    w
}
fn experts(g: &Gguf, l: usize) -> Ex {
    let t = |p: &str| g.tensor(&format!("blk.{l}.ffn_{p}_exps.weight"));
    let (ga, up, dn) = (t("gate"), t("up"), t("down"));
    if ga.ty == 8 {
        let mk = |v: &[&gguf::T]| {
            (0..NE)
                .map(|e| {
                    let (cols, rows) = (v[0].cols, v[0].rows);
                    let w = W8::new(rows * v.len(), cols);
                    let mut o = vec![0f32; cols];
                    let rb = cols / 32 * 34;
                    for (i, t) in v.iter().enumerate() {
                        for r in 0..rows {
                            gguf::row(8, &g.data(t)[(e * rows + r) * rb..][..rb], &mut o);
                            unsafe { w.set_row(i * rows + r, &o) };
                        }
                    }
                    w
                })
                .collect::<Vec<_>>()
        };
        return Ex::W { gu: mk(&[ga, up]), down: mk(&[dn]) };
    }
    let mk = |v: &[&gguf::T]| {
        let (cols, rows, ty) = (v[0].cols, v[0].rows, v[0].ty);
        let bits = match ty {
            12 => 4,
            13 => 5,
            14 => 6,
            _ => panic!("expert type {ty}"),
        };
        let w = Kq::new(bits, rows * v.len(), cols, NE);
        let rb = cols / 256 * gguf::block(ty).1;
        for (i, t) in v.iter().enumerate() {
            assert_eq!(t.ty, ty);
            let d = g.data(t);
            each_par(NE, |e| {
                let (mut q, mut st, mut of) = (vec![0u8; 16 * cols], vec![0f32; cols], vec![0f32; cols]);
                let k = cols / 16;
                for p in 0..rows / 16 {
                    for r in 0..16 {
                        let s = &d[(e * rows + p * 16 + r) * rb..][..rb];
                        gguf::krow(ty, s, &mut q[r * cols..][..cols], &mut st[r * k..][..k], &mut of[r * k..][..k]);
                    }
                    unsafe { w.set_panel(e, i * rows + p * 16, &q, &st, &of) };
                }
            });
            g.done(t);
        }
        #[cfg(gpu)]
        crate::radeon::vk::finish_experts(&w);
        w
    };
    Ex::K { gu: mk(&[ga, up]), down: mk(&[dn]) }
}
/// With a graphics card, the experts come from their own file; without one those of some layers do, where `ram` says that not all
/// may be in memory. (A graphics chip beside the processor keeps its layers' whole, and the draft block's are few.)
#[cfg(gpu)]
fn far_or(l: usize, ex: impl Fn() -> Ex) -> Ex {
    let near = || {
        let z = crate::gpu::cache::parts(l);
        l == L || !crate::some_far() || crate::radeon::vk::fits(&[NE * (z[0] + z[1]), NE * (z[2] + z[3])])
    };
    if crate::gpu::cuda::cu().is_none() && near() { ex() } else { crate::model::card::far_experts(l) }
}
#[cfg(not(gpu))]
fn far_or(_: usize, ex: impl Fn() -> Ex) -> Ex {
    ex()
}
fn mixer(g: &Gguf, n: &str, d: &str, u: &str) -> Mixer {
    Mixer { norm: g.f32s(n), down: dense(g, &[d.into()]), up: dense(g, &[u.into()]) }
}
/// [channel][tap] to [tap][channel]
fn taps(v: Vec<f32>) -> Vec<f32> {
    let n = v.len() / 4;
    let mut o = vec![0.0; v.len()];
    for c in 0..n {
        for k in 0..4 {
            o[k * n + c] = v[c * 4 + k];
        }
    }
    o
}
fn layer(g: &Gguf, l: usize) -> Layer {
    let n = |s: &str| format!("blk.{l}.{s}");
    let m = |p: &str| {
        mixer(
            g,
            &n(&format!("hc_{p}_norm.weight")),
            &n(&format!("hc_{p}_down_inject.weight")),
            &n(&format!("hc_{p}_up.weight")),
        )
    };
    let tok = if g.t.contains_key(&n("ssm_a")) {
        Tok::R(Rec {
            qkvz: dense(g, &[n("attn_qkv_gate.weight"), n("ssm_beta_alpha.weight")]),
            out: dense(g, &[n("ssm_out.weight")]),
            conv: taps(g.f32s(&n("ssm_conv1d.weight"))),
            dt: g.f32s(&n("ssm_dt.bias")),
            a: g.f32s(&n("ssm_a")),
            norm: g.f32s(&n("ssm_norm.weight")),
        })
    } else {
        let q = ["attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.k_proj.weight", "indexer.q_proj.weight"];
        Tok::A(Att {
            qkv: dense(g, &q.map(n)),
            out: dense(g, &[n("attn_output.weight")]),
            qn: g.f32s(&n("attn_q_norm.weight")),
            kn: g.f32s(&n("attn_k_norm.weight")),
            iqn: g.f32s(&n("indexer.q_norm.weight")),
            ikn: g.f32s(&n("indexer.k_norm.weight")),
        })
    };
    let moe = Moe {
        router: g.f32s(&n("ffn_gate_inp.weight")),
        sgate: g.f32s(&n("ffn_gate_inp_shexp.weight")),
        sgu: dense(g, &[n("ffn_gate_shexp.weight"), n("ffn_up_shexp.weight")]),
        sdown: dense(g, &[n("ffn_down_shexp.weight")]),
        ex: far_or(l, || experts(g, l)),
    };
    Layer { m1: m("attn"), m2: m("ffn"), tok, moe }
}
impl Model {
    pub fn load(path: &Path) -> Model {
        let mut g = Gguf::open(path);
        let is = |k: &str, v: usize| g.int(&format!("qwen4exp.{k}")) == Some(v as i64);
        assert!(
            is("block_count", 41) && is("embedding_length", D) && is("expert_count", NE),
            "this engine runs Qwen4-35B-A3B only"
        );
        #[cfg(gpu)]
        if crate::gpu::cuda::cu().is_some() || crate::some_far() {
            crate::radeon::vk::aside(true);
            crate::gpu::cache::make(path, |l| experts(&g, l));
            crate::radeon::vk::aside(false);
        }
        let layers = (0..L).map(|l| layer(&g, l)).collect();
        let nx = |s: &str| format!("blk.40.nextn.{s}.weight");
        let mtp = Mtp {
            eh: dense(&g, &[nx("eh_proj")]),
            enorm: g.f32s(&nx("enorm")),
            hnorm: g.f32s(&nx("hnorm")),
            head: mixer(&g, &nx("hc_head_norm"), &nx("hc_head_down"), &nx("hc_head_up")),
            ly: layer(&g, 40),
        };
        let u = |k: &str| g.ints(&format!("qwen4exp.ple.{k}")).iter().map(|&x| x as u64).collect::<Vec<_>>();
        let t = g.tensor("per_layer_token_embd.weight").clone();
        assert!(t.ty == 6 && t.cols == 128, "n-gram table type");
        let ng = Ngram {
            mult: u("layer_multipliers"),
            off: u("head_offsets"),
            voc: u("head_vocab_sizes"),
            eos: g.int("qwen4exp.ple.eos_token_id").unwrap(),
            key: dense(&g, &["blk.1.ple_key.weight".into()]),
            val: dense(&g, &["blk.1.ple_value.weight".into()]),
            nk: g.f32s("blk.1.ple_norm_key.weight"),
            nq: g.f32s("blk.1.ple_norm_query.weight"),
            nc: g.f32s("blk.1.ple_norm_conv.weight"),
            conv: taps(g.f32s("blk.1.ple_conv1d.weight")),
            part: t.part,
            at: t.off,
        };
        let ed = g.data(g.tensor("token_embd.weight"));
        let embd = P::<u8>::new(ed.len());
        unsafe { std::ptr::copy_nonoverlapping(ed.as_ptr(), embd.0, ed.len()) };
        let head = mixer(&g, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight");
        let out = dense(&g, &["output.weight".into()]);
        // only the n-gram table stays on the SSD, mapped
        for i in 0..g.maps.len() {
            if i != ng.part {
                g.maps[i] = None;
            }
        }
        #[cfg(target_os = "linux")]
        g.maps[ng.part].as_ref().unwrap().scattered();
        // (on Linux this only slows the first prompt: 32 GB have no room for the table, and its rows come fast enough)
        #[cfg(windows)]
        if std::env::var("A16_WARM").as_deref() != Ok("0") {
            let (p, at, n) = (g.paths[ng.part].clone(), ng.at, t.rows * 88);
            std::thread::spawn(move || sys::warm(&p, at, n));
        }
        let freq = std::array::from_fn(|i| 1e7f32.powf(-2.0 * i as f32 / 64.0));
        Model { layers, head, out, embd, ng, freq, g, mtp }
    }
}
