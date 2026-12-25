//! Mistral 5 Nano (GGUF architecture `nemochonk`, 95B, 6.7B a token): its weights and the forward pass, on x86-64 Linux.
//!
//! 40 blocks over three residual streams. 32 have a Gated DeltaProduct (three DeltaNet steps a token over the same state, the
//! first one forgetting, the last one read), 8 attention over the 2,048 best positions, without positions of its own. Then, in 28 of
//! them, 10 of 512 experts in a space of 768 beside a shared one, in 4 a plain feed-forward. The weights are used as the file has
//! them (b32.rs). The routed experts, 48 GB, stay in the file; memory holds those used most (`Far`). With an NVIDIA card, the
//! first layers' other weights lie there (gpu/nano.rs), all of them on 4 GB but attention's and the last product's.
#[path = "gpu/nano.rs"]
mod card;
#[path = "gpu/pair.rs"]
pub mod pair;
#[path = "gpu/nanoeye.rs"]
pub mod eye;
use crate::attn::{HD, pack_q, scores, softmax, values};
use crate::b32::{self, B32, Xs, product};
use crate::delta;
use crate::gguf::{Gguf, V};
use crate::kern::{axpy, dot, exp8, ld, sigmoid, silu_mul, st, taps4, to_f16};
use crate::load::P;
use crate::pool::{Pool, Th};
use std::arch::x86_64::*;
use std::cell::Cell;
use std::collections::VecDeque;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

pub const L: usize = 40;
pub const D: usize = 3072;
pub const FF: usize = 12288;
pub const VOCAB: usize = 262144;
/// residual streams
const S: usize = 3;
/// the layers and the one that guesses the next token
const XL: usize = L + 1;
/// experts, those a token uses, their width, the space they work in
pub const NE: usize = 512;
pub const K: usize = 10;
const EF: usize = 4096;
const LAT: usize = 768;
/// DeltaProduct: heads, steps a token, channels of queries, keys and values together
const H: usize = 24;
const R: usize = 3;
const C: usize = H * (128 + R * (128 + 64));
/// attention: query heads; the index's heads times their width; the positions it picks
const NH: usize = 16;
const IX: usize = 4 * 128;
const TOP: usize = 2048;
const EPS: f32 = 1e-5;
/// the most tokens of a pass, and those whose logits it can give
pub const MOST: usize = 256;

/// What goes into a product: the streams' weights, then a norm.
struct Read { w: [f32; S], norm: Vec<f32> }
struct Write { mix: [f32; S * S], w: [f32; S] }
struct Rec { qkv: [B32; 3], gate: B32, beta: B32, alpha: B32, out: B32, conv: Vec<f32>, dt: Vec<f32>, a: Vec<f32>, norm: Vec<f32> }
struct Att { qkv: [B32; 3], out: B32, ik: B32, iq: B32, kn: [Vec<f32>; 2], qn: [Vec<f32>; 2], proj: Vec<f32> }
enum Tok { R(Rec), A(Att) }
struct Moe { read: Read, router: Vec<f32>, bias: Vec<f32>, down: B32, up: B32, norm: Vec<f32> }
struct Ffn { read: Read, write: Write, up: B32, down: B32, moe: Option<Moe> }
struct Layer { read: Read, write: Write, tok: Tok, ffn: Option<Ffn> }
pub struct Model {
    /// how many layers the card has, from the first on
    pub on_card: usize,
    card: Option<card::Card>,
    l: Vec<Layer>,
    head: Read, out: B32, embd: B32, scale: f32, pub far: Mutex<Far>, tab: Arc<Vec<AtomicPtr<u8>>>, skew: Vec<[usize; 2]>, next: Option<Next>, _g: Gguf,
}

pub fn is(g: &Gguf) -> bool { matches!(g.kv.get("general.architecture"), Some(V::S(s)) if s == b"nemochonk") }

/// The layer that guesses the token after the next (llama.cpp's MTP), from the next token and what the model made of the last.
pub struct Next { g: Gguf, l: Layer }
impl Next {
    fn open(p: &Path) -> Next {
        let g = Gguf::open(p);
        assert!(is(&g) && g.int("nemochonk.block_count") == Some(XL as i64) && g.t.contains_key("blk.40.nextn.eh_proj.weight"), "{}: not Mistral 5 Nano's draft layer", p.display());
        let n = |s: &str| format!("blk.{L}.{s}.weight");
        // (an ordinary layer: the first stream is all there is)
        let read = |s: &str| Read { w: [1.0, 0.0, 0.0], norm: g.f32s(&n(s)) };
        let write = || Write { mix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], w: [1.0, 0.0, 0.0] };
        let w = |s: &str| { let t = g.tensor(&n(s)); assert!(t.ty == b32::Q8); B32 { p: std::ptr::null(), ty: t.ty, rows: t.rows, cols: t.cols } };
        let bias = |s: &str| g.f32s(&format!("blk.{L}.{s}.bias"));
        let two = |s: &str| [g.f32s(&n(s)), bias(s)];
        let tok = Tok::A(Att { qkv: ["attn_q", "attn_k", "attn_v"].map(w), out: w("attn_output"), ik: w("indexer.attn_k"), iq: w("indexer.attn_q_b"), kn: two("indexer.k_norm"), qn: two("indexer.q_norm"), proj: g.f32s(&n("indexer.proj")) });
        let moe = Some(Moe { read: read("ffn_pre_exp_norm"), router: g.f32s(&n("ffn_gate_inp")), bias: bias("exp_probs_b"), down: w("ffn_latent_down"), up: w("ffn_latent_up"), norm: g.f32s(&n("ffn_routed_norm")) });
        let ffn = Some(Ffn { read: read("ffn_norm"), write: write(), up: w("ffn_up_shexp"), down: w("ffn_down_shexp"), moe });
        let l = Layer { read: read("attn_norm"), write: write(), tok, ffn };
        Next { g, l }
    }
}
impl Model {
    /// `ram`: bytes for the routed experts (0: what is free, less 3 GB). `most`: the layers the card may have.
    /// `pair`: two computers share it (gpu/pair.rs), so nothing but the experts is read here. `next`: the file of the layer
    /// that guesses the next token (only they use it).
    pub fn load(path: &Path, ram: usize, most: usize, pair: bool, next: Option<&Path>) -> Model {
        let g = Gguf::open(path);
        assert!(is(&g), "not a Mistral 5 Nano");
        let int = |k: &str, v: usize| assert!(g.int(&format!("nemochonk.{k}")) == Some(v as i64), "this engine runs Mistral 5 Nano only ({k})");
        for (k, v) in [("block_count", L), ("embedding_length", D), ("expert_count", NE), ("expert_used_count", K), ("moe_latent_size", LAT), ("attention.head_count", NH),
            ("attention.key_length", HD), ("attention.indexer.top_k", TOP), ("ssm.group_count", H), ("ssm.conv_kernel", 4), ("hyper_connection.count", S)] { int(k, v); }
        assert!(!g.kv.contains_key("nemochonk.ssm.decay_min"));
        assert!(matches!(g.kv.get("nemochonk.router_bias_space"), Some(V::S(s)) if s == b"score"));
        let has = |n: &str| g.t.contains_key(n);
        // (copied: these are read for every token, and the file's pages could be dropped at any time)
        let cu = if most > 0 && !b32::exact() { card::open() } else { None };
        let on_card = cu.map_or(0, |cu| card::fit(cu, &g).min(most));
        let here = Cell::new(!pair);
        let dense = |n: String| {
            let t = g.tensor(&n);
            assert!(t.ty == b32::Q8 || t.ty == b32::MXFP4, "{n}: type {}", t.ty);
            if !here.get() { return B32 { p: std::ptr::null(), ty: t.ty, rows: t.rows, cols: t.cols }; }
            let d = g.data(t);
            let p = crate::sys::alloc::<u8>(d.len() + 64);
            unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), p, d.len()) };
            g.done(t);
            B32 { p, ty: t.ty, rows: t.rows, cols: t.cols }
        };
        let arr = |n: String| -> [f32; S] { g.f32s(&n).try_into().unwrap() };
        let l = (0..L).map(|l| {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let read = |s: &str, m: &str| Read { w: arr(n(s)), norm: g.f32s(&n(m)) };
            let write = |s: &str| Write { mix: g.f32s(&n(&format!("hc_{s}_mix"))).try_into().unwrap(), w: arr(n(&format!("hc_{s}_write"))) };
            let qkv = || ["q", "k", "v"].map(|s| dense(n(&format!("attn_{s}"))));
            let bias = |s: &str| g.f32s(&format!("blk.{l}.{s}.bias"));
            here.set(!pair && (l >= on_card || !has(&n("ssm_conv1d"))));
            let tok = if has(&n("ssm_conv1d")) {
                let w = g.f32s(&n("ssm_conv1d"));
                let conv = (0..4 * C).map(|i| w[i % C * 4 + i / C]).collect();
                Tok::R(Rec { qkv: qkv(), gate: dense(n("attn_gate")), beta: dense(n("ssm_beta")), alpha: dense(n("ssm_alpha")), out: dense(n("attn_output")), conv, dt: bias("ssm_dt"), a: g.f32s(&n("ssm_a")), norm: g.f32s(&n("ssm_norm")) })
            } else {
                let two = |s: &str| [g.f32s(&n(s)), bias(s)];
                Tok::A(Att { qkv: qkv(), out: dense(n("attn_output")), ik: dense(n("indexer.attn_k")), iq: dense(n("indexer.attn_q_b")), kn: two("indexer.k_norm"), qn: two("indexer.q_norm"), proj: g.f32s(&n("indexer.proj")) })
            };
            here.set(!pair && l >= on_card);
            let ffn = has(&n("ffn_norm")).then(|| {
                let moe = has(&n("ffn_gate_inp")).then(|| Moe { read: read("hc_moe_read", "ffn_pre_exp_norm"), router: g.f32s(&n("ffn_gate_inp")), bias: bias("exp_probs_b"), down: dense(n("ffn_latent_down")), up: dense(n("ffn_latent_up")), norm: g.f32s(&n("ffn_routed_norm")) });
                let e = if moe.is_some() { "_shexp" } else { "" };
                Ffn { read: read("hc_ffn_read", "ffn_norm"), write: write("ffn"), up: dense(n(&format!("ffn_up{e}"))), down: dense(n(&format!("ffn_down{e}"))), moe }
            });
            Layer { read: read("hc_attn_read", "attn_norm"), write: write("attn"), tok, ffn }
        }).collect::<Vec<_>>();
        here.set(!pair);
        let head = Read { w: arr("hc_head_read.weight".into()), norm: g.f32s("output_norm.weight") };
        let out = dense("output.weight".into());
        // (a row a token: it stays in the file)
        let e = g.tensor("token_embd.weight");
        assert!(e.ty == b32::Q8);
        let embd = B32 { p: g.data(e).as_ptr(), ty: e.ty, rows: e.rows, cols: e.cols };
        let card = cu.filter(|_| on_card > 0).map(|cu| card::Card::new(cu, &g, &l[..on_card], &head));
        let scale = match g.kv.get("nemochonk.expert_weights_scale") { Some(V::F(x)) => *x as f32, _ => panic!("gguf: no expert_weights_scale") };
        // the experts: up and down lie in the file as one piece an expert each
        let mut at = vec![[0usize; 2]; XL];
        let next = next.map(|p| (p, Next::open(p)));
        for (l, at) in at.iter_mut().enumerate() {
            let g = if l < L { &g } else { match &next { Some(n) => &n.1.g, None => break } };
            for (i, (s, c, r)) in [("up", LAT, EF), ("down", EF, LAT)].into_iter().enumerate() {
                if let Some(t) = g.t.get(&format!("blk.{l}.ffn_{s}_exps.weight")) {
                    assert!(t.ty == b32::MXFP4 && t.cols == c && t.rows == r && t.n3 == NE && t.part == 0);
                    at[i] = t.off;
                }
            }
        }
        let free = crate::sys::spare();
        let ram = if ram > 0 { ram } else { free.saturating_sub(if pair { 5 << 29 } else { 3 << 30 }) };
        let skew = at.iter().map(|a| a.map(|o| o % PAGE)).collect();
        let far = Far::new(&[path].into_iter().chain(next.as_ref().map(|n| n.0)).collect::<Vec<_>>(), at, ram);
        let tab = far.s.tab.clone();
        Model { on_card, card, l, head, out, embd, scale, far: Mutex::new(far), tab, skew, next: next.map(|n| n.1), _g: g }
    }
    /// The two matrices of an expert, once it is in memory.
    fn expert(&self, l: usize, e: usize) -> [B32; 2] {
        let p = loop {
            let p = self.tab[l * NE + e].load(Acquire);
            if !p.is_null() { break p; }
            std::hint::spin_loop();
        };
        let [a, b] = self.skew[l];
        let w = |o: usize, rows, cols| B32 { p: p.wrapping_add(o), ty: b32::MXFP4, rows, cols };
        [w(a, EF, LAT), w(PIECE + b, LAT, EF)]
    }
}

const PAGE: usize = 4096;
/// an expert's bytes in one of its matrices, and the pages it is read as
const HALF: usize = EF * LAT / 32 * 17;
const PIECE: usize = (HALF + PAGE).next_multiple_of(PAGE);
/// `own`: whose expert each slot is for; held while it is read
struct Shared { q: Mutex<VecDeque<usize>>, c: Condvar, f: Vec<std::fs::File>, at: Vec<[usize; 2]>, tab: Arc<Vec<AtomicPtr<u8>>>, read: AtomicU64, mem: usize, own: Vec<Mutex<usize>> }
/// The routed experts that are in memory. The others are read from the file when a token needs them.
pub struct Far {
    s: Arc<Shared>,
    /// whose each slot is
    slots: Vec<usize>,
    has: Vec<bool>,
    /// how much each was used, older uses counting less; what a use counts now; the last turn each was wanted in
    score: Vec<f64>, unit: f64, stamp: Vec<u32>, turn: u32,
    pub asked: u64, pub missed: u64,
}
impl Far {
    fn new(paths: &[&Path], at: Vec<[usize; 2]>, room: usize) -> Far {
        const O_DIRECT: i32 = 0x4000;
        let f = paths.iter().map(|p| std::fs::File::options().read(true).custom_flags(O_DIRECT).open(p).unwrap()).collect();
        let all = at.iter().filter(|a| a[0] > 0).count() * NE;
        let n = (room / (2 * PIECE)).min(all);
        assert!(n >= NE + 64, "too little memory for the experts: {:.1} GB", room as f64 / 1e9);
        let p = crate::sys::alloc::<u8>(n * 2 * PIECE) as usize;
        let tab: Arc<Vec<AtomicPtr<u8>>> = Arc::new((0..XL * NE).map(|_| Default::default()).collect());
        let s = Arc::new(Shared { q: Default::default(), c: Condvar::new(), f, at, tab, read: AtomicU64::new(0), mem: p, own: (0..n).map(|_| Mutex::new(usize::MAX)).collect() });
        for _ in 0..6 { let s = s.clone(); std::thread::spawn(move || { crate::sys::aside(); s.serve() }); }
        println!("experts: room for {n} of {all} ({:.1} GB)", (n * 2 * PIECE) as f64 / 1e9);
        Far { s, slots: vec![usize::MAX; n], has: vec![false; XL * NE], score: vec![0.0; XL * NE], unit: 1.0, stamp: vec![0; XL * NE], turn: 0, asked: 0, missed: 0 }
    }
    /// bytes read from the file so far
    pub fn read(&self) -> u64 { self.s.read.load(Relaxed) }
    /// Has these experts of layer l read unless they are here, each with how many of the pass's n tokens want it. They stay
    /// until the next call.
    fn want(&mut self, l: usize, n: usize, v: &[(usize, usize)]) {
        self.turn += 1;
        let mut miss = vec![];
        for &(e, k) in v {
            let x = l * NE + e;
            self.score[x] += k.min(4) as f64 * self.unit;
            self.stamp[x] = self.turn;
            if !self.has[x] { miss.push(x); }
        }
        (self.asked, self.missed) = (self.asked + v.len() as u64, self.missed + miss.len() as u64);
        if miss.is_empty() { return; }
        // Long passes want most experts of every layer in turn: there the layer whose next turn is furthest away makes room.
        let far = |x: usize| if n >= 32 { (x / NE + L - 1 - l) % L } else { 0 };
        let mut s: Vec<(usize, f64, usize)> = self.slots.iter().enumerate()
            .filter(|(_, s)| **s == usize::MAX || self.stamp[**s] != self.turn && !self.s.tab[**s].load(Acquire).is_null())
            .map(|(i, &s)| if s == usize::MAX { (usize::MAX, 0.0, i) } else { (far(s), self.score[s], i) }).collect();
        assert!(s.len() >= miss.len(), "no room for a layer's experts");
        if s.len() > miss.len() { s.select_nth_unstable_by(miss.len() - 1, |a, b| b.0.cmp(&a.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2))); }
        for (x, (_, _, i)) in miss.into_iter().zip(s) {
            let s = &mut self.slots[i];
            if *s != usize::MAX { self.has[*s] = false; }
            (*s, self.has[x]) = (x, true);
            self.s.place(i, x, true);
        }
    }
    /// A pass has gone by: a use counts half after 100 of them.
    fn age(&mut self) {
        self.unit *= 0.5f64.powf(-0.01);
        if self.unit > 1e9 { self.score.iter_mut().for_each(|s| *s /= self.unit); self.unit = 1.0; }
    }
}
impl Shared {
    /// Gives a slot to expert x, which is read next, or after all others.
    fn place(&self, slot: usize, x: usize, next: bool) {
        let mut o = self.own[slot].lock().unwrap();
        if *o != usize::MAX { self.tab[*o].store(std::ptr::null_mut(), Release); }
        *o = x;
        drop(o);
        let mut q = self.q.lock().unwrap();
        if next { q.push_front(slot) } else { q.push_back(slot) }
        drop(q);
        self.c.notify_one();
    }
    fn serve(self: Arc<Self>) {
        let (two, rx) = std::sync::mpsc::channel::<(usize, usize, usize)>();
        let (tx, done) = std::sync::mpsc::channel();
        let s = self.clone();
        std::thread::spawn(move || for (f, o, to) in rx { s.piece(f, o, to); tx.send(()).unwrap(); });
        loop {
            let mut q = self.q.lock().unwrap();
            let slot = loop { match q.pop_front() { Some(a) => break a, None => q = self.c.wait(q).unwrap() } };
            drop(q);
            let own = self.own[slot].lock().unwrap();
            let x = *own;
            // (asked for twice, as it changed hands before its turn came)
            if !self.tab[x].load(Acquire).is_null() { continue; }
            let to = self.mem + slot * 2 * PIECE;
            // (both halves at once)
            let [a, b] = self.at[x / NE].map(|a| a + x % NE * HALF);
            // (the layer that guesses has a file of its own)
            let f = (x / NE == L) as usize;
            two.send((f, b, to + PIECE)).unwrap();
            self.piece(f, a, to);
            done.recv().unwrap();
            self.tab[x].store(to as *mut u8, Release);
        }
    }
    /// The pages of file f around byte `o`, to memory at `to`.
    fn piece(&self, f: usize, o: usize, to: usize) {
        let o = o / PAGE * PAGE;
        let b = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, PIECE) };
        let mut n = 0;
        // (the last piece may end with the file)
        while n < PIECE {
            match self.f[f].read_at(&mut b[n..], (o + n) as u64) {
                Ok(0) => break,
                Ok(k) => n += k,
                Err(e) => { eprintln!("can't read the experts: {e}"); std::process::abort() }
            }
        }
        assert!(n >= HALF);
        self.read.fetch_add(n as u64, Relaxed);
    }
}

/// What the tokens read so far leave.
pub struct State {
    pub cap: usize, pub pos: usize,
    /// DeltaProduct: [layer][head][64][128]; the last three tokens' channels, [layer][3][C]
    s: P<f32>, h: P<f32>,
    /// attention, of its layers in turn: keys and values, the index's keys
    k: P<u16>, v: P<u16>, ik: P<f32>,
}
const AL: usize = 8;
impl State {
    pub fn new(cap: usize) -> State {
        State { cap, pos: 0, s: P::new(L * H * 64 * 128), h: P::new(L * 3 * C), k: P::new(AL * cap * HD), v: P::new(AL * cap * HD), ik: P::new(AL * cap * 128) }
    }
}
pub const PROF: [&str; 10] = ["streams", "delta: products", "delta: state", "attention", "route", "wait for experts", "experts", "feed-forward, shared", "logits", "wait for the card"];
pub struct Buf {
    /// the streams, [stream][token][D]
    x: P<f32>,
    a: P<f32>, b: P<f32>, y: P<f32>, z: P<f32>, u: P<f32>, xs: Xs, xw: Xs,
    /// the experts the processor runs, in the order of Work::v: their outputs, and what lies between their two matrices
    lat: P<f32>, mid: P<f32>, xl: Xs, xm: Xs,
    /// the positions attention picks for each token
    pick: Vec<P<u32>>, tmp: Vec<P<f32>>,
    /// the router's products and the space the experts work in; each token's experts and their weights
    lg: P<f32>, la: P<f32>, ex: P<u32>, wt: P<f32>, acc: P<i64>, work: Mutex<Work>, wp: AtomicPtr<Work>,
    pub logits: P<f32>,
    pub prof: [AtomicU64; PROF.len()],
}
impl Buf {
    /// `wide`: how many tokens may go through the experts together (gpu/pair.rs), MOST or more.
    pub fn new(md: &Model, cap: usize, nt: usize, wide: usize) -> Buf {
        let m = MOST;
        let b = Buf {
            x: P::new(S * m * D), a: P::new(m * D), b: P::new(m * D), y: P::new(m * (C + 2 * H * 64 + 128)), z: P::new(m * C), u: P::new(m * D), xs: Xs::new(m, D), xw: Xs::new(m, FF),
            lat: P::new(m * K * LAT), mid: P::new(m * FF.max(K * EF)), xl: Xs::new(wide, LAT), xm: Xs::new(m * K, EF),
            pick: (0..m).map(|_| P::new(TOP)).collect(), tmp: (0..nt).map(|_| P::new((TOP * 8 + 64 * HD).max(cap + 64) + delta::KB + 4096 + 2048)).collect(),
            lg: P::new(wide * NE), la: P::new(wide * LAT), ex: P::new(wide * K), wt: P::new(wide * K), acc: P::new(wide * LAT), work: Default::default(), wp: Default::default(), logits: P::new(m * VOCAB), prof: Default::default(),
        };
        if let Some(c) = &md.card { c.pin(&[(b.a, m * D), (b.lg, m * NE), (b.la, m * LAT)]); }
        b
    }
}
/// o = x w / rms(x)
unsafe fn norm(x: *const f32, w: &[f32], o: *mut f32) { unsafe {
    let n = w.len();
    let s = _mm256_set1_ps(1.0 / (dot(x, x, n) / n as f32 + EPS).sqrt());
    for i in (0..n).step_by(8) { st(o.add(i), _mm256_mul_ps(_mm256_mul_ps(ld(x.add(i)), s), ld(w.as_ptr().add(i)))); }
} }
/// o = (x - its mean) / its deviation, times w, plus b
fn layer_norm(x: &[f32], w: &[Vec<f32>; 2], o: &mut [f32]) {
    let n = x.len() as f64;
    let m = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let s = 1.0 / (x.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n + 1e-6).sqrt();
    for i in 0..x.len() { o[i] = ((x[i] as f64 - m) * s) as f32 * w[0][i] + w[1][i]; }
}
/// o = the streams' sum, weighted, then normed
unsafe fn read(b: &Buf, t: usize, r: &Read, o: *mut f32) { unsafe {
    let x: [*const f32; S] = std::array::from_fn(|s| b.x.at((s * MOST + t) * D) as *const f32);
    for i in (0..D).step_by(8) {
        let mut v = _mm256_mul_ps(ld(x[0].add(i)), _mm256_set1_ps(r.w[0]));
        for s in 1..S { v = _mm256_fmadd_ps(ld(x[s].add(i)), _mm256_set1_ps(r.w[s]), v); }
        st(o.add(i), v);
    }
    norm(o, &r.norm, o);
} }
/// the streams mixed among themselves, plus u by each one's weight
unsafe fn write(b: &Buf, t: usize, w: &Write, u: *const f32) { unsafe {
    let x: [*mut f32; S] = std::array::from_fn(|s| b.x.at((s * MOST + t) * D));
    for i in (0..D).step_by(8) {
        let v = x.map(|x| ld(x.add(i)));
        let u = ld(u.add(i));
        for j in 0..S {
            let mut y = _mm256_mul_ps(u, _mm256_set1_ps(w.w[j]));
            for k in 0..S { y = _mm256_fmadd_ps(v[k], _mm256_set1_ps(w.mix[j * S + k]), y); }
            st(x[j].add(i), y);
        }
    }
} }
/// x = max(0, 16 tanh(x / 16))^2
unsafe fn act(x: *mut f32, n: usize) { unsafe {
    let (o, z) = (_mm256_set1_ps(1.0), _mm256_setzero_ps());
    for i in (0..n).step_by(8) {
        let e = exp8(_mm256_mul_ps(_mm256_max_ps(ld(x.add(i)), z), _mm256_set1_ps(0.125)));
        let t = _mm256_mul_ps(_mm256_div_ps(_mm256_sub_ps(e, o), _mm256_add_ps(e, o)), _mm256_set1_ps(16.0));
        st(x.add(i), _mm256_mul_ps(t, t));
    }
} }
fn softplus(x: f32) -> f32 { if x > 20.0 { x } else { x.exp().ln_1p() } }

/// Attention of the al-th such layer: from the inputs in b.a and b.xs to b.u.
fn attend(th: &Th, r: &Att, sr: &State, al: usize, b: &Buf, n: usize) {
    let (base, tmp) = (sr.pos, b.tmp[th.id]);
    const Y: usize = NH * HD + 2 * HD + 128;
    let mut o = 0;
    for w in r.qkv.iter().chain([&r.ik]) { product(th, w, &b.xs, n, P(b.y.at(o)), Y); o += w.rows; }
    let long = base + n > TOP;
    if long {
        th.each(n, |t| unsafe {
            let o = b.z.sl(t * D, D);
            layer_norm(b.a.sl(t * D, D), &r.qn, o);
            b.xw.put(t, o.as_ptr(), D);
        });
        product(th, &r.iq, &b.xw, n, b.z, IX);
    }
    let (k, v, ik) = (P(sr.k.at(al * sr.cap * HD)), P(sr.v.at(al * sr.cap * HD)), P(sr.ik.at(al * sr.cap * 128)));
    th.each(n, |t| unsafe {
        let y = b.y.at(t * Y + NH * HD);
        to_f16(k.at((base + t) * HD), y, HD);
        to_f16(v.at((base + t) * HD), y.add(HD), HD);
        layer_norm(std::slice::from_raw_parts(y.add(2 * HD), 128), &r.kn, ik.sl((base + t) * 128, 128));
    });
    th.each(n, |t| unsafe {
        let p = base + t + 1;
        let o = b.pick[t].sl(0, TOP);
        if p <= TOP { for i in 0..p { o[i] = i as u32; } return; }
        let a = b.a.at(t * D);
        let w: [f32; 4] = std::array::from_fn(|h| dot(a, r.proj.as_ptr().add(h * D), D));
        let q = b.z.at(t * IX);
        let s: Vec<f32> = (0..p).map(|i| (0..4).map(|h| dot(q.add(h * 128), ik.at(i * 128), 128).max(0.0) * w[h]).sum()).collect();
        let mut id: Vec<u32> = (0..p as u32).collect();
        id.select_nth_unstable_by(TOP - 1, |&a, &b| s[b as usize].total_cmp(&s[a as usize]).then(a.cmp(&b)));
        id.truncate(TOP);
        id.sort_unstable();
        o.copy_from_slice(&id);
    });
    th.each(n * NH / 8, |i| unsafe {
        let (t, h) = (i / 2, i % 2 * 8);
        let pos = b.pick[t].sl(0, (base + t + 1).min(TOP));
        let (q, w) = (tmp.at(0), tmp.at(8 * HD));
        pack_q(b.y.at(t * Y + h * HD), HD, q);
        scores(k.0, pos, q, w);
        softmax(w, pos.len());
        values(v.0, pos, w, 0, HD, b.z.at((MOST * IX).next_multiple_of(D) + t * NH * HD + h * HD));
    });
    th.each(n, |t| unsafe { b.xw.put(t, b.z.at((MOST * IX).next_multiple_of(D) + t * NH * HD), NH * HD) });
    product(th, &r.out, &b.xw, n, b.u, D);
}
/// The experts token t takes, by the router's products in b.lg: into b.ex and b.wt.
fn choose(md: &Model, m: &Moe, b: &Buf, t: usize) { unsafe {
    let p: [f32; NE] = std::array::from_fn(|e| sigmoid(*b.lg.at(t * NE + e)));
    let mut id: [u32; NE] = std::array::from_fn(|e| e as u32);
    let s = |e: u32| p[e as usize] + m.bias[e as usize];
    id.select_nth_unstable_by(K - 1, |&a, &b| s(b).total_cmp(&s(a)).then(a.cmp(&b)));
    id[..K].sort_unstable();
    let all = id[..K].iter().map(|&e| p[e as usize]).sum::<f32>().max(6.103_515_6e-5);
    for i in 0..K { *b.ex.at(t * K + i) = id[i]; *b.wt.at(t * K + i) = p[id[i] as usize] / all * md.scale; }
} }
/// Experts to run: (expert, token, its place among the token's) by expert, MOST * K of them at most; and by token which of these
/// are its (off: where each token's begin).
#[derive(Default)]
pub struct Work { li: usize, n: usize, v: Vec<(usize, usize, usize)>, by: Vec<usize>, off: Vec<usize> }
impl Work {
    fn set(&mut self, li: usize, n: usize, take: impl Fn(usize) -> bool, b: &Buf) {
        (self.li, self.n) = (li, n);
        self.v.clear();
        self.by.clear();
        self.off.clear();
        for t in 0..n { for p in 0..K { let e = unsafe { *b.ex.at(t * K + p) } as usize; if take(e) { self.v.push((e, t, p)); } } }
        assert!(self.v.len() <= MOST * K);
        self.v.sort_unstable();
        self.off.resize(n + 1, 0);
        for v in &self.v { self.off[v.1 + 1] += 1; }
        for t in 0..n { self.off[t + 1] += self.off[t]; }
        self.by.resize(self.v.len(), 0);
        let mut at = self.off.clone();
        for (i, v) in self.v.iter().enumerate() { self.by[at[v.1]] = i; at[v.1] += 1; }
    }
}
/// These experts' outputs times their weights, from the inputs in b.xl, added up in acc for each token. The sums are whole
/// numbers of 2^-32, so it makes no difference which experts are added where, or in what order.
fn experts(th: &Th, md: &Model, w: &Work, b: &Buf, acc: P<i64>, lap: &dyn Fn(usize)) {
    let (li, n) = (w.li, w.n);
    // at most four tokens a piece
    let (mut g, mut i) = (vec![], 0);
    for c in w.v.chunk_by(|a, b| a.0 == b.0) { for c in c.chunks(4) { g.push((i, c)); i += c.len(); } }
    lap(4);
    if th.id == 0 { g.iter().for_each(|c| { md.expert(li, c.1[0].0); }); }
    th.barrier();
    lap(5);
    // (pieces of a product)
    const Q: usize = 8;
    let run = |i: usize, parts: usize, which: usize, xs: &dyn Fn(usize, usize) -> b32::X, o: &dyn Fn(usize) -> *mut f32| unsafe {
        let (at, c) = g[i / parts];
        let w = md.expert(li, c[0].0)[which];
        let k = w.rows / parts;
        let (mut x, mut y) = ([b32::X { q: std::ptr::null(), s: std::ptr::null() }; 4], [std::ptr::null_mut(); 4]);
        for (j, &(_, t, _)) in c.iter().enumerate() { (x[j], y[j]) = (xs(t, at + j), o(at + j)); }
        b32::mul(&w, i % parts * k, (i % parts + 1) * k, &x[..c.len()], &y[..c.len()]);
        for y in &y[..c.len()] { if which == 0 { act(y.add(i % parts * k), k); } }
    };
    th.each(g.len() * Q, |i| run(i, Q, 0, &|t, _| b.xl.at(t), &|i| b.mid.at(i * EF)));
    th.each(w.v.len(), |i| unsafe { b.xm.put(i, b.mid.at(i * EF), EF) });
    th.each(g.len() * Q, |i| run(i, Q, 1, &|_, i| b.xm.at(i), &|i| b.lat.at(i * LAT)));
    th.each(n, |t| unsafe {
        acc.sl(t * LAT, LAT).fill(0);
        for &i in &w.by[w.off[t]..w.off[t + 1]] { add(acc.at(t * LAT), b.lat.at(i * LAT), *b.wt.at(t * K + w.v[i].2), LAT); }
    });
}
/// s += x w, in whole numbers of 2^-32, cut off
unsafe fn add(s: *mut i64, x: *const f32, w: f32, n: usize) { unsafe {
    // (a number below 2^51 lies in this one's last bits)
    let (m, k, w) = (_mm256_set1_pd(6755399441055744.0), _mm256_set1_pd(4294967296.0), _mm_set1_ps(w));
    for i in (0..n).step_by(4) {
        let v = _mm256_mul_pd(_mm256_cvtps_pd(_mm_mul_ps(_mm_loadu_ps(x.add(i)), w)), k);
        let v = _mm256_add_pd(_mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(v), m);
        let v = _mm256_sub_epi64(_mm256_castpd_si256(v), _mm256_castpd_si256(m));
        let p = s.add(i) as *mut __m256i;
        _mm256_storeu_si256(p, _mm256_add_epi64(_mm256_loadu_si256(p), v));
    }
} }
/// The sums of a token's experts, normed: the input of the last product, into place t of o.
fn finish(m: &Moe, acc: &[i64], o: &Xs, t: usize) {
    let mut f: [f32; LAT] = std::array::from_fn(|c| (acc[c] as f64 * (1.0 / 4294967296.0)) as f32);
    unsafe { norm(f.as_ptr(), &m.norm, f.as_mut_ptr()); o.put(t, f.as_ptr(), LAT); }
}
/// Guesses what comes next: what followed the last few tokens where they stood before.
pub struct Look { t: Vec<u32>, at: std::collections::HashMap<[u32; 3], [usize; 2]>, luck: f32 }
impl Look {
    pub fn new(t: &[u32]) -> Look { let mut l = Look { t: vec![], at: Default::default(), luck: 0.5 }; t.iter().for_each(|&x| l.push(x)); l }
    pub fn push(&mut self, x: u32) {
        self.t.push(x);
        let n = self.t.len();
        // (the last two places where these three ended)
        if n >= 3 { let e = self.at.entry([self.t[n - 3], self.t[n - 2], x]).or_insert([0; 2]); *e = [n, e[0]]; }
    }
    /// At most `most` tokens: more, the longer the piece that was there before and the better the last guesses were.
    pub fn guess(&self, most: usize) -> Vec<u32> {
        let n = self.t.len();
        if n < 3 || most == 0 { return vec![]; }
        let Some(&[_, p]) = self.at.get(&self.t[n - 3..]) else { return vec![] };
        if p == 0 { return vec![]; }
        let same = (0..p.min(24)).take_while(|&i| self.t[p - 1 - i] == self.t[n - 1 - i]).count();
        let k = if same >= 8 { most } else if self.luck < 0.2 && same < 5 { 0 } else { (same as f32 * self.luck * 1.5) as usize };
        // (a picture's rows are no guess)
        self.t[p..(p + k.min(most)).min(n)].iter().copied().take_while(|&t| t < crate::model::PIC).collect()
    }
    /// Of the last `n` guesses `a` were right.
    pub fn told(&mut self, n: usize, a: usize) { if n > 0 { self.luck = self.luck * 0.8 + 0.2 * a as f32 / n as f32; } }
}
/// routes=<file>: the experts each token takes, as u16: tokens, layer, then 10 a token
static ROUTES: std::sync::OnceLock<Mutex<std::fs::File>> = std::sync::OnceLock::new();
fn note(li: usize, n: usize, b: &Buf) {
    use std::io::Write;
    let Some(f) = ROUTES.get() else { return };
    let v: Vec<u8> = [n as u16, li as u16].into_iter().chain((0..n * K).map(|i| unsafe { *b.ex.at(i) } as u16)).flat_map(|x| x.to_le_bytes()).collect();
    f.lock().unwrap().write_all(&v).unwrap();
}
/// The routed experts of layer li, from the router's products in b.lg and the inputs in b.la to b.xl (summed and normed).
fn routed(th: &Th, md: &Model, li: usize, m: &Moe, b: &Buf, n: usize, lap: &dyn Fn(usize)) {
    th.each(n, |t| unsafe { choose(md, m, b, t); b.xl.put(t, b.la.at(t * LAT), LAT); });
    th.one(|| {
        note(li, n, b);
        let mut w = b.work.lock().unwrap();
        w.set(li, n, |_| true, b);
        let k: Vec<(usize, usize)> = w.v.chunk_by(|a, b| a.0 == b.0).map(|c| (c[0].0, c.len())).collect();
        md.far.lock().unwrap().want(li, n, &k);
        b.wp.store(&mut *w, Release);
    });
    experts(th, md, unsafe { &*b.wp.load(Acquire) }, b, b.acc, lap);
    th.each(n, |t| finish(m, unsafe { b.acc.sl(t * LAT, LAT) }, &b.xl, t));
}
/// Runs these tokens after the st.pos there are. `rows`: those whose logits are wanted, in b.logits in their order. The bits do
/// not depend on how many tokens go together. `seen`: called after each layer (by one thread) with the streams of the last token.
pub fn forward(pool: &Pool, nt: usize, md: &Model, st: &mut State, b: &Buf, toks: &[u32], rows: &[usize], seen: Option<&(dyn Fn(usize, [&[f32]; S]) + Sync)>) {
    let (n, base) = (toks.len(), st.pos);
    assert!(n > 0 && n <= MOST && base + n <= st.cap && rows.len() <= MOST);
    let sr = &*st;
    pool.run(nt, &|th: &Th| {
        let t0 = Cell::new(std::time::Instant::now());
        let lap = |i: usize| if th.id == 0 { b.prof[i].fetch_add(t0.get().elapsed().as_nanos() as u64, Relaxed); t0.set(std::time::Instant::now()); };
        let tmp = b.tmp[th.id];
        th.each(n, |t| unsafe {
            let o = b.x.sl(t * D, D);
            b32::row(&md.embd, toks[t] as usize, o);
            for s in 1..S { std::ptr::copy_nonoverlapping(o.as_ptr(), b.x.at((s * MOST + t) * D), D); }
        });
        // (attention layers so far)
        let mut al = 0;
        if let Some(c) = &md.card { al = c.pass(th, md, sr, b, n, seen, &lap); }
        for (li, l) in md.l.iter().enumerate().skip(md.on_card) {
            let moe = l.ffn.as_ref().and_then(|f| f.moe.as_ref());
            th.each(n, |t| unsafe {
                read(b, t, &l.read, b.a.at(t * D));
                b.xs.put(t, b.a.at(t * D), D);
                if let Some(m) = moe { read(b, t, &m.read, b.b.at(t * D)); }
            });
            lap(0);
            match &l.tok {
                Tok::R(r) => {
                    // [queries, keys, values], then the gate, beta and alpha
                    const Y: usize = C + H * 64 + 128;
                    let mut o = 0;
                    for w in &r.qkv { product(th, w, &b.xs, n, P(b.y.at(o)), Y); o += w.rows; }
                    product(th, &r.gate, &b.xs, n, P(b.y.at(C)), Y);
                    product(th, &r.beta, &b.xs, n, P(b.y.at(C + H * 64)), Y);
                    product(th, &r.alpha, &b.xs, n, P(b.y.at(C + H * 64 + H * R)), Y);
                    lap(1);
                    let past = |t: usize, k: usize| if t + k < 3 { sr.h.at((li * 3 + t + k) * C) } else { b.y.at((t + k - 3) * Y) };
                    th.each(n * 11, |i| unsafe {
                        let (t, c) = (i / 11, i % 11 * (C / 11));
                        taps4(std::array::from_fn(|k| past(t, k).add(c) as *const f32), r.conv.as_ptr().add(c), C, b.z.at(t * C + c), C / 11);
                    });
                    th.one(|| unsafe {
                        let mut h = vec![0f32; 3 * C];
                        for k in 0..3 { std::ptr::copy_nonoverlapping(past(n, k), h.as_mut_ptr().add(k * C), C); }
                        std::ptr::copy_nonoverlapping(h.as_ptr(), sr.h.at(li * 3 * C), 3 * C);
                    });
                    th.each(H, |h| unsafe {
                        let s = sr.s.at((li * H + h) * 64 * 128);
                        let (q, k, kb) = (tmp.at(0), tmp.at(2048), tmp.at(4096));
                        for t in 0..n {
                            let (z, y) = (b.z.at(t * C), b.y.at(t * Y + C + H * 64));
                            // (what `keys` reads past the three steps must be zero)
                            std::ptr::write_bytes(q, 0, 4096);
                            std::ptr::copy_nonoverlapping(z.add(h * 128), q.add((R - 1) * 128), 128);
                            let (mut v, mut o) = ([0f32; R * 64], [0f32; R * 64]);
                            let (mut be, mut al) = ([0f32; delta::B], [1f32; delta::B]);
                            for j in 0..R {
                                std::ptr::copy_nonoverlapping(z.add(((1 + j) * H + h) * 128), k.add(j * 128), 128);
                                std::ptr::copy_nonoverlapping(z.add(H * 128 * (1 + R) + (j * H + h) * 64), v.as_mut_ptr().add(j * 64), 64);
                                be[j] = sigmoid(*y.add(j * H + h));
                            }
                            al[0] = (softplus(*y.add(H * R + h) + r.dt[h]) * r.a[h]).exp();
                            delta::keys(q, k, R, kb);
                            delta::block(s, s, kb, v.as_ptr(), &be, &al, R, o.as_mut_ptr());
                            let g = b.y.at(t * Y + C + h * 64);
                            silu_mul(g, o.as_ptr().add((R - 1) * 64), 64);
                            norm(g, &r.norm[h * 64..][..64], g);
                        }
                    });
                    th.each(n, |t| unsafe { b.xw.put(t, b.y.at(t * Y + C), H * 64) });
                    lap(2);
                    product(th, &r.out, &b.xw, n, b.u, D);
                    lap(1);
                }
                Tok::A(r) => {
                    attend(th, r, sr, al, b, n);
                    al += 1;
                    lap(3);
                }
            }
            th.each(n, |t| unsafe {
                write(b, t, &l.write, b.u.at(t * D));
                if let Some(f) = &l.ffn { read(b, t, &f.read, b.a.at(t * D)); }
            });
            lap(0);
            let Some(f) = &l.ffn else { if let Some(s) = seen { th.one(|| s(li, last(b, n))); } continue };
            if let Some(m) = moe {
                th.each(n, |t| unsafe {
                    let x = b.b.at(t * D);
                    for e in 0..NE { *b.lg.at(t * NE + e) = dot(m.router.as_ptr().add(e * D), x, D); }
                    b.xs.put(t, x, D);
                });
                product(th, &m.down, &b.xs, n, b.la, LAT);
                routed(th, md, li, m, b, n, &lap);
                lap(6);
                product(th, &m.up, &b.xl, n, b.b, D);
            }
            th.each(n, |t| unsafe { b.xs.put(t, b.a.at(t * D), D) });
            let w = f.up.rows;
            product(th, &f.up, &b.xs, n, b.mid, w);
            th.each(n, |t| unsafe { act(b.mid.at(t * w), w); b.xw.put(t, b.mid.at(t * w), w) });
            product(th, &f.down, &b.xw, n, b.u, D);
            th.each(n, |t| unsafe {
                if moe.is_some() { axpy(b.u.at(t * D), 1.0, b.b.at(t * D), D); }
                write(b, t, &f.write, b.u.at(t * D));
            });
            lap(7);
            if let Some(s) = seen { th.one(|| s(li, last(b, n))); }
        }
        if !rows.is_empty() {
            // (with all layers there, the card has made this input already, by tokens)
            let done = md.on_card == L;
            th.each(rows.len(), |i| unsafe { if !done { read(b, rows[i], &md.head, b.a.at(i * D)); } b.xs.put(i, b.a.at(if done { rows[i] } else { i } * D), D) });
            product(th, &md.out, &b.xs, rows.len(), b.logits, VOCAB);
            lap(8);
        }
    });
    md.far.lock().unwrap().age();
    st.pos += n;
}
fn last(b: &Buf, n: usize) -> [&[f32]; S] { std::array::from_fn(|s| unsafe { &*b.x.sl((s * MOST + n - 1) * D, D) }) }

/// a16 nano <gguf> tokens=<int32 file> [n=] [step=1..256] [dump=<f32 file> from=] [gen=] [out=<int32 file>] [ram=GB] [card=layers, 0 for none] [pt=threads] [draft=tokens guessed at a time] [next=<gguf of the draft layer>] (both two computers only) [lout=<f32 file>]
/// [routes=<file>] [peer=<address>:<port> of a computer that runs `a16 nano-help`] [image=<file> mmproj=<gguf>, with peer=] [ctx=<room for so many tokens>] [state=save or load, with peer=: PROJECT.md]
pub fn cli(path: &str, tk: Vec<u32>, arg: impl Fn(&str) -> Option<String>) {
    use std::io::Write;
    let num = |k: &str, d: usize| arg(k).map_or(d, |s| s.parse().unwrap_or_else(|_| panic!("{k}: not a number")));
    let t = std::time::Instant::now();
    let nt = num("pt", 4);
    if let Some(p) = arg("routes") { let _ = ROUTES.set(Mutex::new(std::fs::File::create(p).unwrap())); }
    let ram = (num("ram", 0) as f64 * 1e9) as usize;
    let to = arg("peer");
    let line = to.as_deref().map(pair::reach);
    let md: &'static Model = Box::leak(Box::new(Model::load(Path::new(path), ram, if to.is_some() { 0 } else { num("card", L) }, to.is_some(), arg("next").as_deref().map(Path::new))));
    println!("loaded in {:.1} s", t.elapsed().as_secs_f64());
    let (step, gen_n, from) = (num("step", MOST).clamp(1, MOST), num("gen", 0), num("from", 0));
    let cap = (tk.len() + gen_n + 1).max(num("ctx", 0));
    enum E { One(Pool, State, Buf), Two(Box<pair::Pair>) }
    let mut e = match line { Some(a) => E::Two(Box::new(pair::Pair::call(md, path, a, cap, nt))), None => E::One(Pool::new(nt), State::new(cap), Buf::new(md, cap, nt, MOST)) };
    let logits = match &e { E::One(_, _, b) => b.logits, E::Two(p) => p.logits() };
    if to.is_some() { println!("ready in {:.1} s", t.elapsed().as_secs_f64()); }
    let file = |k: &str| arg(k).map(|p| Mutex::new(std::io::BufWriter::new(std::fs::File::create(p).unwrap())));
    let raw = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec();
    let (dump, lout) = (file("dump"), file("lout"));
    let note = |_: usize, s: [&[f32]; S]| {
        // (as llama.cpp has them: the three streams of a channel together)
        let v: Vec<f32> = (0..D * S).map(|i| s[i % S][i / S]).collect();
        lout.as_ref().unwrap().lock().unwrap().write_all(&raw(&v)).unwrap();
    };
    let now = |e: &E| { let f = md.far.lock().unwrap(); let (a, m, h) = match e { E::One(..) => (f.asked, f.missed, 0), E::Two(p) => p.missed() }; (a, m, f.read(), h) };
    let tell = |what: &str, n: usize, t: std::time::Instant, e: &mut E, was: (u64, u64, u64, u64)| {
        let s = t.elapsed().as_secs_f64();
        println!("{what}: {n} tokens in {s:.2} s, {:.1} a second", n as f64 / s);
        let v: Vec<(&str, f64)> = match e {
            E::One(_, _, b) => PROF.iter().zip(&b.prof).map(|(k, p)| (*k, p.swap(0, Relaxed) as f64 / 1e9)).collect(),
            E::Two(p) => pair::LAPS.iter().zip(&mut p.laps).map(|(k, p)| (*k, std::mem::take(p))).collect(),
        };
        for (k, p) in v { println!("  {k:26} {:8.2} ms a token", p * 1e3 / n as f64); }
        if let E::Two(p) = e { p.by(); p.show(n); }
        let f = now(e);
        println!("  experts: {} of {} not in memory, {} on the cards, {:.1} GB read here", f.1 - was.1, f.0 - was.0, f.3 - was.3, (f.2 - was.2) as f64 / 1e9);
    };
    // (a picture whose rows are the tokens from 1 << 31 on)
    if let (E::Two(p), Some(f), Some(m)) = (&mut e, arg("image"), arg("mmproj")) {
        let q = crate::image::decode(&std::fs::read(f).unwrap()).unwrap();
        p.see(&eye::Eye::open(Path::new(&m)).unwrap(), 0, &q, eye::fit(q.w, q.h, num("most", 1024)));
    }
    // (state=load, state=save: the tokens' state from A16_STATE instead of reading them, or into it. For tests.)
    let mut skip = 0;
    if let (E::Two(p), Some("load")) = (&mut e, arg("state").as_deref()) { p.stow(false); skip = p.pos; println!("{skip} tokens from the file"); }
    let tk = &tk[skip..];
    let (t, was) = (std::time::Instant::now(), now(&e));
    let mut end = 0;
    let mut i = 0;
    while i < tk.len() {
        // (many at once before the first whose logits are wanted)
        let free = if dump.is_some() { from.saturating_sub(i).min(tk.len() - i - 1) } else { tk.len() - i - 1 };
        let k = match &e { E::Two(p) if step == MOST && free > MOST => p.lot(free), _ => step.min(tk.len() - i) };
        let c = &tk[i..i + k];
        let is_last = i + k == tk.len();
        let rows: Vec<usize> = (0..c.len()).filter(|r| dump.is_some() && i + r >= from || is_last && r + 1 == c.len()).collect();
        match &mut e { E::One(pool, st, b) => forward(pool, nt, md, st, b, c, &rows, (is_last && lout.is_some()).then_some(&note)), E::Two(p) => p.forward(c, &rows) }
        if let Some(f) = &dump { f.lock().unwrap().write_all(&raw(unsafe { logits.sl(0, rows.len() * VOCAB) })).unwrap(); }
        end = rows.len().saturating_sub(1);
        i += k;
    }
    tell("reading", tk.len(), t, &mut e, was);
    if let (E::Two(p), Some("save")) = (&mut e, arg("state").as_deref()) { p.stow(true); }
    let best = |r: usize| unsafe { let v = logits.sl(r * VOCAB, VOCAB); (0..VOCAB).max_by(|&a, &b| v[a].total_cmp(&v[b]).then(b.cmp(&a))).unwrap() as u32 };
    let mut o = vec![best(end)];
    println!("next: {}", o[0]);
    if gen_n > 0 {
        let (t, was) = (std::time::Instant::now(), now(&e));
        let (most, mut passes, mut right, mut look) = (num("draft", 3).min(pair::DRAFT - 1), 0, 0, Look::new(&tk));
        let mut guessed = 0;
        look.push(o[0]);
        while o.len() <= gen_n {
            passes += 1;
            match &mut e {
                E::One(pool, st, b) => { forward(pool, nt, md, st, b, &[*o.last().unwrap()], &[0], None); o.push(best(0)); }
                E::Two(p) => {
                    let mut k = vec![*o.last().unwrap()];
                    let m = most.min(gen_n - o.len());
                    let g = look.guess(m);
                    k.extend(if md.next.is_none() || g.len() >= 3 { g } else { p.draft(k[0], m) });
                    guessed += k.len() - 1;
                    p.forward(&k, &(0..k.len()).collect::<Vec<_>>());
                    let mut a = 0;
                    loop { let x = best(a); o.push(x); look.push(x); a += 1; if a == k.len() || k[a] != x { break; } }
                    look.told(k.len() - 1, a - 1);
                    right += a - 1;
                    p.keep(k.len(), a);
                }
            }
        }
        println!("{passes} passes, {right} of {guessed} guesses right");
        tell("writing", gen_n, t, &mut e, was);
        println!("ids: {o:?}");
        if let Some(p) = arg("out") { std::fs::write(p, o.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap(); }
    }
    if let E::Two(p) = &mut e { p.end(); }
}
