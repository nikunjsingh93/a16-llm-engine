//! Mistral 5 Nano's layers on an NVIDIA card: all their weights but the routed experts and attention's, which the processor
//! works on meanwhile. The router and the experts' inputs go first in a layer, from the streams it starts with; while the
//! card makes the rest, the processor runs the experts.
use super::*;
use crate::gpu::cuda::{Cu, Event};
/// what is left free on the card, for the buffers and the driver
const SPARE: usize = BUFS + (32 << 20);
/// the buffers: 71,896 numbers a token, and what alignment takes
const BUFS: usize = MOST * 72000 * 4 + 65536;
/// what a layer has besides its matrices, at the most: DeltaProduct's state, small vectors, what alignment takes
const REST: usize = 2 << 20;
const Y: usize = C + H * 64 + 128;

pub fn open() -> Option<&'static Cu> {
    static CU: std::sync::OnceLock<Option<Cu>> = std::sync::OnceLock::new();
    CU.get_or_init(|| Cu::open(false, include_str!("nano.ptx"))).as_ref()
}
fn mine(n: &str) -> bool { !n.ends_with("_exps.weight") && !n.contains(".indexer.") }
/// what layer l takes on the card
fn size(g: &Gguf, l: usize) -> usize {
    let b = format!("blk.{l}.");
    let rec = g.t.contains_key(&format!("{b}ssm_conv1d.weight"));
    g.t.iter().filter(|(k, _)| k.starts_with(&b) && mine(k) && (rec || !k.contains(".attn_"))).map(|(_, t)| g.data(t).len()).sum::<usize>() + REST
}
/// How many layers, from the first on, the card has room for.
pub fn fit(cu: &Cu, g: &Gguf) -> usize {
    cu.here();
    let mut room = cu.free().saturating_sub(SPARE);
    (0..L).take_while(|&l| { let n = size(g, l); let ok = n <= room; room = room.saturating_sub(n); ok }).count()
}
/// One piece of the card's memory, handed out in parts: the driver would round each up to 2 MB.
/// (`again`: what is put there will be read from its file another time)
pub(super) struct Room { cu: &'static Cu, pub(super) at: Cell<u64>, pub(super) end: u64, again: bool }
impl Room {
    pub(super) fn new(cu: &'static Cu, n: usize) -> Room { let p = cu.alloc(n); Room { cu, at: Cell::new(p), end: p + n as u64, again: false } }
    /// the same in memory that is there already
    pub(super) fn over(cu: &'static Cu, p: u64, n: usize) -> Room { Room { cu, at: Cell::new(p.next_multiple_of(256)), end: p + n as u64, again: true } }
    pub(super) fn alloc(&self, n: usize) -> u64 {
        let p = self.at.get();
        self.at.set(p + n.next_multiple_of(256) as u64);
        assert!(self.at.get() <= self.end, "the card's part is too small");
        p
    }
    pub(super) fn put(&self, v: &[f32]) -> u64 { let p = self.alloc(v.len() * 4); self.cu.up(p, v); p }
}
pub(super) struct W { w: u64, s: u64, pub(super) rows: usize, pub(super) cols: usize }
struct Rd { w: u64, norm: u64 }
struct CRec { p: Vec<(W, usize)>, out: W, conv: u64, dt: u64, a: u64, norm: u64, s: u64, past: u64 }
struct CMoe { read: Rd, router: u64, down: W, up: W }
struct CFfn { read: Rd, write: u64, up: W, down: W, moe: Option<CMoe> }
struct CL { read: Rd, write: u64, rec: Option<CRec>, ffn: Option<CFfn> }
pub struct Card {
    cu: &'static Cu, l: Vec<CL>, head: Rd,
    // on the card: streams, an input (int8, scales, f32), products, DeltaProduct's parts, a feed-forward's middle, outputs
    x: u64, q: u64, qs: u64, o: u64, big: u64, qk: u64, v: u64, ab: u64, mid: u64, mq: u64, ms: u64, u: u64, u2: u64, lg: u64, la: u64,
    /// this machine's side of what goes to and fro
    hx: P<f32>, hu: P<f32>, hq: P<i8>, hs: P<f32>, routed: Event, asked: Event,
}
unsafe impl Sync for Card {}
unsafe impl Send for Card {}

/// Q8_0 matrices onto the card as one, these rows of each and these columns: words of 4 columns, all rows of one after the
/// other, and the scales alike.
pub(super) fn put(cu: &Room, g: &Gguf, parts: &[(String, usize, usize)], (c0, c1): (usize, usize), stage: P<u8>) -> W {
    let parts: Vec<_> = parts.iter().map(|(n, r0, r1)| { let t = g.tensor(n); assert!(t.ty == b32::Q8, "{n}: type {}", t.ty); (t, *r0, (*r1).min(t.rows)) }).collect();
    let (rows, b0, b1) = (parts.iter().map(|p| p.2 - p.1).sum::<usize>(), c0 / 32, c1.min(parts[0].0.cols) / 32);
    let (cols, w, s) = ((b1 - b0) * 32, P(stage.0 as *mut u32), P(stage.at(rows * (b1 - b0) * 32) as *mut u16));
    let mut at = 0;
    for &(t, r0, r1) in &parts {
        let (d, rb) = (&g.data(t)[r0 * t.cols / 32 * 34..], t.cols / 32 * 34);
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| for _ in 0..4 { sc.spawn(|| {
            let (w, s) = (&w, &s);
            loop {
                let a = next.fetch_add(64, Relaxed);
                if a >= r1 - r0 { break; }
                for b in b0..b1 {
                    for r in a..(a + 64).min(r1 - r0) { unsafe {
                        let p = d.as_ptr().add(r * rb + b * 34);
                        *s.at((b - b0) * rows + at + r) = (p as *const u16).read_unaligned();
                        for k in 0..8 { *w.at(((b - b0) * 8 + k) * rows + at + r) = (p.add(2 + k * 4) as *const u32).read_unaligned(); }
                    } }
                }
            }
        }); });
        at += r1 - r0;
    }
    let o = W { w: cu.alloc(rows * cols), s: cu.alloc(rows * cols / 16), rows, cols };
    unsafe { cu.cu.up(o.w, w.sl(0, rows * cols / 4)); cu.cu.up(o.s, s.sl(0, rows * cols / 32)); }
    if !cu.again { for (t, ..) in &parts { g.done(t); } }
    o
}
/// o = w times n rows of f32, `xs` apart
pub(super) fn exact(cu: &Cu, w: &W, x: u64, xs: usize, o: u64, ys: usize, n: usize) {
    cu.go("efull", w.rows.div_ceil(128), n.div_ceil(128), 256, &[w.w, w.s, x, o, w.rows as u64, w.cols as u64, xs as u64, ys as u64, n as u64]);
}
/// o = w times the n rows in q (int8, scales in s), `ys` numbers a row
pub(super) fn product(cu: &Cu, w: &W, q: u64, s: u64, o: u64, ys: usize, n: usize) {
    let a = |t: usize| [w.w, w.s, q + (t * w.cols) as u64, s + (t * w.cols / 8) as u64, o + (t * ys * 4) as u64, w.rows as u64, w.cols as u64 / 4, ys as u64, n as u64];
    if n > 8 { let (f, t) = if n > 64 { ("nm_128", 128) } else { ("nm_64", 64) }; return cu.go(f, w.rows.div_ceil(64), n.div_ceil(t), 256, &a(0)); }
    for t in (0..n).step_by(4) { cu.go(["nv_1", "nv_2", "nv_3", "nv_4"][(n - t).min(4) - 1], w.rows.div_ceil(256), 1, 256, &a(t)[..8]); }
}
impl Card {
    pub(super) fn new(cu: &'static Cu, g: &Gguf, l: &[Layer], head: &Read) -> Card {
        cu.here();
        let stage = P(cu.host::<u8>(FF * D / 16 * 17));
        let ro = Room::new(cu, (0..l.len()).map(|i| size(g, i)).sum::<usize>() + (1 << 20));
        let read = |r: &Read| Rd { w: ro.put(&r.w), norm: ro.put(&r.norm) };
        let write = |w: &Write| ro.put(&[&w.mix[..], &w.w[..]].concat());
        let l = l.iter().enumerate().map(|(i, l)| {
            let w = |s: &str| put(&ro, g, &[(format!("blk.{i}.{s}.weight"), 0, usize::MAX)], (0, usize::MAX), stage);
            let rec = match &l.tok {
                Tok::R(r) => {
                    let p = [("attn_q", 0), ("attn_k", D), ("attn_v", 4 * D), ("attn_gate", C), ("ssm_beta", C + H * 64), ("ssm_alpha", C + H * 64 + H * R)];
                    Some(CRec { p: p.map(|(n, o)| (w(n), o)).into(), out: w("attn_output"), conv: ro.put(&r.conv), dt: ro.put(&r.dt), a: ro.put(&r.a), norm: ro.put(&r.norm), s: ro.alloc(H * 64 * 128 * 4), past: ro.alloc(8 * C * 4) })
                }
                Tok::A(_) => None,
            };
            let ffn = l.ffn.as_ref().map(|f| {
                let e = if f.moe.is_some() { "_shexp" } else { "" };
                let moe = f.moe.as_ref().map(|m| {
                    // the router's rows as columns
                    let r: Vec<f32> = (0..NE * D).map(|i| m.router[i % NE * D + i / NE]).collect();
                    CMoe { read: read(&m.read), router: ro.put(&r), down: w("ffn_latent_down"), up: w("ffn_latent_up") }
                });
                CFfn { read: read(&f.read), write: write(&f.write), up: w(&format!("ffn_up{e}")), down: w(&format!("ffn_down{e}")), moe }
            });
            CL { read: read(&l.read), write: write(&l.write), rec, ffn }
        }).collect();
        let m = MOST;
        let bufs = Room::new(cu, BUFS);
        let f = |n: usize| bufs.alloc(n * 4);
        let c = Card {
            cu, l, head: read(head), x: f(m * S * D), q: f(m * D / 4), qs: f(m * D / 32), o: f(m * D), big: f(m * Y), qk: f(m * H * 4 * 128), v: f(m * H * R * 64), ab: f(m * H * 4),
            mid: f(m * FF), mq: f(m * FF / 4), ms: f(m * FF / 32), u: f(m * D), u2: f(m * D), lg: f(m * NE), la: f(m * LAT),
            hx: P(cu.host(m * S * D)), hu: P(cu.host(m * D)), hq: P(cu.host(m * LAT)), hs: P(cu.host(m * LAT / 32)), routed: cu.event(), asked: cu.event(),
        };
        println!("{}: {} of {L} layers, {} MB left", cu.name, c.l.len(), cu.free() >> 20);
        c
    }
    /// Lets the card write to these buffers by itself.
    pub(super) fn pin(&self, v: &[(P<f32>, usize)]) { for (p, n) in v { assert!(self.cu.pin(p.0 as *mut u8, n * 4), "can't pin memory"); } }
    fn product(&self, w: &W, q: u64, s: u64, o: u64, ys: usize, n: usize) { product(self.cu, w, q, s, o, ys, n); }
    fn read(&self, r: &Rd, o: u64, n: usize) { self.cu.go("nread", n, 1, 96, &[self.x, r.w, r.norm, o, self.q, self.qs]); }
    /// The card's layers, the streams of the tokens' embeddings being in b.x. Leaves the streams there if other layers follow,
    /// else the last product's inputs in b.a. How many attention layers it went through.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pass(&self, th: &Th, md: &Model, sr: &State, b: &Buf, n: usize, seen: Option<&(dyn Fn(usize, [&[f32]; S]) + Sync)>, lap: &dyn Fn(usize)) -> usize {
        let (cu, first, base) = (self.cu, th.id == 0, sr.pos);
        th.each(n * S, |i| unsafe { std::ptr::copy_nonoverlapping(b.x.at((i % S * MOST + i / S) * D), self.hx.at(i * D), D) });
        if first { cu.here(); cu.send(self.x, self.hx.0, n * S * D); }
        let mut al = 0;
        for (li, (l, c)) in md.l.iter().zip(&self.l).enumerate() {
            let moe = c.ffn.as_ref().and_then(|f| f.moe.as_ref());
            if first {
                if let Some(m) = moe {
                    self.read(&m.read, self.o, n);
                    cu.go("nrt", NE / 64, n.div_ceil(4), 64, &[m.router, self.o, self.lg, n as u64]);
                    self.product(&m.down, self.q, self.qs, self.la, LAT, n);
                    cu.fetch(b.lg.0, self.lg, n * NE);
                    cu.fetch(b.la.0, self.la, n * LAT);
                    cu.mark(self.routed);
                }
                self.read(&c.read, if c.rec.is_some() { 0 } else { self.o }, n);
            }
            if let (Some(r), true) = (&c.rec, first) {
                for (w, o) in &r.p { self.product(w, self.q, self.qs, self.big + *o as u64 * 4, Y, n); }
                cu.go("nconv_24", n, H, 128, &[self.big, r.past, r.conv, r.dt, r.a, self.qk, self.v, self.ab, base as u64]);
                cu.go("ndelta_24", H, 1, 128, &[r.s, self.qk, self.v, self.ab, self.mid, n as u64, 0]);
                cu.go("nout_24", n, H, 64, &[self.mid, self.big, r.norm, self.mq, self.ms]);
                for t in n.saturating_sub(3)..n { cu.copy(r.past + ((base + t) % 8 * C * 4) as u64, self.big + (t * Y * 4) as u64, C * 4); }
                self.product(&r.out, self.mq, self.ms, self.u, D, n);
            }
            if let Tok::A(r) = &l.tok {
                if first {
                    cu.fetch(b.a.0, self.o, n * D);
                    cu.mark(self.asked);
                    lap(0);
                    cu.wait(self.asked);
                    lap(9);
                }
                th.barrier();
                th.each(n, |t| unsafe { b.xs.put(t, b.a.at(t * D), D) });
                attend(th, r, sr, al, b, n);
                al += 1;
                th.each(n, |t| unsafe { std::ptr::copy_nonoverlapping(b.u.at(t * D), self.hu.at(t * D), D) });
                if first { cu.send(self.u, self.hu.0, n * D); }
                lap(3);
            }
            if first { cu.go("nwrite", n, 1, 256, &[self.x, c.write, self.u, 0, 0]); }
            if let Some(f) = &c.ffn {
                if first {
                    self.read(&f.read, 0, n);
                    self.product(&f.up, self.q, self.qs, self.mid, f.up.rows, n);
                    cu.go("nact", n, f.up.rows / 2048, 64, &[self.mid, self.mq, self.ms, f.up.rows as u64]);
                    self.product(&f.down, self.mq, self.ms, self.u, D, n);
                }
                if let (Some(m), Some(c)) = (l.ffn.as_ref().unwrap().moe.as_ref(), &f.moe) {
                    if first { lap(0); cu.wait(self.routed); lap(9); }
                    th.barrier();
                    routed(th, md, li, m, b, n, lap);
                    lap(6);
                    if first {
                        for t in 0..n { unsafe {
                            let x = b.xl.at(t);
                            std::ptr::copy_nonoverlapping(x.q, self.hq.at(t * LAT), LAT);
                            std::ptr::copy_nonoverlapping(x.s, self.hs.at(t * LAT / 32), LAT / 32);
                        } }
                        cu.send(self.q, self.hq.0, n * LAT);
                        cu.send(self.qs, self.hs.0, n * LAT / 32);
                        self.product(&c.up, self.q, self.qs, self.u2, D, n);
                    }
                    th.barrier();
                }
                if first { cu.go("nwrite", n, 1, 256, &[self.x, f.write, self.u, 0, if f.moe.is_some() { self.u2 } else { 0 }]); }
            }
            if let (Some(s), true) = (seen, first) {
                cu.fetch(self.hx.0, self.x + ((n - 1) * S * D * 4) as u64, S * D);
                cu.sync();
                s(li, std::array::from_fn(|i| unsafe { &*self.hx.sl(i * D, D) }));
            }
        }
        if first {
            if md.on_card == L { self.read(&self.head, self.o, n); cu.fetch(b.a.0, self.o, n * D); } else { cu.fetch(self.hx.0, self.x, n * S * D); }
            lap(0);
            cu.sync();
            lap(9);
            cu.tell();
        }
        th.barrier();
        if md.on_card < L { th.each(n * S, |i| unsafe { std::ptr::copy_nonoverlapping(self.hx.at(i * D), b.x.at((i % S * MOST + i / S) * D), D) }); }
        al
    }
}
