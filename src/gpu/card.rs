//! The forward pass with an NVIDIA card: all but the routed experts runs there, they run on the processor.
//!
//! A layer begins on the card: the last layer's result goes into the streams, then mix, DeltaNet or attention, mix, and the
//! router's products. The processor picks the experts and works them out, while the card does the shared one. A long pass
//! goes through in parts of CHUNK tokens, so that the card is at the next part while the processor is at this one.
use super::*;
use crate::gpu::cache::{Cache, parts};
use crate::gpu::cuda::{Cu, Event, cu};
use crate::gpu::hot::{Hot, Part};

/// the mixers' products on the card: 256, the scatter weights, padding to 64
const LC: usize = 320;
/// tokens attention scores at once
const TB: usize = 64;
/// rows kept of the index keys and of the n-gram layer's output
const KEEP: usize = 1024;
const F: usize = 4;
/// bytes of a position's keys and values: 11 layers' with two heads each
const KV: usize = 11 * 4 * HD;
/// a matrix on the card: its words, scales, and rows with their padding
#[derive(Clone, Copy, Default)]
pub struct Dev { w: u64, s: u64, rows: usize }
/// int8 activations on the card, in one or two planes
#[derive(Clone, Copy)]
struct Qd { q: u64, s: u64, two: Option<(u64, u64)> }

/// Moves a dense matrix to the card.
pub fn lift(w: &mut W8) {
    let Some(cu) = cu() else { return };
    cu.here();
    let (rows, words, ns) = (w.rows.next_multiple_of(64), w.cols / 4, segs(w.cols));
    let d = Dev { w: cu.alloc(rows * w.cols), s: cu.alloc(rows * ns * F), rows };
    let from = w.p as usize;
    const C: usize = 64;
    let mut t = vec![0u32; rows * C];
    for c0 in (0..words).step_by(C) {
        let to = P(t.as_mut_ptr());
        crate::load::each_par(C, |i| {
            for r in 0..w.padded().min(rows) {
                unsafe { *to.at(i * rows + r) = *((from + r / 16 * 16 * w.cols + (c0 + i) * 64 + r % 16 * 4) as *const u32) };
            }
        });
        cu.up(d.w + (c0 * rows * 4) as u64, &t);
    }
    let mut s = vec![0f32; rows * ns];
    for r in 0..w.padded().min(rows) { for g in 0..ns { s[g * rows + r] = w.rs[r / 16 * 16 * ns + g * 16 + r % 16]; } }
    cu.up(d.s, &s);
    crate::sys::free(w.p, w.padded() * w.cols);
    (w.p, w.rs, w.dev) = (std::ptr::null_mut(), vec![], d);
}
struct Mx { norm: u64 }
enum Tk { R { conv: u64, dt: u64, a: u64, norm: u64 }, A { qn: u64, kn: u64, iqn: u64, ikn: u64, kv: usize, k2: u64, v2: u64, ks: u64, vs: u64, ip: u64, ir: u64 } }
struct Ly { m: [Mx; 2], tok: Tk, router: u64, sgate: u64 }
/// what a saved state holds beside the host's kind
pub struct Card {
    cu: &'static Cu,
    cap: usize,
    /// the chat's keys and values, KV bytes a position, and how many positions have room there
    kv: u64, cc: usize,
    /// the rows its buffers for a pass have
    rows: usize,
    ly: Vec<Ly>,
    head: [Mx; 2],
    /// the n-gram layer's and the draft block's norms and taps
    ng: [u64; 4],
    dn: [u64; 2],
    // the state: which copy is current, the recurrent states, the rows before, the last revertible pass's rows
    cur: usize,
    ssm: [u64; 2],
    hist: [u64; 2],
    log: u64,
    ring: u64,
    // a pass
    res: u64, out: u64, lo: u64, mix: u64, sh: u64, emb: u64, cs: u64, cp: u64, far: u64,
    // a chunk's scratch
    xn: u64, q4: Qd, ql: Qd, qx: Qd, qa: Qd, qd: Qd, qe: Qd, g: u64, big: u64, qk: u64, kq: u64, val: u64, ab: u64, o: u64, gu: u64, lg: u64,
    f: u64, fs: usize, sel: u64, w: u64, m: u64, po: u64, ps: u64, logits: u64, dl: u64, list: u64, listed: usize,
    // this machine's side of what goes to and fro
    h_emb: P<f32>, h_ng: P<f32>, h_cs: P<f32>, h_cp: P<f32>, h_mix: P<f32>, h_lg: P<f32>, h_out: P<f32>, h_log: P<f32>, h_dl: P<f32>,
    ev: Vec<Event>,
    near: Option<Near>,
    /// what short passes need to share the routed experts: the pairs' products here, their results and weights there
    some: Few,
    hot: Option<Hot>,
    pub cache: Cache,
    laps: bool,
    owed: std::cell::Cell<std::time::Duration>,
    nap: std::sync::atomic::AtomicUsize,
    last: std::cell::Cell<std::time::Instant>,
    told: std::cell::Cell<[u64; 5]>,
}
unsafe impl Sync for Card {}
/// (lists: gate and up's items, down's, the weights)
struct Few { gu: u64, qd: Qd, dn: u64, pair: P<f32>, l: [P<u32>; 3] }
/// experts copied to the card at once, twice (one group while it works on the other), and the bytes of each
const SLOTS: usize = 24;
/// bytes of the card's memory to leave to others
const LEFT: usize = 100 << 20;
const SLOT: usize = 2_500_000 / 4096 * 4096;
/// What the card needs to work out routed experts.
struct Near {
    slots: u64,
    /// for each half of the slots: it may be filled again; it is filled
    ev: [(Event, Event); 2],
    turn: std::cell::Cell<usize>,
    /// the experts' input, all of the pass
    x: u64, xs: u64,
    /// the pairs (of a token and an expert) a group may have, their products, the tokens' sums
    pairs: usize, gu: u64, qd: Qd, dn: u64, acc: u64,
    /// lists: the items for gate and up and for down, the pairs' tokens, the tokens' pairs (where, which, their weights)
    l: [u64; 6],
    h: P<u32>, room: usize,
}
impl Near {
    fn new(cu: &Cu, nb: usize) -> Near {
        let (a, pairs) = (|n: usize| cu.alloc(n), nb.max(1024));
        let room = nb * NU * 80 + 64 * (nb + 64) * 4;
        Near {
            slots: a(2 * SLOTS * SLOT), ev: [(); 2].map(|_| (cu.event(), cu.event())), turn: Default::default(),
            x: a(nb * D), xs: a(nb * 4 * F), pairs, gu: a(pairs * 1024 * F), dn: a(pairs * D * F), acc: a(nb * D * 8),
            qd: Qd { q: a(pairs * 512), s: a(pairs * F), two: Some((a(pairs * 512), a(pairs * F))) },
            l: [a(pairs * 16), a(pairs * 16), a(pairs * 4), a(nb * 4 + 64), a(pairs * 4), a(pairs * 4)], h: P(cu.host(room / 4)), room,
        }
    }
}
fn tab(m: &Moe) -> &'static Tab {
    match &m.ex { Ex::K { gu, .. } => gu.tab.unwrap(), Ex::R(t) => t, _ => unreachable!() }
}
impl Card {
    /// `room`: bytes of memory for the experts, or 0 for what is free but 2 GB.
    pub fn new(md: &Model, cap: usize, b: &mut Buf, room: usize) -> Option<Card> {
        let cu = cu()?;
        cu.here();
        let cap = cap.div_ceil(64) * 64;
        let (nb, c) = (b.nmax.next_multiple_of(128) + 128, CHUNK + 128);
        let mx = |m: &Mixer| Mx { norm: cu.put(&m.norm) };
        let a = |n: usize| cu.alloc(n);
        let two = |rows: usize, cols: usize| Qd { q: a(rows * cols), s: a(rows * segs(cols) * F), two: Some((a(rows * cols), a(rows * segs(cols) * F))) };
        let one = |rows: usize, cols: usize| Qd { q: a(rows * cols), s: a(rows * segs(cols) * F), two: None };
        let pools = (cap / POOL + 2).next_multiple_of(32);
        let h = |n: usize| P(cu.host::<f32>(n));
        let (xn, g, big) = (a(c * D4 * F), a(c * D4 * F), a((c + 3) * BIG_R * F));
        let (kv, cc);
        // the keys and values last: what finds no room on the card stays here, where it reaches it more slowly
        let mut card = Card {
            cu, cap, kv: 0, cc: 0, rows: nb, head: [mx(&md.head), mx(&md.mtp.head)],
            ng: [cu.put(&md.ng.nk), cu.put(&md.ng.nq), cu.put(&md.ng.nc), cu.put(&md.ng.conv)], dn: [cu.put(&md.mtp.enorm), cu.put(&md.mtp.hnorm)],
            cur: 0, ssm: [a(30 * SSM * F), a(30 * SSM * F)], hist: [a(90 * BIG_R * F), a(90 * BIG_R * F)], log: a(30 * SMALL * BIG_R * F), ring: a(KEEP * D4 * F),
            res: a(nb * D4 * F), out: a(nb * D * F), lo: a(nb * LC * F), mix: a(nb * D * F), sh: a(nb * D * F), emb: a(nb * D * F), far: a(nb * D * F),
            cs: a(nb * 64 * F), cp: a((nb / POOL + 2) * 64 * F),
            xn, q4: one(c, D4), ql: two(c, 256), qx: one(c, D), qa: two(c, 2 * D), qd: two(c, 512), qe: one(CHUNK * 4 + 128, 2 * D), g, big,
            qk: a(c * 16 * 256 * F), kq: a(c * 16 * F), val: a(c * 2 * D * F), ab: a(c * 64 * F), o: a(c * 2 * D * F), gu: a(c * 1024 * F), lg: a(c * NE * F),
            f: a(TB * pools * F), fs: pools, sel: a(TB * TOP * F), w: a(TB * 2 * 9 * 256 * 8 * F), m: a(TB * 2 * 9 * 8 * F), po: a(TB * 2 * 9 * 8 * HD * F), ps: a(TB * 2 * 9 * 8 * F),
            logits: a(SMALL * VOCAB * F), dl: a(VOCAB * F), list: a(VOCAB / 16 * F), listed: 0,
            h_emb: h(nb * D), h_ng: h(nb * D), h_cs: h(nb * 64), h_cp: h((nb / POOL + 2) * 64), h_mix: h(nb * D), h_lg: h(nb * NE), h_out: h(nb * D), h_log: h(SMALL * VOCAB), h_dl: h(VOCAB),
            ev: (0..b.nmax.div_ceil(CHUNK)).map(|_| cu.event()).collect(),
            some: Few { gu: a(SMALL * NU * 1024 * F), qd: two(SMALL * NU, 512), dn: a(SMALL * NU * D * F), pair: h(SMALL * NU * D), l: [(); 3].map(|_| P(cu.host(SMALL * NU * 4))) },
            hot: None,
            laps: std::env::var("A16_LAPS").is_ok(),
            owed: Default::default(),
            nap: Default::default(),
            last: std::cell::Cell::new(std::time::Instant::now()),
            told: Default::default(),
            near: Some(Near::new(cu, nb)),
            ly: {
                let mut v: Vec<Ly> = md.layers.iter().chain([&md.mtp.ly]).map(|l| {
                    let tok = match &l.tok {
                        Tok::R(r) => Tk::R { conv: cu.put(&r.conv), dt: cu.put(&r.dt), a: cu.put(&r.a), norm: cu.put(&r.norm) },
                        Tok::A(t) => Tk::A { qn: cu.put(&t.qn), kn: cu.put(&t.kn), iqn: cu.put(&t.iqn), ikn: cu.put(&t.ikn), kv: 0, k2: 0, v2: 0, ks: a(2 * cap * F), vs: a(2 * cap * F), ip: a(pools * 128 * F), ir: a(KEEP * 128 * F) },
                    };
                    // the router as [channel][expert]
                    let mut r = vec![0f32; D * NE];
                    for e in 0..NE { for c in 0..D { r[c * NE + e] = l.moe.router[e * D + c]; } }
                    Ly { m: [mx(&l.m1), mx(&l.m2)], tok, router: cu.put(&r), sgate: cu.put(&l.moe.sgate) }
                }).collect();
                let room = cu.free().saturating_sub(LEFT) / KV;
                cc = cap.min(room / 64 * 64);
                kv = a((cc * KV).max(64));
                // which of a position's keys and values are whose; those that find no room on the card
                for (i, l) in v.iter_mut().filter(|l| matches!(l.tok, Tk::A { .. })).enumerate() {
                    if let Tk::A { kv, k2, v2, .. } = &mut l.tok {
                        *kv = i * 4 * HD;
                        if cc < cap { [*k2, *v2] = [(); 2].map(|_| cu.host::<u8>(2 * (cap - cc) * HD) as u64); }
                    }
                }
                v
            },
            cache: {
                // (less than a layer's experts and what the rest needs can't work)
                let free = crate::sys::spare() as f64 / 1e9;
                if free < 5.0 { eprintln!("{free:.1} GB of memory are free, and the model needs 5 more here: close another program that holds a lot (another model?) and try again"); std::process::exit(1); }
                Cache::new(Some(cu), &md.g.paths[0], md.layers.iter().chain([&md.mtp.ly]).map(|l| Some(tab(&l.moe))).collect(), if room > 0 { room } else { crate::sys::spare().saturating_sub(2 << 30) })
            },
        };
        (card.kv, card.cc) = (kv, cc);
        b.logits = card.h_log;
        // (A16_HOT=0: without it, to check that the results are the same)
        if let (Some(x), true, false) = (&card.near, card.cache.pinned, std::env::var("A16_HOT").is_ok_and(|v| v == "0")) {
            // what is left but a little, and the long passes' memory
            let mut v = vec![];
            let left = cu.free().saturating_sub(LEFT);
            if left > 8 << 20 { v.push(Part { at: a(left), bytes: left, row: 1, chat: false }); }
            v.push(Part { at: card.kv, bytes: card.cc * KV, row: KV, chat: true });
            for l in &card.ly { if let Tk::A { ip, .. } = l.tok { v.push(Part { at: ip, bytes: cap / POOL * 128 * F, row: 128 * F / POOL, chat: true }); } }
            for (p, row) in [(card.res, D4 * F), (card.out, D * F), (card.mix, D * F), (card.sh, D * F), (card.emb, D * F), (card.far, D * F)] { v.push(Part { at: p, bytes: nb * row, row, chat: false }); }
            for (p, row) in [(card.xn, D4 * F), (card.g, D4 * F), (card.val, 2 * D * F), (card.o, 2 * D * F), (card.qk, 4096 * F)] { v.push(Part { at: p, bytes: c * row, row, chat: false }); }
            for (at, bytes) in [(x.slots, 2 * SLOTS * SLOT), (x.gu, x.pairs * 1024 * F), (x.dn, x.pairs * D * F), (x.acc, nb * D * 8), (x.x, nb * D)] { v.push(Part { at, bytes, row: 0, chat: false }); }
            card.hot = Some(Hot::new(cu, &v));
        }
        let (have, all) = card.cache.bytes();
        println!("{}: {} MB left on it, {} experts fit there between long passes{}; experts: {:.1} of {:.1} GB in memory", cu.name, cu.free() >> 20, card.hot.as_ref().map_or(0, |h| h.len()),
            if cc < cap { format!(", room there for {cc} tokens of a chat") } else { String::new() }, have as f64 / 1e9, all as f64 / 1e9);
        Some(card)
    }
    /// Counts the card's time since the last lap as step i (only to look where it goes: it waits).
    fn lap(&self, b: &Buf, i: usize) {
        if self.laps {
            self.cu.sync();
            let n = std::time::Instant::now();
            b.prof[i].fetch_add((n - self.last.replace(n)).as_nanos() as u64, Relaxed);
        }
    }
    /// y[t] = w x[t], the rows of y `ys` apart (room for a multiple of 128 of them).
    fn mul(&self, w: &W8, x: Qd, n: usize, y: u64, ys: usize) {
        let d = w.dev;
        let words = w.cols / 4;
        let (r, wd, sw) = (d.rows as u64, words as u64, words.min(128) as u64);
        if n <= SMALL && d.rows <= 320 && words == 2048 && x.two.is_none() {
            return self.cu.go(["wide_1", "wide_2", "wide_3", "wide_4"][n - 1], d.rows / 16, 1, 128, &[d.w, d.s, x.q, x.s, y, r, wd, ys as u64]);
        }
        if n <= 16 && (n <= SMALL || x.two.is_none()) {
            let (q2, s2) = x.two.unwrap_or((0, 0));
            let p = if x.two.is_some() { 2 } else { 1 };
            let step = if n <= SMALL { n } else { 8 };
            for t in (0..n).step_by(step) {
                let (q, s) = (x.q + (t * w.cols) as u64, x.s + (t * segs(w.cols) * F) as u64);
                self.cu.go(&format!("mv_{step}_{p}"), d.rows.div_ceil(128), 1, 128, &[d.w, d.s, q, s, q2, s2, y + (t * ys * F) as u64, r, wd, sw, ys as u64, r, 0]);
            }
            return;
        }
        for (i, (q, s)) in [(x.q, x.s)].into_iter().chain(x.two).enumerate() {
            self.cu.go("mm", d.rows / 64, n.div_ceil(128), 256, &[d.w, d.s, q, s, y, r, wd, sw, ys as u64, i as u64]);
        }
    }
    /// Mixes the streams of n tokens from t on into the next block's input: self.mix (from t on) and self.qx.
    fn mix(&self, b: &Buf, m: &Mixer, x: &Mx, t: usize, n: usize, add: bool) {
        let (cu, t) = (self.cu, t as u64 * F as u64);
        let (res, out, lo, mix) = (self.res + t * D4 as u64, self.out + t * D as u64, self.lo + t * LC as u64, self.mix + t * D as u64);
        cu.go("mixa", n, 4, 256, &[res, out, lo, x.norm, self.xn, self.q4.q, self.q4.s, add as u64]);
        self.lap(b, 0);
        self.mul(&m.down, self.q4, n, lo, LC);
        self.lap(b, 1);
        let (q2, s2) = self.ql.two.unwrap();
        cu.go("lowa", n, 1, 256, &[lo, self.ql.q, self.ql.s, q2, s2]);
        self.mul(&m.up, self.ql, n, self.g, D4);
        cu.go("gate", n, 4, 256, &[self.xn, self.g, mix, self.qx.q, self.qx.s]);
        self.lap(b, 2);
    }
    fn rec(&self, b: &Buf, r: &Rec, k: &Tk, ri: usize, t: usize, n: usize, spec: bool) {
        let Tk::R { conv, dt, a, norm } = *k else { unreachable!() };
        let (cu, row) = (self.cu, (BIG_R * F) as u64);
        let to = if spec { 1 - self.cur } else { self.cur };
        let h = |c: usize| self.hist[c] + (ri * 3) as u64 * row;
        let s = |c: usize| self.ssm[c] + (ri * SSM * F) as u64;
        cu.copy(self.big, h(self.cur), 3 * BIG_R * F);
        let x = self.big + 3 * row;
        self.mul(&r.qkvz, self.qx, n, x, BIG_R);
        self.lap(b, 3);
        cu.go("recp", n, 16, 128, &[x, conv, dt, a, self.qk, self.kq, self.val, self.ab]);
        cu.go("delta", 4, 32, 64, &[s(self.cur), s(to), self.qk, self.kq, self.val, self.ab, self.o, n as u64]);
        cu.copy(h(to), self.big + n as u64 * row, 3 * BIG_R * F);
        if spec { cu.copy(self.log + (ri * SMALL) as u64 * row, x, n * BIG_R * F); }
        let (q2, s2) = self.qa.two.unwrap();
        cu.go("reco", n, 8, 128, &[self.o, x, norm, self.qa.q, self.qa.s, q2, s2]);
        self.lap(b, 4);
        self.mul(&r.out, self.qa, n, self.out + (t * D * F) as u64, D);
        self.lap(b, 5);
    }
    /// The keys or values of a layer that lie in this machine's memory, where they are to be read: a long pass first
    /// copies all there are to the card (into the experts' slots, which nobody uses just then).
    fn close_by(&self, p: u64, i: usize, upto: usize, n: usize) -> u64 {
        let Some(x) = self.near.as_ref().filter(|_| upto > self.cc && n >= 64) else { return p };
        let head = (self.cap - self.cc) * HD;
        if 4 * head > 2 * SLOTS * SLOT { return p; }
        let to = x.slots + (i * 2 * head) as u64;
        for h in 0..2 { self.cu.send(to + (h * head) as u64, (p + (h * head) as u64) as *const u8, (upto - self.cc) * HD); }
        to
    }
    /// Tokens t.. of the pass, the first at `pos`; pl0: the first pool whose turns are in self.cp. With `fill`, only
    /// puts away the keys and values.
    #[allow(clippy::too_many_arguments)]
    fn attn(&self, b: &Buf, a: &Att, k: &Tk, pos: usize, t: usize, n: usize, pl0: usize, fill: bool) {
        let Tk::A { qn, kn, iqn, ikn, kv, k2, v2, ks, vs, ip, ir } = *k else { unreachable!() };
        let (cu, cap, cc) = (self.cu, self.cap as u64, self.cc as u64);
        let (k, v) = (self.kv + kv as u64, self.kv + (kv + 2 * HD) as u64);
        self.mul(&a.qkv, self.qx, n, self.big, BIG_A);
        self.lap(b, 12);
        cu.go("attp", n, 23, 256, &[self.big, qn, kn, iqn, self.cs + (t * 64 * F) as u64, k, k2, ks, v, v2, vs, ir, pos as u64, cap, cc]);
        let (p0, p1) = (pos / POOL, (pos + n) / POOL);
        if p1 > p0 { cu.go("pool", p1 - p0, 1, 128, &[ir, ikn, self.cp + ((p0 - pl0) * 64 * F) as u64, ip, p0 as u64]); }
        self.lap(b, 13);
        if fill { return; }
        let far = k2;
        let (k2, v2) = (self.close_by(k2, 0, pos + n, n), self.close_by(v2, 1, pos + n, n));
        let (q2, s2) = self.qa.two.unwrap();
        for t0 in (0..n).step_by(TB) {
            let (m, p) = ((n - t0).min(TB), pos + t0);
            let big = self.big + (t0 * BIG_A * F) as u64;
            let most = (p + m) / POOL;
            if most > TOP {
                cu.go("score", most.div_ceil(32), m.div_ceil(8), 256, &[big, ip, self.f, self.fs as u64, p as u64, m as u64]);
                cu.go("pick", m, 1, 256, &[self.f, self.sel, self.fs as u64, p as u64]);
            }
            self.lap(b, 14);
            let parts = (most.min(TOP) * POOL + POOL - 1).min(p + m).div_ceil(256);
            let keys = if k2 == far && p + m > self.cc { "keyf" } else { "keys" };
            cu.go(keys, m, 2 * parts, 256, &[big, k, k2, ks, self.sel, self.w, self.m, p as u64, cap, cc, parts as u64]);
            cu.go("vals", m, 2 * parts, 256, &[v, v2, vs, self.sel, self.w, self.m, self.po, self.ps, p as u64, cap, cc, parts as u64]);
            let o = |x: u64, n: usize| x + (t0 * n) as u64;
            cu.go("atto", m, 8, 256, &[self.po, self.ps, big, o(self.qa.q, 2 * D), o(self.qa.s, 8 * F), o(q2, 2 * D), o(s2, 8 * F), parts as u64]);
            self.lap(b, 15);
        }
        self.mul(&a.out, self.qa, n, self.out + (t * D * F) as u64, D);
        self.lap(b, 6);
    }
    /// After a layer's second mixer: the router's products and the experts' input come here (then event e), and the
    /// shared expert is worked out.
    fn ask(&self, b: &Buf, m: &Moe, k: &Ly, t: usize, n: usize, e: Event) {
        let (cu, o) = (self.cu, (t * D * F) as u64);
        if n <= SMALL { cu.go("rt_4", 4, 1, 64, &[k.router, self.mix + o, self.lg]) } else { cu.go("rt_16", 4, n.div_ceil(16), 64, &[k.router, self.mix + o, self.lg]) }
        cu.fetch(self.h_mix.at(t * D), self.mix + o, n * D);
        cu.fetch(self.h_lg.at(t * NE), self.lg, n * NE);
        cu.mark(e);
        self.lap(b, 7);
        if let (Some(x), true) = (&self.near, n > SMALL || t >= CHUNK) {
            // (the whole pass's, for the experts worked out on the card)
            cu.copy(x.x + (t * D) as u64, self.qx.q, n * D);
            cu.copy(x.xs + (t * 4 * F) as u64, self.qx.s, n * 4 * F);
        }
        self.mul(&m.sgu, self.qx, n, self.gu, 1024);
        let (q2, s2) = self.qd.two.unwrap();
        cu.go("sglu", n, 1, 128, &[self.gu, self.qd.q, self.qd.s, q2, s2]);
        self.mul(&m.sdown, self.qd, n, self.sh + o, D);
        self.lap(b, 9);
    }
    /// The processor's experts go to the card and into self.out.
    /// `far`, `near`: whether the processor and the card worked out some of them.
    fn back(&self, k: &Ly, t: usize, n: usize, far: bool, near: bool) {
        let o = (t * D * F) as u64;
        if n <= SMALL {
            let x = &self.some;
            return self.cu.go("moex", n, 1, 256, &[self.out + o, x.pair.0 as u64, x.dn, x.l[2].0 as u64, self.sh + o, self.mix + o, k.sgate]);
        }
        if far { self.cu.send(self.far + o, self.h_out.at(t * D), n * D); }
        let acc = if near { self.near.as_ref().unwrap().acc + 2 * o } else { 0 };
        self.cu.go("moeo", n, 1, 256, &[self.out + o, if far { self.far + o } else { 0 }, acc, self.sh + o, self.mix + o, k.sgate]);
    }
    fn comb(&self, t: usize, n: usize) {
        let f = |x: u64, c: usize| x + (t * c * F) as u64;
        self.cu.go("comb", n, 4, 256, &[f(self.res, D4), f(self.out, D), f(self.lo, LC)]);
    }
    /// The card's part of layer l for tokens t..t + n of a pass that began at pos0: first the end of the layer before.
    #[allow(clippy::too_many_arguments)]
    fn stage(&self, md: &Model, b: &Buf, l: usize, pos0: usize, t: usize, n: usize, spec: bool, near: bool) {
        let cu = self.cu;
        let o = (t * D * F) as u64;
        if self.laps { self.last.set(std::time::Instant::now()); }
        if l == 0 {
            cu.send(self.emb + o, self.h_emb.at(t * D), n * D);
            cu.go("embed", n, 1, 256, &[self.emb + o, self.res + 4 * o]);
        } else {
            self.back(&self.ly[l - 1], t, n, !near, near);
        }
        if l == 1 {
            self.comb(t, n);
            let (p, res) = ((pos0 + t) as u64, self.res + 4 * o);
            cu.send(self.emb + o, self.h_ng.at(t * D), n * D);
            cu.go("qrow", n, 1, 256, &[self.emb + o, self.qx.q, self.qx.s]);
            self.mul(&md.ng.key, self.qx, n, self.g, D4);
            self.mul(&md.ng.val, self.qx, n, self.val, D);
            let [nk, nq, nc, conv] = self.ng;
            cu.go("ng1", n, 4, 256, &[self.g, self.val, res, nk, nq, nc, self.ring, p]);
            cu.go("ng2", n, 4, 256, &[res, self.g, self.ring, conv, p]);
            self.lap(b, 10);
        }
        if l == L { return self.comb(t, n); }
        let (ly, k) = (&md.layers[l], &self.ly[l]);
        self.mix(b, &ly.m1, &k.m[0], t, n, l > 1);
        match &ly.tok {
            Tok::R(r) => self.rec(b, r, &k.tok, l - l / 4, t, n, spec),
            Tok::A(a) => self.attn(b, a, &k.tok, pos0 + t, t, n, pos0 / POOL, false),
        }
        self.mix(b, &ly.m2, &k.m[1], t, n, true);
        self.ask(b, &ly.moe, k, t, n, self.ev[t / CHUNK]);
    }
    /// The turns of n positions from pos0 on, and of the pools that end there, go to self.cs and self.cp.
    fn turns(&self, th: &Th, md: &Model, st: &State, pos0: usize, n: usize) {
        let cs = |p: usize, o: *mut f32| {
            let p = st.place(p);
            for i in 0..32 {
                let t = p[i / 11] as f32 * md.freq[i];
                unsafe { (*o.add(i), *o.add(32 + i)) = (t.cos(), t.sin()) };
            }
        };
        let (p0, p1) = (pos0 / POOL, (pos0 + n) / POOL);
        th.each(n + p1 - p0, |i| if i < n { cs(pos0 + i, self.h_cs.at(i * 64)) } else { cs((p0 + i - n) * POOL, self.h_cp.at((i - n) * 64)) });
        if th.id == 0 {
            self.cu.send(self.cs, self.h_cs.0, n * 64);
            if p1 > p0 { self.cu.send(self.cp, self.h_cp.0, (p1 - p0) * 64); }
        }
    }
    /// The routed experts of layer l for tokens t.. (n at the most CHUNK), from h_mix and h_lg to h_out.
    #[allow(clippy::too_many_arguments)]
    fn far(&self, th: &Th, m: &Moe, b: &Buf, cache: P<Cache>, hot: P<Option<Hot>>, l: usize, t: usize, n: usize, lp: &mut Lap) {
        let began = std::time::Instant::now();
        let mut b = b.clone();
        (b.mix, b.lg, b.out) = (P(self.h_mix.at(t * D)), P(self.h_lg.at(t * NE)), P(self.h_out.at(t * D)));
        if n <= SMALL { b.pair = self.some.pair; }
        let b = &b;
        th.each(n.div_ceil(8), |g| (g * 8..(g * 8 + 8).min(n)).for_each(|t| unsafe { b.qx.put(t, b.mix.at(t * D)) }));
        rank(th, m, b, n, false);
        th.one(|| unsafe {
            let j = &mut b.jobs.sl(0, 1)[0];
            if n <= SMALL { self.share(b, j, &mut *cache.0, &mut *hot.0, l, n); }
            (*cache.0).want(l, false, j.iter().map(|j| (j.e, j.tk.len())));
            // those still on their way last
            let tab = tab(m);
            if j.iter().any(|j| tab[j.e].load(Acquire).is_null()) { j.sort_by_key(|j| tab[j.e].load(Acquire).is_null()); }
        });
        lp.lap(7);
        work(th, m, b, n, false, lp);
        // (the card gets its work first: see `cool`)
        if th.id == 0 && n <= SMALL { self.owed.set(self.owed.get() + crate::gpu::heat::rest(began)); }
    }
    /// A short pass: the card takes the jobs whose experts it has.
    fn share(&self, b: &Buf, j: &mut Vec<Job>, cache: &mut Cache, hot: &mut Option<Hot>, l: usize, n: usize) {
        let x = &self.some;
        let part = |p: usize, on: u32| unsafe { *(x.l[2].0 as *mut (f32, u32)).add(p) = ((*b.route.at(p)).1, on) };
        for p in 0..n * NU { part(p, 0); }
        let Some(hot) = hot else { return };
        let z = parts(l);
        let mut k = 0;
        j.retain(|j| {
            let Some(at) = hot.at(l * NE + j.e) else { return true };
            cache.used(l * NE + j.e, j.tk.len());
            for &p in &j.tk {
                for (i, o) in [(0, 0), (1, z[0] + z[1])] {
                    let a = at + o as u64;
                    unsafe { x.l[i].sl(k * 4, 4).copy_from_slice(&[a as u32, (a >> 32) as u32, p, 1]) };
                }
                part(p as usize, 1);
                k += 1;
            }
            false
        });
        if k == 0 { return; }
        let (kg, kd) = if (3..=32).contains(&l) { ("gx_4", "dx_5") } else { ("gx_5", "dx_6") };
        let (q2, s2) = x.qd.two.unwrap();
        self.cu.go(kg, k * 8, 1, 128, &[x.l[0].0 as u64, self.qx.q, self.qx.s, 0, 0, x.gu]);
        self.cu.go("sgx", k, 1, 128, &[x.l[0].0 as u64, x.gu, x.qd.q, x.qd.s, q2, s2]);
        self.cu.go(kd, k * 16, 1, 128, &[x.l[1].0 as u64, x.qd.q, x.qd.s, q2, s2, x.dn]);
    }
    /// Rests as long as the heat asks for; all threads together, a moment each time.
    fn cool(&self, th: &Th) {
        if th.id == 0 { self.nap.store(if self.owed.get() > std::time::Duration::from_micros(300) { self.owed.take().as_micros() as usize } else { 0 }, Relaxed); }
        th.barrier();
        let us = self.nap.load(Relaxed);
        if us > 0 {
            std::thread::sleep(std::time::Duration::from_micros(us as u64));
            th.barrier();
        }
    }
    /// Long passes: ranks the experts of tokens t.. of layer l, and has those not in memory read.
    fn sort(&self, th: &Th, b: &Buf, cache: P<Cache>, l: usize, t: usize, n: usize) {
        th.each(n.div_ceil(16), |g| (t + g * 16..t + (g * 16 + 16).min(n)).for_each(|t| unsafe { b.route.sl(t * NU, NU).copy_from_slice(&eight(self.h_lg.sl(t * NE, NE))) }));
        th.one(|| {
            let mut k = [0; NE];
            for p in t * NU..(t + n) * NU { k[unsafe { *b.route.at(p) }.0 as usize] += 1; }
            unsafe { (*cache.0).want(l, t > 0, k.into_iter().enumerate().filter(|x| x.1 > 0)) };
        });
    }
    /// Long passes: the card works out layer l's routed experts for all n tokens, a group at a time, those that are in
    /// memory first. A group's records are copied to the card while it works on the one before.
    fn close(&self, b: &Buf, tab: &Tab, l: usize, n: usize) {
        let (cu, x) = (self.cu, self.near.as_ref().unwrap());
        let z = parts(l);
        let bytes: usize = z.iter().sum();
        let mut by: Vec<Vec<u32>> = vec![vec![]; NE];
        for p in 0..n * NU { by[unsafe { *b.route.at(p) }.0 as usize].push(p as u32); }
        let mut todo: Vec<usize> = (0..NE).filter(|&e| !by[e].is_empty()).collect();
        let (kg, kd) = if (3..=32).contains(&l) { ("gu_4", "dn_5") } else { ("gu_5", "dn_6") };
        let (q2, s2) = x.qd.two.unwrap();
        let mut h = x.h.0 as usize; // where this machine's side of the next list goes
        let mut first = true;
        while !todo.is_empty() {
            let (mut g, mut k) = (vec![], 0);
            todo.retain(|&e| {
                let take = g.len() < SLOTS && k + by[e].len() <= x.pairs && !tab[e].load(Acquire).is_null();
                if take { g.push(e); k += by[e].len(); }
                !take
            });
            // (a group of very few isn't worth it while more are coming)
            if g.len() < 8 && !todo.is_empty() && k < x.pairs / 2 {
                todo.append(&mut g);
                std::thread::sleep(std::time::Duration::from_micros(50));
                continue;
            }
            // what the lists may need at the most; when it isn't there, those before must have left
            if h + k * 48 + n * 4 + 64 > x.h.0 as usize + x.room {
                cu.sync();
                h = x.h.0 as usize;
            }
            let i = x.turn.get();
            x.turn.set(1 - i);
            let (free, here) = x.ev[i];
            let at = |s: usize| x.slots + ((i * SLOTS + s) * SLOT) as u64;
            let v: Vec<_> = g.iter().enumerate().map(|(s, &e)| (at(s), tab[e].load(Acquire) as *const u8, bytes)).collect();
            cu.bring(Some(free), &v, here);
            let (mut ig, mut id, mut pt) = (vec![], vec![], vec![]);
            let mut of: Vec<Vec<(u32, f32)>> = vec![vec![]; n];
            for (s, &e) in g.iter().enumerate() {
                for c in by[e].chunks(64) {
                    for (v, o) in [(&mut ig, 0), (&mut id, z[0] + z[1])] {
                        let p = at(s) + o as u64;
                        v.extend([p as u32, (p >> 32) as u32, pt.len() as u32, c.len() as u32]);
                    }
                    for &p in c {
                        of[p as usize / NU].push((pt.len() as u32, unsafe { *b.route.at(p as usize) }.1));
                        pt.push(p / NU as u32);
                    }
                }
            }
            let (mut off, mut idx, mut wt) = (vec![0u32], vec![], vec![]);
            for t in &of {
                for &(p, w) in t { idx.push(p); wt.push(w.to_bits()); }
                off.push(idx.len() as u32);
            }
            let (ni, np) = (ig.len() / 4, pt.len());
            for (j, v) in [&ig, &id, &pt, &off, &idx, &wt].into_iter().enumerate() {
                let p = h as *mut u32;
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len()) };
                h += v.len() * 4;
                cu.send(x.l[j], p, v.len());
            }
            cu.attend(here);
            cu.go(kg, ni * 16, 1, 128, &[x.l[0], x.l[2], x.x, x.xs, 0, 0, x.gu]);
            cu.go("sglu", np, 1, 128, &[x.gu, x.qd.q, x.qd.s, q2, s2]);
            cu.go(kd, ni * 32, 1, 128, &[x.l[1], 0, x.qd.q, x.qd.s, q2, s2, x.dn]);
            cu.go("sums", n, 1, 256, &[x.acc, x.dn, x.l[3], x.l[4], x.l[5], first as u64]);
            cu.mark(free);
            first = false;
            self.lap(b, 8);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&mut self, pool: &Pool, nt: usize, md: &Model, st: &mut State, b: &Buf, n: usize, want: Want) {
        let pos0 = st.pos;
        assert!(n > 0 && n <= b.nmax && st.toks.len() >= pos0 + n && pos0 + n <= st.cap);
        self.cu.here();
        self.cu.sync();
        if let Some(h) = &mut self.hot { h.leave(&mut self.cache, n, pos0 + n); if n <= SMALL { h.look(&mut self.cache, pos0) } }
        let (cache, hot) = (P(&mut self.cache as *mut Cache), P(&mut self.hot as *mut Option<Hot>));
        let ch = |t: usize| (n - t).min(CHUNK);
        let near = n >= 64 && self.cache.pinned;
        let (c, s): (&Card, &State) = (self, st);
        pool.run(nt, &|th: &Th| {
            let mut lp = Lap { t: std::time::Instant::now(), b, on: th.id == 0 };
            c.turns(th, md, s, pos0, n);
            th.each(n, |t| unsafe { embed(md, s, s.toks[pos0 + t], c.h_emb.sl(t * D, D)) });
            if th.id == 0 { for t in (0..n).step_by(CHUNK) { c.stage(md, b, 0, pos0, t, ch(t), s.spec, near); } }
            th.barrier();
            rows(th, md, s, pos0, n, c.h_ng);
            lp.lap(10);
            if near { for (l, ly) in md.layers.iter().enumerate() {
                for t in (0..n).step_by(CHUNK) {
                    th.one(|| c.cu.wait(c.ev[t / CHUNK]));
                    lp.lap(16);
                    c.sort(th, b, cache, l, t, ch(t));
                    lp.lap(7);
                }
                th.one(|| {
                    c.close(b, tab(&ly.moe), l, n);
                    lp.lap(8);
                    for t in (0..n).step_by(CHUNK) { c.stage(md, b, l + 1, pos0, t, ch(t), s.spec, near); }
                    lp.lap(9);
                });
            } } else { for (l, ly) in md.layers.iter().enumerate() { for t in (0..n).step_by(CHUNK) {
                th.one(|| c.cu.wait(c.ev[t / CHUNK]));
                lp.lap(16);
                c.far(th, &ly.moe, b, cache, hot, l, t, ch(t), &mut lp);
                if th.id == 0 { c.stage(md, b, l + 1, pos0, t, ch(t), s.spec, near); }
                c.cool(th);
            } } }
            if th.id == 0 && want != Want::None {
                c.vocab(md, b, if want == Want::Last { n - 1 } else { 0 }, n);
                c.cu.sync();
                lp.lap(11);
            }
        });
        self.cache.age();
        self.cache.note();
        st.pos += n;
    }
    /// The logits of rows a..n of the streams.
    fn vocab(&self, md: &Model, b: &Buf, a: usize, n: usize) {
        let m = n - a;
        assert!(m <= SMALL);
        // (the streams stay as they are; the rest of row a.. has been used)
        self.mix(b, &md.head, &self.head[0], a, m, false);
        self.mul(&md.out, self.qx, m, self.logits, VOCAB);
        self.cu.fetch(self.h_log.0, self.logits, m * VOCAB);
    }
    /// See `model::draft`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(&mut self, pool: &Pool, nt: usize, md: &Model, st: &State, b: &Buf, pos0: usize, toks: &[u32], seen: Option<&Seen>) -> (u32, f32) {
        let (n, m, cu) = (toks.len(), &md.mtp, self.cu);
        assert!(n > 0 && n <= b.nmax);
        cu.here();
        cu.sync();
        if let Some(s) = seen {
            if s.panels.len() > self.listed {
                cu.up(self.list + (self.listed * 4) as u64, &s.panels[self.listed..]);
                self.listed = s.panels.len();
            }
        }
        let ns = seen.map_or(0, |s| s.panels.len());
        if let Some(h) = &mut self.hot { h.leave(&mut self.cache, n, pos0 + n); }
        let (cache, hot) = (P(&mut self.cache as *mut Cache), P(&mut self.hot as *mut Option<Hot>));
        let c: &Card = self;
        pool.run(nt, &|th: &Th| {
            let mut lp = Lap { t: std::time::Instant::now(), b, on: false };
            c.turns(th, md, st, pos0, n);
            th.each(n, |t| unsafe { embed(md, st, toks[t], c.h_emb.sl(t * D, D)) });
            let k = &c.ly[L];
            if th.id == 0 {
                cu.send(c.emb, c.h_emb.0, n * D);
                for t in (0..n).step_by(CHUNK) {
                    let (i, o) = ((n - t).min(CHUNK), (t * D * F) as u64);
                    cu.go("dprep", i, 4, 256, &[c.emb + o, c.res + 4 * o, c.dn[0], c.dn[1], c.qe.q, c.qe.s]);
                    c.mul(&m.eh, c.qe, 4 * i, c.res + 4 * o, D);
                    c.mix(b, &m.ly.m1, &k.m[0], t, i, false);
                    let Tok::A(a) = &m.ly.tok else { unreachable!() };
                    c.attn(b, a, &k.tok, pos0 + t, t, i, pos0 / POOL, seen.is_none());
                }
            }
            if seen.is_none() { return; }
            // the rest for the last token only
            let t = n - 1;
            if th.id == 0 {
                c.mix(b, &m.ly.m2, &k.m[1], t, 1, true);
                c.ask(b, &m.ly.moe, k, t, 1, c.ev[0]);
            }
            th.one(|| cu.wait(c.ev[0]));
            c.far(th, &m.ly.moe, b, cache, hot, L, t, 1, &mut lp);
            if th.id == 0 {
                c.back(k, t, 1, true, false);
                c.comb(t, 1);
                if t > 0 { cu.copy(c.res, c.res + (t * D4 * F) as u64, D4 * F); }
                c.mix(b, &m.head, &c.head[1], 0, 1, false);
                let (d, f) = (md.out.dev, |cnt: usize, y: u64, list: u64| {
                    let d = md.out.dev;
                    cu.go("mv_1_1", cnt.div_ceil(128), 1, 128, &[d.w, d.s, c.qx.q, c.qx.s, 0, 0, y, d.rows as u64, (D / 4) as u64, 128, VOCAB as u64, cnt as u64, list]);
                });
                let _ = d;
                f(DRAFT, c.dl, 0);
                if ns > 0 { f(ns * 16, c.dl + (DRAFT * F) as u64, c.list); }
                cu.fetch(c.h_dl.0, c.dl, DRAFT + ns * 16);
                cu.sync();
            }
        });
        let Some(seen) = seen else { return (0, 0.0) };
        best(unsafe { self.h_dl.sl(0, DRAFT + ns * 16) }, seen)
    }
    /// See `model::commit`.
    pub fn commit(&mut self, md: &Model, st: &mut State, n: usize, kept: usize) {
        if kept < n {
            let (cu, row, to) = (self.cu, (BIG_R * F) as u64, 1 - self.cur);
            cu.here();
            for ri in 0..30 {
                let Tk::R { conv, dt, a, .. } = self.ly[ri / 3 * 4 + ri % 3].tok else { unreachable!() };
                let _ = md;
                let h = |c: usize| self.hist[c] + (ri * 3) as u64 * row;
                let s = |c: usize| self.ssm[c] + (ri * SSM * F) as u64;
                cu.copy(self.big, h(self.cur), 3 * BIG_R * F);
                let x = self.big + 3 * row;
                cu.copy(x, self.log + (ri * SMALL) as u64 * row, kept * BIG_R * F);
                cu.go("recp", kept, 16, 128, &[x, conv, dt, a, self.qk, self.kq, self.val, self.ab]);
                cu.go("delta", 4, 32, 64, &[s(self.cur), s(to), self.qk, self.kq, self.val, self.ab, 0, kept as u64]);
                cu.copy(h(to), self.big + kept as u64 * row, 3 * BIG_R * F);
            }
            st.pos -= n - kept;
        }
        self.cur = 1 - self.cur;
    }
    /// How often an expert was not in memory, and what came from the SSD, since the last call.
    pub fn times(&self) -> String {
        let c = &self.cache;
        let h = self.hot.as_ref().map_or((0, 0), |h| (h.had, h.asked));
        let now = [c.missed, c.asked, c.read(), h.0, h.1];
        let was = self.told.replace(now);
        let [m, a, r, h, k] = std::array::from_fn(|i| now[i] - was[i]);
        format!("experts {m} of {a} not there; {:.1} GB read; the card did {h} of {k}", r as f64 / 1e9)
    }
    /// Row `t` of the streams the last pass left.
    pub fn row(&self, t: usize, o: &mut [f32]) {
        self.cu.here();
        self.cu.sync();
        self.cu.down(&mut o[..D4], self.res + (t * D4 * F) as u64);
    }
    pub fn set_row(&self, o: &[f32]) {
        self.cu.here();
        self.cu.sync();
        self.cu.up(self.res, &o[..D4]);
    }
    /// See `State::save`; here the index keys of the last, unfinished pool too.
    pub fn save(&self, st: &State) -> Saved {
        let cu = self.cu;
        cu.here();
        cu.sync();
        let get = |p: u64, n: usize| { let mut v = vec![0f32; n]; cu.down(&mut v, p); v };
        let ng = (1..=st.pos.min(9)).flat_map(|i| get(self.ring + ((st.pos - i) % KEEP * D4 * F) as u64, D4)).collect();
        let p0 = st.pos / POOL * POOL % KEEP;
        let ir = self.ly.iter().filter_map(|l| if let Tk::A { ir, .. } = l.tok { Some(get(ir + (p0 * 128 * F) as u64, POOL * 128)) } else { None }).flatten().collect();
        Saved { ssm: get(self.ssm[self.cur], 30 * SSM), hist: get(self.hist[self.cur], 90 * BIG_R), ng, ir }
    }
    pub fn load(&mut self, st: &mut State, s: &Saved, pos: usize) {
        let cu = self.cu;
        cu.here();
        cu.sync();
        st.pos = pos;
        st.toks.truncate(pos);
        self.cur = 0;
        cu.up(self.ssm[0], &s.ssm);
        cu.up(self.hist[0], &s.hist);
        for (i, r) in s.ng.chunks_exact(D4).enumerate() { cu.up(self.ring + ((pos - 1 - i) % KEEP * D4 * F) as u64, r); }
        let p0 = pos / POOL * POOL % KEEP;
        let a = self.ly.iter().filter_map(|l| if let Tk::A { ir, .. } = l.tok { Some(ir) } else { None });
        for (ir, r) in a.zip(s.ir.chunks_exact(POOL * 128)) { cu.up(ir + (p0 * 128 * F) as u64, r); }
    }
    /// A picture's rows (see `Tower::see`), in the memory of long passes.
    pub fn see(&mut self, t: &crate::vision::Tower, x: P<f32>, n: usize, cs: &[f32]) -> Option<Vec<f32>> {
        self.cu.here();
        if let Some(h) = &mut self.hot { h.leave(&mut self.cache, self.rows, 0); }
        let s = self.near.as_ref()?.slots;
        crate::gpu::eye::see(self.cu, [(self.res, self.rows * D4 * F), (s, 2 * SLOTS * SLOT)], t, x, n, cs)
    }
    pub fn clear(&mut self, st: &mut State) {
        st.toks.clear();
        st.pos = 0;
        self.cu.here();
        self.cu.sync();
        self.cu.zero(self.ssm[self.cur], 30 * SSM * F);
        self.cu.zero(self.hist[self.cur], 90 * BIG_R * F);
    }
}
/// A layer's experts as their file's records hold them, in the form of `load::experts`.
pub fn far_experts(l: usize) -> Ex {
    let t: &'static Tab = Box::leak(Box::new([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; NE]));
    if l == L { return Ex::R(t); }
    let p = parts(l);
    let k = |bits: usize, rows: usize, cols: usize, stride: usize, off: usize| Kq { bits, rows, cols, stride, p: std::ptr::null_mut(), rs: vec![], tab: Some(t), off };
    let (a, b) = if (3..=32).contains(&l) { (4, 5) } else { (5, 6) };
    Ex::K { gu: k(a, 1024, D, p[0], 0), down: k(b, D, 512, p[2], p[0] + p[1]) }
}
