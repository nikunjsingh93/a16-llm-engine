//! The forward pass, as one parallel region, and the state a sequence leaves behind.
//!
//! Four residual streams go through 40 layers. Each layer is (mix the streams -> DeltaNet, or on every fourth layer
//! sparse attention -> add back) then (mix -> 8 of 256 experts -> add back). An n-gram lookup joins at layer 1.
use crate::attn::*;
use crate::gguf;
use crate::kern::*;
use crate::load::*;
use crate::pool::{Pool, Th};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

#[cfg_attr(gpu, path = "gpu/card.rs")]
#[cfg_attr(not(gpu), path = "nogpu.rs")]
pub mod card;

const NU: usize = 8;
/// the mixers' low rank (256), the 4 scatter weights, padding
const LO: usize = 288;
/// DeltaNet's products: q 2048, k 2048, v 4096, z 4096, beta 32, alpha 32
const BIG_R: usize = 12352;
/// attention's: 16 x (q 256, gate 256), k 512, v 512, index key 128, index query 512
const BIG_A: usize = 9856;
const POOL: usize = 4;
/// the pools of 4 positions a token attends to
const TOP: usize = 512;
const RING: usize = 4096;
/// above this many tokens the batch kernels take over
pub const SMALL: usize = 4;
/// tokens a work item of a matrix product
const IV: usize = 32;
/// tokens a chunk of a long pass
const CHUNK: usize = 512;
const SSM: usize = 32 * 128 * 128;
/// attention layers, the draft block's included
const NA: usize = 11;

/// Token ids from PIC on stand for a picture's rows: PIC + picture * CELLS + row. So a prompt with another picture is
/// another prompt, and nothing read for the first is taken for the second.
pub const PIC: u32 = 1 << 31;
pub const CELLS: u32 = 1 << 12;
/// A picture as the vision tower read it: nx by ny rows of D.
pub struct Pic {
    pub id: u32,
    pub nx: usize,
    pub ny: usize,
    pub rows: Vec<f32>,
    /// the pixels it was read from
    pub of: crate::image::Pixmap,
}
/// Where a picture stands in st.toks: from token `at` on, `n` rows `nx` wide, at positions from `pos` on; the token
/// after it has position `next`.
struct Span {
    at: usize,
    n: usize,
    nx: usize,
    pos: usize,
    next: usize,
}
pub struct State {
    pub pics: Vec<Pic>,
    spans: Vec<Span>,
    pub cap: usize,
    pub toks: Vec<u32>,
    pub pos: usize,
    cur: usize,
    ssm: [P<f32>; 2],
    hist: [P<f32>; 2],
    k: P<u16>,
    v: P<u16>,
    ir: P<f32>,
    ip: P<f32>,
    /// the pools' keys in 8 bits, room for how many, and their rough scores in a pass of few tokens
    ip8: P<i8>,
    ipr: P<Rough>,
    pools: usize,
    look: P<f32>,
    ng: P<f32>,
    /// DeltaNet's inputs in the last revertible pass, to replay a shorter one
    log: P<f32>,
    /// passes are revertible: they write the other copy of the recurrent state, and commit() decides
    pub spec: bool,
}
pub struct Saved {
    ssm: Vec<f32>,
    hist: Vec<f32>,
    ng: Vec<f32>,
    /// (only with a graphics card)
    #[cfg_attr(not(gpu), allow(dead_code))]
    ir: Vec<f32>,
}
impl State {
    pub fn new(cap: usize) -> State {
        let cap = cap.div_ceil(64) * 64;
        let pools = cap / POOL + 2;
        State {
            pics: vec![],
            spans: vec![],
            cap,
            toks: vec![],
            pos: 0,
            cur: 0,
            ssm: [P::new(30 * SSM), P::new(30 * SSM)],
            hist: [P::new(30 * 3 * D4), P::new(30 * 3 * D4)],
            k: P::new(NA * 2 * cap * HD),
            v: P::new(NA * 2 * cap * HD),
            ir: P::new(NA * cap * 128),
            ip: P::new(NA * (cap / POOL + 1) * 128),
            ip8: P::new(NA * pools * 128),
            ipr: P::new(NA * pools),
            pools,
            look: P::new(SMALL * pools),
            ng: P::new(RING * D4),
            log: P::new(30 * SMALL * (D4 + 64)),
            spec: false,
        }
    }
    /// Finds the pictures in st.toks.
    pub fn look(&mut self) {
        self.spans.clear();
        let mut i = 0;
        while let Some(k) = self.toks[i..].iter().position(|&t| t >= PIC) {
            let at = i + k;
            let id = (self.toks[at] - PIC) / CELLS;
            let n = self.toks[at..].iter().take_while(|&&t| t >= PIC && (t - PIC) / CELLS == id).count();
            let p = self.pics.iter().find(|p| p.id == id).expect("a picture that was not read");
            let pos = self.place(at)[0];
            self.spans.push(Span { at, n, nx: p.nx, pos, next: pos + p.nx.max(p.ny) });
            i = at + n;
        }
    }
    /// The position of token p for the rotary embedding: time, height and width. They are all p in a text; in a
    /// picture time stands still, and after it they go on from its longer side.
    fn place(&self, p: usize) -> [usize; 3] {
        match self.spans.iter().rev().find(|s| s.at <= p) {
            None => [p; 3],
            Some(s) if p < s.at + s.n => [s.pos, s.pos + (p - s.at) / s.nx, s.pos + (p - s.at) % s.nx],
            Some(s) => [s.next + p - s.at - s.n; 3],
        }
    }
    /// A copy of what can't be rewound (about 66 MB): the recurrent states, and the n-gram layer's last rows. The rest is
    /// kept by position, so it stays good for as long as the tokens before `pos` do.
    pub fn save(&self) -> Saved {
        let c = self.cur;
        let ng = (1..=self.pos.min(9)).flat_map(|i| unsafe { self.ng.sl((self.pos - i) % RING * D4, D4).to_vec() });
        unsafe { Saved { ssm: self.ssm[c].sl(0, 30 * SSM).to_vec(), hist: self.hist[c].sl(0, 90 * D4).to_vec(), ng: ng.collect(), ir: vec![] } }
    }
    pub fn load(&mut self, s: &Saved, pos: usize) {
        (self.pos, self.cur) = (pos, 0);
        self.toks.truncate(pos);
        unsafe {
            self.ssm[0].sl(0, 30 * SSM).copy_from_slice(&s.ssm);
            self.hist[0].sl(0, 90 * D4).copy_from_slice(&s.hist);
            for (i, r) in s.ng.chunks_exact(D4).enumerate() {
                self.ng.sl((pos - 1 - i) % RING * D4, D4).copy_from_slice(r);
            }
        }
    }
    pub fn clear(&mut self) {
        self.toks.clear();
        self.pos = 0;
        unsafe {
            std::ptr::write_bytes(self.ssm[self.cur].0, 0, 30 * SSM);
            std::ptr::write_bytes(self.hist[self.cur].0, 0, 30 * 3 * D4);
        }
    }
}
#[derive(Clone, Copy)]
/// One int8 plane of activations: plain rows, and (batches) the packed groups of 16 rows.
struct Plane {
    q: P<i8>,
    pk: P<i8>,
    s: P<f32>,
    ps: P<f32>,
    b: P<i32>,
}
impl Plane {
    fn new(n: usize, cols: usize) -> Plane {
        let (m, k) = (n * cols, n * segs(cols));
        // (only ARM's kernels read packed groups)
        let (mp, kp) = if PACKED { (m, k) } else { (1, 1) };
        Plane { q: P::shared(m), pk: P::new(mp), s: P::shared(k), ps: P::new(kp), b: P::shared(m / 16) }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe fn pack(&self, _: usize, _: usize) {}
    #[cfg(target_arch = "aarch64")]
    unsafe fn pack(&self, g: usize, c: usize) {
        let r = std::array::from_fn(|i| self.q.at((g * 16 + i) * c) as *const i8);
        let s = std::array::from_fn(|i| self.s.at((g * 16 + i) * segs(c)) as *const f32);
        unsafe { pack16(&r, c, self.pk.at(g * 16 * c)) }
        unsafe { pack_s(&s, c, self.ps.at(g * 16 * segs(c))) }
    }
}
#[derive(Clone, Copy)]
/// A pass's activations as int8, with a second plane where 8 bits lose too much.
pub struct Q {
    a: Plane,
    two: Option<Plane>,
    cols: usize,
}
impl Q {
    fn new(n: usize, cols: usize, two: bool) -> Q {
        let n = n.div_ceil(16) * 16;
        Q { a: Plane::new(n, cols), two: two.then(|| Plane::new(n, cols)), cols }
    }
    /// The rows from t0 (a multiple of 16) on.
    fn from(&self, t0: usize) -> Q {
        let (c, g) = (self.cols, segs(self.cols));
        let f = |p: &Plane| Plane {
            q: P(p.q.at(t0 * c)),
            pk: if PACKED { P(p.pk.at(t0 * c)) } else { p.pk },
            s: P(p.s.at(t0 * g)),
            ps: if PACKED { P(p.ps.at(t0 * g)) } else { p.ps },
            b: P(p.b.at(t0 * c / 16)),
        };
        Q { a: f(&self.a), two: self.two.as_ref().map(f), cols: c }
    }
    fn vx(&self, t: usize) -> Vx {
        let (c, a) = (self.cols, &self.a);
        let mut v = Vx {
            q: a.q.at(t * c),
            s: a.s.at(t * segs(c)),
            b: a.b.at(t * c / 16),
            q2: std::ptr::null(),
            s2: std::ptr::null(),
            b2: std::ptr::null(),
        };
        if let Some(z) = &self.two {
            (v.q2, v.s2, v.b2) = (z.q.at(t * c), z.s.at(t * segs(c)), z.b.at(t * c / 16));
        }
        v
    }
    /// The vectors from v on, as `mul` takes them.
    #[cfg(target_arch = "x86_64")]
    fn pk(&self, v: usize, n: usize) -> Pk {
        Pk { v: self.vx(v), cols: self.cols, n }
    }
    /// The packed vectors from v (a multiple of 16) on.
    #[cfg(target_arch = "aarch64")]
    fn pk(&self, v: usize, n: usize) -> Pk {
        let (c, a) = (self.cols, &self.a);
        let (p2, xs2) = match &self.two {
            Some(z) => (z.pk.at(v * c) as *const i8, z.ps.at(v * segs(c)) as *const f32),
            None => (std::ptr::null(), std::ptr::null()),
        };
        Pk { p: a.pk.at(v * c), xs: a.ps.at(v * segs(c)), n, p2, xs2 }
    }
    unsafe fn put(&self, t: usize, x: *const f32) {
        let (c, a) = (self.cols, &self.a);
        let (q, s) = (a.q.at(t * c), a.s.at(t * segs(c)));
        unsafe {
            quant(x, c, q, s, Some(a.b.at(t * c / 16)));
            if let Some(z) = &self.two {
                quant2(x, c, q, s, z.q.at(t * c), z.s.at(t * segs(c)), Some(z.b.at(t * c / 16)));
            }
        }
    }
    unsafe fn pack(&self, g: usize) {
        unsafe {
            self.a.pack(g, self.cols);
            if let Some(z) = &self.two {
                z.pack(g, self.cols);
            }
        }
    }
}
#[derive(Clone)]
struct Job {
    e: usize,
    /// the pairs (token x 8 + choice; the shared expert's after all of them)
    tk: Vec<u32>,
    p0: usize,
}
#[derive(Clone)]
pub struct Buf {
    pub nmax: usize,
    pub res: P<f32>,
    xn: P<f32>,
    q4: Q,
    ql: Q,
    qx: Q,
    qa: Q,
    qd: Q,
    /// the draft block's input, four rows a token
    qe: Q,
    /// for a graphics chip beside the processor: the experts' work between their halves, a slot for a token with one of its
    /// experts; the slots' pairs; what the chip's groups do
    #[cfg(gpu)]
    cg: P<f32>,
    #[cfg(gpu)]
    cq: Q,
    #[cfg(gpu)]
    cl: P<u32>,
    #[cfg(gpu)]
    ct: P<[u32; 4]>,
    /// without a card: the experts in memory, if some stay on the SSD
    #[cfg(gpu)]
    pub far: Option<P<crate::gpu::cache::Cache>>,
    /// draft logits
    dl: P<f32>,
    lo: P<f32>,
    mix: P<f32>,
    big: P<f32>,
    att: P<f32>,
    out: P<f32>,
    pair: P<f32>,
    gu: P<f32>,
    lg: P<f32>,
    sel: P<u32>,
    nsel: P<u32>,
    /// attention for few tokens: packed queries and weights, positions, how many
    aw: P<f32>,
    ap: P<u32>,
    np: P<u32>,
    /// the index queries in 8 bits
    iq8: P<i8>,
    iqr: P<Rough>,
    route: P<(u32, f32)>,
    sg: P<f32>,
    jobs: P<Vec<Job>>,
    /// what is left of each job's first half (passes of few tokens)
    left: &'static [AtomicU32; SMALL * 9],
    pub logits: P<f32>,
    emb: P<f32>,
    key: P<f32>,
    /// DeltaNet's prepared keys and queries, a chunk's
    kb: P<f32>,
    val: P<f32>,
    pub prof: &'static [AtomicU64; 17],
}
impl Buf {
    pub fn new(nmax: usize) -> Buf {
        let n = nmax.div_ceil(32) * 32;
        let two: u32 = std::env::var("TWO").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
        let jobs = P::new(1);
        unsafe { std::ptr::write(jobs.0, Vec::new()) };
        #[cfg(gpu)]
        let c = if chip(n).is_some() { n * 9 } else { 1 };
        Buf {
            nmax: n,
            #[cfg(gpu)]
            cg: P::shared(c * 1024),
            #[cfg(gpu)]
            cq: Q::new(c, 512, two & 4 != 0),
            #[cfg(gpu)]
            cl: P::shared(c),
            #[cfg(gpu)]
            ct: P::shared(c * 6),
            #[cfg(gpu)]
            far: None,
            res: P::shared(n * D4),
            xn: P::shared(n * D4),
            q4: Q::new(n, D4, false),
            ql: Q::new(n, 256, two & 1 != 0),
            qx: Q::new(n, D, false),
            qa: Q::new(n, 2 * D, two & 2 != 0),
            qd: Q::new(SMALL * 9, 512, two & 4 != 0),
            qe: Q::new(n * 4, 2 * D, false),
            dl: P::new(VOCAB),
            lo: P::shared(n * LO),
            mix: P::shared(n * D),
            big: P::shared(n * BIG_R),
            att: P::new(n * 2 * D),
            out: P::shared(n * D),
            pair: P::shared(n * 9 * D),
            gu: P::new(SMALL * 9 * 1024),
            lg: P::new(n * NE),
            sel: P::new(n * TOP),
            nsel: P::new(n),
            aw: P::new(SMALL * 2 * (HD * 8 + (TOP + 1) * POOL * 8)),
            ap: P::new(SMALL * (TOP + 1) * POOL),
            np: P::new(SMALL),
            iq8: P::new(n * 512),
            iqr: P::new(n),
            route: P::new(n * NU),
            sg: P::new(n),
            jobs,
            left: Box::leak(Box::new([const { AtomicU32::new(0) }; SMALL * 9])),
            logits: P::new(VOCAB * SMALL),
            emb: P::new(n * D),
            key: P::shared(n * D4),
            kb: P::new(CHUNK.div_ceil(16) * 16 * crate::delta::KB),
            val: P::shared(n * D),
            prof: Box::leak(Box::default()),
        }
    }
    /// The same buffers, with a pass's token t0 (a multiple of 16) as the first: the streams, the blocks' inputs and
    /// outputs and the scatter weights move on; the rest is scratch that chunks of tokens use in turn.
    fn from(&self, t0: usize) -> Buf {
        let mut b = self.clone();
        b.res = P(self.res.at(t0 * D4));
        b.mix = P(self.mix.at(t0 * D));
        b.out = P(self.out.at(t0 * D));
        b.lo = P(self.lo.at(t0 * LO));
        b.qx = self.qx.from(t0);
        b
    }
}
pub const PROF: [&str; 17] = [
    "mix:norm", "mix:down", "mix:up", "rec:in", "rec:state", "rec:out", "attn", "router", "experts", "combine", "ngram",
    "head", "att:in", "att:keys", "att:pools", "att:core", "card",
];
struct Lap<'a> {
    t: std::time::Instant,
    b: &'a Buf,
    on: bool,
}
impl Lap<'_> {
    fn lap(&mut self, i: usize) {
        if self.on {
            let n = std::time::Instant::now();
            self.b.prof[i].fetch_add((n - self.t).as_nanos() as u64, Relaxed);
            self.t = n;
        }
    }
}

thread_local! { static SCR: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) }; }
thread_local! { static BEST: std::cell::RefCell<Best<TOP>> = std::cell::RefCell::new(Best::new()); }
/// This thread's scratch space (64-byte aligned).
pub fn scratch<R>(bytes: usize, f: impl FnOnce(*mut u8) -> R) -> R {
    SCR.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() < bytes + 64 {
            s.resize(bytes + 64, 0);
        }
        let p = s.as_mut_ptr();
        f(p.wrapping_add(p.align_offset(64)))
    })
}

/// Groups of tokens as work items: 16 at a time in a batch, one at a time otherwise.
fn groups(n: usize) -> (usize, usize) {
    if n > SMALL { (n.div_ceil(16), 16) } else { (n, 1) }
}
fn pan(w: &W8) -> Pan {
    Pan { p: w.p, cols: w.cols, rs: w.rs.as_ptr() }
}

/// Whether a graphics chip beside the processor works on passes this long.
#[cfg(gpu)]
fn chip(n: usize) -> Option<&'static crate::radeon::vk::Vk> {
    if n < 32 { None } else { crate::radeon::vk::vk() }
}
/// Gives that chip the first of a product's `all` parts, a multiple of `step`: says how many. The processor does the others
/// next, calls `look` now and then, and then `join`.
#[cfg(gpu)]
fn share(th: &Th, w: &W8, n: usize, all: usize, step: usize, go: impl FnOnce(&crate::radeon::vk::Vk, usize)) -> usize {
    let Some(v) = chip(n) else { return 0 };
    if th.id == 0 {
        v.split((w.rows, w.cols, n.next_multiple_of(64)), all, step);
    }
    th.barrier();
    let k = v.cut();
    if th.id == 0 {
        go(v, k);
    }
    k
}
#[cfg(gpu)]
fn look(th: &Th, n: usize) {
    if th.id == 0 && let Some(v) = chip(n) {
        v.look();
    }
}
#[cfg(gpu)]
fn join(th: &Th, n: usize) {
    if let Some(v) = chip(n) {
        th.one(|| v.join());
    }
}
/// What the chip's programs need: y's row r of token t lies at r / 64 ya + t yb + r % 64.
#[cfg(gpu)]
fn args(v: &crate::radeon::vk::Vk, w: &W8, x: &Q, n: usize, y: P<f32>, ya: usize, yb: usize, xn: P<f32>) -> crate::radeon::vk::Args {
    let (p, two) = (v.at(w.p), x.two.as_ref());
    crate::radeon::vk::Args {
        w: p,
        rs: p + (w.padded() * w.cols) as u64,
        x: v.at(x.a.q.0),
        s: v.at(x.a.s.0),
        x2: two.map_or(0, |z| v.at(z.q.0)),
        s2: two.map_or(0, |z| v.at(z.s.0)),
        y: v.at(y.0),
        xn: v.at(xn.0),
        cols: w.cols as u32,
        n: n as u32,
        ya: ya as u32,
        yb: yb as u32,
        two: two.is_some() as u32,
    }
}
#[cfg(not(gpu))]
fn look(_: &Th, _: usize) {}
#[cfg(not(gpu))]
fn join(_: &Th, _: usize) {}
/// A whole product's rows of 64 that the chip does, and then is at.
#[allow(unused_variables)]
fn share_rows(th: &Th, w: &W8, x: &Q, n: usize, y: P<f32>, ya: usize, yb: usize) -> usize {
    #[cfg(gpu)]
    return share(th, w, n, w.padded() / 64, 1, |v, k| {
        v.go(crate::radeon::vk::Prog::Mul, k, n.div_ceil(64), &args(v, w, x, n, y, ya, yb, P(std::ptr::null_mut())))
    });
    #[cfg(not(gpu))]
    0
}

/// y[t] = w x[t] for all tokens, then a barrier.
fn matmul(th: &Th, w: &W8, x: &Q, n: usize, y: P<f32>, stride: usize) {
    if n <= SMALL {
        let v: [Vx; SMALL] = std::array::from_fn(|t| x.vx(t.min(n - 1)));
        let o: [*mut f32; SMALL] = std::array::from_fn(|t| y.at(t * stride));
        let pn = w.padded() / 16;
        let c = (131072 / (16 * w.cols)).clamp(1, pn);
        th.each(pn.div_ceil(c), |i| unsafe { w8_vec(w, i * c, (i * c + c).min(pn), &v[..n], &o[..n]) });
    } else {
        // items small enough (a few million products) that no thread is waited for long
        let c = if w.cols <= 512 { 256 } else if w.cols <= 2048 { 64 } else { 32 };
        let r0 = share_rows(th, w, x, n, y, 64, stride) * 64;
        let (nr, nv) = ((w.padded() - r0).div_ceil(c), n.div_ceil(IV));
        th.each(nr * nv, |i| unsafe {
            look(th, n);
            let (r, v) = (r0 + i / nv * c, i % nv * IV);
            let k = x.pk(v, (n - v).min(IV));
            mul(th.sme, pan(w), r, (r + c).min(w.padded()), k, y.at(v * stride + r), stride);
        });
        join(th, n);
    }
}
/// res += out x scatter weights (the last block's, still in lo).
unsafe fn combine(b: &Buf, t: usize) {
    unsafe {
        for s in 0..4 {
            let w = 2.0 * sigmoid(*b.lo.at(t * LO + 256 + s) * 0.25);
            axpy(b.res.at(t * D4 + s * D), w, b.out.at(t * D), D);
        }
    }
}
/// Adds the last block's output to the streams, then mixes them into the next block's input: b.mix, and int8 in b.qx.
fn mix(th: &Th, m: &Mixer, b: &Buf, a: usize, n: usize, add: bool, lp: &mut Lap) {
    let (ng, gs) = groups(n);
    th.each(ng, |g| unsafe {
        for t in g * gs..(g * gs + gs).min(n) {
            if add {
                combine(b, t);
            }
            for s in 0..4 {
                rms(b.xn.at(t * D4 + s * D), b.res.at((a + t) * D4 + s * D), m.norm.as_ptr().add(s * D), D);
            }
            b.q4.put(t, b.xn.at(t * D4));
        }
        if gs > 1 {
            b.q4.pack(g);
        }
    });
    lp.lap(0);
    matmul(th, &m.down, &b.q4, n, b.lo, LO);
    lp.lap(1);
    th.each(ng, |g| unsafe {
        for t in g * gs..(g * gs + gs).min(n) {
            silu(b.lo.at(t * LO), 256, 0.25);
            b.ql.put(t, b.lo.at(t * LO));
        }
        if gs > 1 {
            b.ql.pack(g);
        }
    });
    // the gates and the gated mean together, w positions of the four streams an item
    let step = |t: usize, c: usize, w: usize, gp: *const f32| unsafe {
        gate4(b.xn.at(t * D4 + c), D, gp, w, b.mix.at(t * D + c), w);
    };
    if n <= SMALL {
        let v: [Vx; SMALL] = std::array::from_fn(|t| b.ql.vx(t.min(n - 1)));
        const W: usize = 128;
        th.each(D / W, |i| {
            scratch(n * W * 16, |s| unsafe {
                let s = s as *mut f32;
                for k in 0..4 {
                    let r = k * D + i * W;
                    let o: [*mut f32; SMALL] =
                        std::array::from_fn(|t| s.wrapping_add((t * 4 + k) * W).wrapping_sub(r));
                    w8_vec(&m.up, r / 16, r / 16 + W / 16, &v[..n], &o[..n]);
                }
                for t in 0..n {
                    step(t, i * W, W, s.add(t * 4 * W));
                }
            })
        });
    } else {
        // (a chip's share ends at a multiple of 64 positions; else these are 512 wide)
        #[allow(unused_mut)]
        let (mut c0, mut w) = (0, 512);
        #[cfg(gpu)]
        if chip(n).is_some() {
            c0 = 16 * share(th, &m.up, n, D / 16, 4, |v, k| {
                v.go(crate::radeon::vk::Prog::Up, k, n.div_ceil(64), &args(v, &m.up, &b.ql, n, b.mix, 0, 0, b.xn))
            });
            w = 64;
        }
        let nc = (D - c0) / w;
        th.each(n.div_ceil(32) * nc, |i| {
            look(th, n);
            scratch(32 * 4 * w * 4, |s| unsafe {
                let (v, c, s) = (i / nc * 32, c0 + i % nc * w, s as *mut f32);
                let k = (n - v).min(32);
                for q in 0..4 {
                    let x = b.ql.pk(v, k);
                    mul(th.sme, pan(&m.up), q * D + c, q * D + c + w, x, s.add(q * w), 4 * w);
                }
                for t in 0..k {
                    step(v + t, c, w, s.add(t * 4 * w));
                }
            })
        });
        join(th, n);
    }
    th.each(ng, |g| unsafe {
        for t in g * gs..(g * gs + gs).min(n) {
            b.qx.put(t, b.mix.at(t * D));
        }
        if gs > 1 {
            b.qx.pack(g);
        }
    });
    lp.lap(2);
}

/// The recurrence of value head h, rows r0..r0 + rows of its state, over n tokens: x gives a token's q k v row, ba its
/// betas and alphas, o where its output goes. The state is read from st.0 and left in st.1.
#[allow(clippy::too_many_arguments)]
unsafe fn rec_head(
    r: &Rec,
    st: (P<f32>, P<f32>),
    hist: P<f32>,
    h: usize,
    r0: usize,
    rows: usize,
    n: usize,
    x: impl Fn(usize) -> *const f32,
    ba: impl Fn(usize) -> *const f32,
    o: impl Fn(usize) -> *mut f32,
) {
    unsafe {
        let kh = h % 16;
        // token t's causal convolution over the channels from c0, then SiLU
        let conv = |t: usize, c0: usize, nc: usize, y: *mut f32| {
            let row = |i: usize| {
                if t + i < 3 { hist.at((t + i) * D4 + c0) as *const f32 } else { x(t + i - 3).add(c0) }
            };
            taps4([row(0), row(1), row(2), row(3)], r.conv.as_ptr().add(c0), D4, y, nc);
        };
        let (mut q, mut k, mut v) = ([0f32; 128], [0f32; 128], [0f32; 128]);
        let mut src = st.0.at(h * 16384 + r0 * 128);
        let dst = st.1.at(h * 16384 + r0 * 128);
        for t in 0..n {
            for (y, c0) in [(&mut q, kh * 128), (&mut k, D + kh * 128)] {
                conv(t, c0, 128, y.as_mut_ptr());
                let i = 1.0 / (dot(y.as_ptr(), y.as_ptr(), 128) + 1e-6).sqrt();
                for e in y.iter_mut() {
                    *e *= i;
                }
            }
            conv(t, 2 * D + h * 128 + r0, rows, v.as_mut_ptr());
            let (be, al) = (*ba(t).add(h), *ba(t).add(32 + h) + r.dt[h]);
            let sp = if al > 20.0 { al } else { al.exp().ln_1p() };
            let al = (sp * r.a[h]).exp();
            delta(src, dst, rows, q.as_ptr(), k.as_ptr(), v.as_ptr(), al, sigmoid(be), o(t));
            src = dst;
        }
    }
}
/// The convolution window after n more rows.
unsafe fn shift_hist(h0: P<f32>, h1: P<f32>, n: usize, x: impl Fn(usize) -> *const f32) {
    unsafe {
        for i in 0..3 {
            let s = if n + i < 3 { h0.at((n + i) * D4) as *const f32 } else { x(n + i - 3) };
            std::ptr::copy(s, h1.at(i * D4), D4);
        }
    }
}
/// DeltaNet over a chunk of tokens. The products lie as [64 rows][token][64], so a head's values are side by side.
fn rec_batch(th: &Th, r: &Rec, b: &Buf, st: &State, ri: usize, n: usize, lp: &mut Lap) {
    use crate::delta::*;
    let w = &r.qkvz;
    let nv = n.div_ceil(IV);
    let c0 = share_rows(th, w, &b.qx, n, b.big, n * 64, 64);
    th.each((w.padded() / 64 - c0) * nv, |i| unsafe {
        look(th, n);
        let (c, v) = (c0 + i / nv, i % nv * IV);
        let x = b.qx.pk(v, (n - v).min(IV));
        mul(th.sme, pan(w), c * 64, c * 64 + 64, x, b.big.at((c * n + v) * 64), 64);
    });
    join(th, n);
    lp.lap(3);
    let (cur, to) = (st.cur, if st.spec { 1 - st.cur } else { st.cur });
    let (s0, s1) = (st.ssm[cur].at(ri * SSM), st.ssm[to].at(ri * SSM));
    let (h0, h1) = (P(st.hist[cur].at(ri * 3 * D4)), P(st.hist[to].at(ri * 3 * D4)));
    // channels c 64.. of every token, and the convolution's rows before the chunk
    let seg = |c: usize| b.big.at(c * n * 64) as *const f32;
    let conv = |c: usize, t: usize, y: *mut f32| unsafe {
        let h = std::array::from_fn(|i| h0.at(i * D4 + c * 64) as *const f32);
        conv64(t, seg(c), h, std::array::from_fn(|k| r.conv.as_ptr().add(k * D4 + c * 64)), y)
    };
    let nb = n.div_ceil(B);
    th.each(16 * nb, |i| unsafe {
        let (h, t0) = (i % 16, i / 16 * B);
        let m = (n - t0).min(B);
        let (mut q, mut k) = ([0f32; B * 128], [0f32; B * 128]);
        for t in 0..m {
            for j in 0..2 {
                conv(h * 2 + j, t0 + t, q.as_mut_ptr().add(t * 128 + j * 64));
                conv(32 + h * 2 + j, t0 + t, k.as_mut_ptr().add(t * 128 + j * 64));
            }
        }
        keys(q.as_mut_ptr(), k.as_mut_ptr(), m, b.kb.at((h * nb + i / 16) * KB));
    });
    th.each(64, |i| unsafe {
        let h = i / 2;
        let d = s1.add(i * 64 * 128);
        let mut s = s0.add(i * 64 * 128) as *const f32;
        for bi in 0..nb {
            let (t0, m) = (bi * B, (n - bi * B).min(B));
            let mut v = [0f32; B * 64];
            for t in 0..m {
                conv(64 + i, t0 + t, v.as_mut_ptr().add(t * 64));
            }
            let (be, al) = gates(seg(192).add(t0 * 64), h, r.dt[h], r.a[h], m);
            let kb = b.kb.at((h % 16 * nb + bi) * KB);
            block(s, d, kb, v.as_ptr(), &be, &al, m, b.att.at((i * n + t0) * 64));
            s = d;
        }
    });
    th.each(n.div_ceil(16) + 1, |g| unsafe {
        if g == n.div_ceil(16) {
            for c in 0..128 {
                let mut x = [0f32; 3 * 64];
                for i in 0..3 {
                    let s = if n + i < 3 { h0.at((n + i) * D4 + c * 64) } else { seg(c).add((n + i - 3) * 64) as *mut f32 };
                    std::ptr::copy_nonoverlapping(s, x.as_mut_ptr().add(i * 64), 64);
                }
                for i in 0..3 {
                    std::ptr::copy_nonoverlapping(x.as_ptr().add(i * 64), h1.at(i * D4 + c * 64), 64);
                }
            }
            return;
        }
        let mut o = [0f32; 2 * D];
        for t in g * 16..(g * 16 + 16).min(n) {
            let o = o.as_mut_ptr();
            for h in 0..32 {
                let y = o.add(h * 128);
                std::ptr::copy_nonoverlapping(b.att.at((h * 2 * n + t) * 64), y, 64);
                std::ptr::copy_nonoverlapping(b.att.at(((h * 2 + 1) * n + t) * 64), y.add(64), 64);
                rms(y, y, r.norm.as_ptr(), 128);
                sig_mul(y, seg(128 + h * 2).add(t * 64), 64);
                sig_mul(y.add(64), seg(129 + h * 2).add(t * 64), 64);
            }
            b.qa.put(t, o);
        }
        b.qa.pack(g);
    });
    lp.lap(4);
    matmul(th, &r.out, &b.qa, n, b.out, D);
    lp.lap(5);
}
fn rec(th: &Th, r: &Rec, b: &Buf, st: &State, ri: usize, n: usize, lp: &mut Lap) {
    if n > SMALL {
        return rec_batch(th, r, b, st, ri, n, lp);
    }
    matmul(th, &r.qkvz, &b.qx, n, b.big, BIG_R);
    lp.lap(3);
    let (cur, to) = (st.cur, if st.spec { 1 - st.cur } else { st.cur });
    let ssm = (P(st.ssm[cur].at(ri * SSM)), P(st.ssm[to].at(ri * SSM)));
    let (h0, h1) = (P(st.hist[cur].at(ri * 3 * D4)), P(st.hist[to].at(ri * 3 * D4)));
    let half = if n > SMALL { 2 } else { 1 };
    let row = |t: usize| b.big.at(t * BIG_R) as *const f32;
    th.each(32 * half, |i| unsafe {
        let (h, r0) = (i / half, i % half * 64);
        let o = |t: usize| b.att.at(t * 2 * D + h * 128 + r0);
        rec_head(r, ssm, h0, h, r0, 128 / half, n, row, |t| row(t).wrapping_add(12288), o);
    });
    let (ng, gs) = groups(n);
    th.each(ng + 1, |g| unsafe {
        if g == ng {
            if st.spec {
                for t in 0..n {
                    let l = st.log.at((ri * SMALL + t) * (D4 + 64));
                    std::ptr::copy_nonoverlapping(row(t), l, D4);
                    std::ptr::copy_nonoverlapping(row(t).add(12288), l.add(D4), 64);
                }
            }
            shift_hist(h0, h1, n, row);
            return;
        }
        for t in g * gs..(g * gs + gs).min(n) {
            let o = b.att.at(t * 2 * D);
            for h in 0..32 {
                rms(o.add(h * 128), o.add(h * 128), r.norm.as_ptr(), 128);
            }
            sig_mul(o, row(t).add(D4), 2 * D);
            b.qa.put(t, o);
        }
        if gs > 1 {
            b.qa.pack(g);
        }
    });
    lp.lap(4);
    matmul(th, &r.out, &b.qa, n, b.out, D);
    lp.lap(5);
}

type Cs = ([f32; 32], [f32; 32]);
unsafe fn rope(v: *mut f32, cs: &Cs) {
    unsafe {
        for i in 0..32 {
            let (a, b) = (*v.add(i), *v.add(i + 32));
            *v.add(i) = a * cs.0[i] - b * cs.1[i];
            *v.add(i + 32) = a * cs.1[i] + b * cs.0[i];
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn attn(
    th: &Th,
    md: &Model,
    a: &Att,
    b: &Buf,
    st: &State,
    ai: usize,
    pos0: usize,
    n: usize,
    fill: bool,
    lp: &mut Lap,
) {
    matmul(th, &a.qkv, &b.qx, n, b.big, BIG_A);
    lp.lap(12);
    let cap = st.cap;
    let (kc, vc) = (P(st.k.at(ai * 2 * cap * HD)), P(st.v.at(ai * 2 * cap * HD)));
    let (ir, ip) = (P(st.ir.at(ai * cap * 128)), P(st.ip.at(ai * (cap / POOL + 1) * 128)));
    let cs = |p: usize| -> Cs {
        // (11 pairs turn with the time, 11 with the height and 10 with the width)
        let p = st.place(p);
        let t: [f32; 32] = std::array::from_fn(|i| p[i / 11] as f32 * md.freq[i]);
        (t.map(f32::cos), t.map(f32::sin))
    };
    let (ng, gs) = groups(n);
    th.each(ng, |g| unsafe {
        for t in g * gs..(g * gs + gs).min(n) {
            let (x, p) = (b.big.at(t * BIG_A), pos0 + t);
            let r = cs(p);
            for h in 0..16 {
                let q = x.add(h * 512);
                rms(q, q, a.qn.as_ptr(), HD);
                rope(q, &r);
            }
            for h in 0..2 {
                let k = x.add(8192 + h * HD);
                rms(k, k, a.kn.as_ptr(), HD);
                rope(k, &r);
                to_f16(kc.at((h * cap + p) * HD), k, HD);
                to_f16(vc.at((h * cap + p) * HD), x.add(8704 + h * HD), HD);
            }
            std::ptr::copy_nonoverlapping(x.add(9216), ir.at(p * 128), 128);
        }
    });
    th.one(|| unsafe {
        for pl in pos0 / POOL..(pos0 + n) / POOL {
            let mut s = [0f32; 128];
            for i in 0..POOL {
                for (s, x) in s.iter_mut().zip(ir.sl((pl * POOL + i) * 128, 128)) {
                    *s += *x * 0.25;
                }
            }
            rms(ip.at(pl * 128), s.as_ptr(), a.ikn.as_ptr(), 128);
            rope(ip.at(pl * 128), &cs(pl * POOL));
            let o = st.ip8.at(ai * st.pools * 128);
            *st.ipr.at(ai * st.pools + pl) = rough(ip.at(pl * 128), 128, |c, x| *o.add(paired(pl, c)) = x);
        }
    });
    if fill {
        return;
    }
    lp.lap(13);
    // each token picks its 512 best pools
    let np = |t: usize| (pos0 + t + 1) / POOL;
    let iq = |t: usize| b.big.at(t * BIG_A + 9344);
    let turn = |t: usize| unsafe {
        let r = cs(pos0 + t);
        for h in 0..4 {
            rms(iq(t).add(h * 128), iq(t).add(h * 128), a.iqn.as_ptr(), 128);
            rope(iq(t).add(h * 128), &r);
        }
        *b.iqr.at(t) = rough(iq(t), 512, |i, x| *b.iq8.at(t * 512 + paired(i / 128, i % 128)) = x);
    };
    let picked = |t: usize, k: &[u64]| unsafe {
        let sel = b.sel.sl(t * TOP, TOP);
        for (o, k) in sel.iter_mut().zip(k) {
            *o = *k as u32;
        }
        sel.sort_unstable();
    };
    th.each(n, |t| unsafe {
        *b.nsel.at(t) = np(t).min(TOP) as u32;
        if np(t) <= TOP {
            for (i, s) in b.sel.sl(t * TOP, np(t)).iter_mut().enumerate() {
                *s = i as u32;
            }
        } else {
            turn(t);
        }
    });
    let most = np(n - 1);
    if most > TOP {
        // The pools' keys outgrow the caches in a long chat. So tokens go over them together, a few pools at a time, and
        // first in 8 bits; `pick` then scores exactly those that may be among the best.
        let (i8s, ir) = (P(st.ip8.at(ai * st.pools * 128)), unsafe { st.ipr.sl(ai * st.pools, most) as &[Rough] });
        const TILE: usize = 64;
        let look = |t: usize, p: usize, o: *mut f32| unsafe {
            if p < np(t) {
                rough_scores(b.iq8.at(t * 512), (*b.iqr.at(t)).s, i8s.at(p * 128), &ir[p..np(t).min(p + TILE)], o.add(p));
            }
        };
        let choose = |t: usize, f: *mut f32| {
            BEST.with_borrow_mut(|best| unsafe {
                pick(best, iq(t), *b.iqr.at(t), ip.0, &ir[..np(t)], std::slice::from_raw_parts(f, np(t)));
                picked(t, &best.k);
            })
        };
        if n > SMALL {
            const G: usize = 8;
            th.each(n.div_ceil(G), |g| {
                let t0 = (g * G..n).find(|&t| np(t) > TOP).unwrap_or(n);
                let ts = t0..(g * G + G).min(n);
                scratch(G * most * 4, |s| {
                    let f = |t: usize| (s as *mut f32).wrapping_add(t % G * most);
                    for p in (0..most).step_by(TILE) {
                        ts.clone().for_each(|t| look(t, p, f(t)));
                    }
                    ts.for_each(|t| choose(t, f(t)));
                })
            });
        } else {
            // few tokens: the first look in parts
            const PART: usize = 16 * TILE;
            let f = |t: usize| st.look.at(t * st.pools);
            th.each(most.div_ceil(PART), |i| {
                for p in (i * PART..(i * PART + PART).min(most)).step_by(TILE) {
                    (0..n).filter(|&t| np(t) > TOP).for_each(|t| look(t, p, f(t)));
                }
            });
            th.each(n, |t| {
                if np(t) > TOP {
                    choose(t, f(t));
                }
            });
        }
    }
    lp.lap(14);
    // the positions a token attends to: its pools', then those after the last whole pool
    const PM: usize = TOP * POOL + POOL;
    let list = |t: usize, o: &mut [u32; PM]| -> usize {
        let (p, np) = (pos0 + t + 1, unsafe { *b.nsel.at(t) } as usize);
        for (i, &s) in unsafe { b.sel.sl(t * TOP, np) }.iter().enumerate() {
            for j in 0..POOL {
                o[i * POOL + j] = s * POOL as u32 + j as u32;
            }
        }
        for q in p / POOL * POOL..p {
            o[np * POOL + q % POOL] = q as u32;
        }
        np * POOL + p % POOL
    };
    let head = |t: usize, kh: usize| b.big.at(t * BIG_A + kh * 8 * 512) as *const f32;
    if n > SMALL {
        th.each(n * 2, |i| {
            scratch((PM + HD) * 8 * 4, |s| unsafe {
                let (t, kh, q) = (i / 2, i % 2, s as *mut f32);
                let w = q.add(HD * 8);
                let mut ps = [0u32; PM];
                let np = list(t, &mut ps);
                pack_q(head(t, kh), 512, q);
                scores(kc.at(kh * cap * HD), &ps[..np], q, w);
                softmax(w, np);
                values(vc.at(kh * cap * HD), &ps[..np], w, 0, HD, b.att.at(t * 2 * D + kh * 8 * HD));
            })
        });
    } else {
        // few tokens: each one's work in parts
        const PP: usize = 128;
        const QS: usize = HD * 8;
        let at = |t: usize, kh: usize| b.aw.at((t * 2 + kh) * (QS + PM * 8));
        let pos = |t: usize| unsafe { &mut *(b.ap.at(t * PM) as *mut [u32; PM]) };
        th.each(n * 2, |i| unsafe {
            pack_q(head(i / 2, i % 2), 512, at(i / 2, i % 2));
            if i % 2 == 0 {
                *b.np.at(i / 2) = list(i / 2, pos(i / 2)) as u32;
            }
        });
        let np = |t: usize| unsafe { *b.np.at(t) } as usize;
        // (the last token need not have the most: past TOP pools a token has those and 0 to 3 positions)
        let parts = (0..n).map(np).max().unwrap().div_ceil(PP);
        let left = &b.left[..n * 2];
        if th.id == 0 {
            left.iter().for_each(|l| l.store(parts as u32, Relaxed));
        }
        th.barrier();
        // the scores by ranges of positions, then the sums by ranges of channels
        let (a, c) = (n * 2 * parts, HD / 32);
        th.each(a + n * 2 * c, |i| unsafe {
            if i < a {
                let (j, r) = (i / parts, i % parts * PP);
                let (t, kh, q) = (j / 2, j % 2, at(j / 2, j % 2));
                let r1 = (r + PP).min(np(t));
                if r < r1 {
                    scores(kc.at(kh * cap * HD), &pos(t)[r..r1], q, q.add(QS + r * 8));
                }
                if left[j].fetch_sub(1, AcqRel) == 1 {
                    softmax(q.add(QS), np(t));
                    left[j].store(u32::MAX, Release);
                }
            } else {
                let (j, c) = ((i - a) / c, (i - a) % c * 32);
                while left[j].load(Acquire) != u32::MAX {
                    std::hint::spin_loop();
                }
                let (t, kh) = (j / 2, j % 2);
                let o = b.att.at(t * 2 * D + kh * 8 * HD);
                values(vc.at(kh * cap * HD), &pos(t)[..np(t)], at(t, kh).add(QS), c, c + 32, o);
            }
        });
    }
    lp.lap(15);
    th.each(ng, |g| unsafe {
        for t in g * gs..(g * gs + gs).min(n) {
            for h in 0..16 {
                sig_mul(b.att.at(t * 2 * D + h * HD), b.big.at(t * BIG_A + h * 512 + 256), HD);
            }
            b.qa.put(t, b.att.at(t * 2 * D));
        }
        if gs > 1 {
            b.qa.pack(g);
        }
    });
    matmul(th, &a.out, &b.qa, n, b.out, D);
    lp.lap(6);
}

/// The router's products for each token and expert.
fn route(th: &Th, m: &Moe, b: &Buf, n: usize) {
    let gs = if n > SMALL { 8 } else { SMALL };
    th.each(n.div_ceil(gs) * 16, |i| unsafe {
        let (t, e) = (i / 16 * gs, i % 16 * 16);
        gemm(m.router.as_ptr(), D, e, e + 16, b.mix.at(t * D), (n - t).min(gs), b.lg.at(t * NE), NE);
    });
}
/// The experts with the largest products, in their order, and their weights.
fn eight(l: &[f32]) -> [(u32, f32); NU] {
    let mut id: [u32; NE] = std::array::from_fn(|i| i as u32);
    id.select_nth_unstable_by(NU - 1, |a, b| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b)));
    id[..NU].sort_unstable();
    let mx = id[..NU].iter().fold(f32::MIN, |m, &e| m.max(l[e as usize]));
    let ex: [f32; NU] = std::array::from_fn(|i| (l[id[i] as usize] - mx).exp());
    let s: f32 = ex.iter().sum();
    std::array::from_fn(|i| (id[i], ex[i] / s))
}
/// Picks each token's experts and groups the work by expert; the shared expert is one of them if `shared`.
fn rank(th: &Th, m: &Moe, b: &Buf, n: usize, shared: bool) {
    th.each(n, |t| unsafe {
        b.route.sl(t * NU, NU).copy_from_slice(&eight(b.lg.sl(t * NE, NE)));
        if shared {
            *b.sg.at(t) = sigmoid(dot(m.sgate.as_ptr(), b.mix.at(t * D), D));
        }
    });
    th.one(|| unsafe {
        let j = &mut b.jobs.sl(0, 1)[0];
        if n <= SMALL {
            // few pairs: grouped by expert in place, without allocating
            let mut k = 0;
            let mut add = |e: usize, p: usize, new: bool, k: &mut usize| {
                if new {
                    if *k == j.len() {
                        j.push(Job { e, tk: Vec::with_capacity(SMALL), p0: 0 });
                    }
                    j[*k].e = e;
                    j[*k].tk.clear();
                    *k += 1;
                }
                j[*k - 1].tk.push(p as u32);
            };
            let mut id: [(u32, u32); SMALL * NU] = [(u32::MAX, 0); SMALL * NU];
            for p in 0..n * NU {
                id[p] = ((*b.route.at(p)).0, p as u32);
            }
            id[..n * NU].sort_unstable();
            for i in 0..n * NU {
                add(id[i].0 as usize, id[i].1 as usize, i == 0 || id[i].0 != id[i - 1].0, &mut k);
            }
            for t in 0..if shared { n } else { 0 } {
                add(NE, n * NU + t, t == 0, &mut k);
            }
            j.truncate(k);
            let mut p = 0;
            for j in j.iter_mut() {
                j.p0 = p;
                p += j.tk.len();
            }
            return;
        }
        j.clear();
        let mut by: Vec<Vec<u32>> = vec![vec![]; NE];
        for p in 0..n * NU {
            by[(*b.route.at(p)).0 as usize].push(p as u32);
        }
        by.push((n * NU..n * NU + if shared { n } else { 0 }).map(|p| p as u32).collect()); // the shared expert: everyone
        for (e, v) in by.iter().enumerate() {
            for v in v.chunks(if n > SMALL { 64 } else { SMALL }) {
                j.push(Job { e, tk: v.to_vec(), p0: 0 });
            }
        }
        // the longest first, so the last items to finish are short
        // (and the shared expert before all, which a graphics chip can do in every layer)
        j.sort_by_key(|j| (j.e != NE, std::cmp::Reverse(j.tk.len())));
        let mut p = 0;
        for j in j.iter_mut() {
            j.p0 = p;
            p += j.tk.len();
        }
    });
}
fn moe(th: &Th, m: &Moe, b: &Buf, l: usize, n: usize, lp: &mut Lap) {
    route(th, m, b, n);
    rank(th, m, b, n, true);
    fetch(th, m, b, l, n);
    lp.lap(7);
    work(th, m, b, n, true, lp);
}
/// Without a card, for layer l: has the experts that `rank` picked and that are not in memory read. Their jobs come last.
#[cfg(gpu)]
fn fetch(th: &Th, m: &Moe, b: &Buf, l: usize, n: usize) {
    let (Some(far), Ex::K { gu: Kq { tab: Some(tab), .. }, .. }) = (b.far, &m.ex) else { return };
    th.one(|| unsafe {
        let (j, far) = (&mut b.jobs.sl(0, 1)[0], &mut *far.0);
        if n <= SMALL {
            far.want(l, false, j.iter().filter(|j| j.e < NE).map(|j| (j.e, j.tk.len())));
        } else {
            // (an expert with many tokens has several jobs)
            let mut k = [0; NE];
            j.iter().filter(|j| j.e < NE).for_each(|j| k[j.e] += j.tk.len());
            let mut first = [true; NE];
            far.want_long(l, n, j.iter().filter(|j| j.e < NE && std::mem::take(&mut first[j.e])).map(|j| (j.e, k[j.e])));
        }
        let away = |j: &Job| j.e < NE && tab[j.e].load(Acquire).is_null();
        // (each is looked at once: they come while this sorts)
        if j.iter().any(away) { j.sort_by_cached_key(away); }
    });
}
#[cfg(not(gpu))]
fn fetch(_: &Th, _: &Moe, _: &Buf, _: usize, _: usize) {}
/// Without a card: room for the experts of the layers that were loaded without them, if there are any. `room`: bytes for all
/// layers' experts.
#[cfg(gpu)]
pub fn far(md: &Model, room: usize) -> Option<P<crate::gpu::cache::Cache>> {
    use crate::gpu::cache::{Cache, parts};
    let tab: Vec<_> = md.layers.iter().chain([&md.mtp.ly]).map(|l| if let Ex::K { gu, .. } = &l.moe.ex { gu.tab } else { None }).collect();
    if tab.iter().all(|t| t.is_none()) { return None; }
    let near: usize = tab.iter().enumerate().filter(|t| t.1.is_none()).map(|t| parts(t.0).iter().sum::<usize>() * NE).sum();
    let c = Cache::new(None, &md.g.paths[0], tab, room.saturating_sub(near));
    let (have, all) = c.bytes();
    println!("experts: {:.1} of {:.1} GB in memory, the others come from the SSD", (near + have) as f64 / 1e9, (near + all) as f64 / 1e9);
    Some(P(Box::leak(Box::new(c))))
}
/// Gives a graphics chip beside the processor the first of the jobs: says how many. The shared expert's are the first, and
/// the others' only go to it if their layer's weights are where it sees them.
#[cfg(gpu)]
fn share_experts(th: &Th, m: &Moe, b: &Buf, n: usize, jobs: &[Job]) -> usize {
    use crate::radeon::vk::*;
    let (Some(v), true) = (chip(n), b.cq.two.is_some()) else { return 0 };
    if th.id == 0 {
        let on = match &m.ex {
            Ex::K { gu, down } if v.has(gu.p) && v.has(down.p) => gu.bits * 8 + down.bits,
            _ => 0,
        };
        let can = if on > 0 { jobs.len() } else { jobs.iter().take_while(|j| j.e == NE).count() };
        // (a job has some work of its own, however few its tokens)
        let cost = |j: &Job| j.tk.len() + 2;
        let want = v.split((on, NE, n.next_multiple_of(64)), jobs.iter().map(cost).sum(), 1);
        let (mut k, mut got) = (0, 0);
        while k < can && got + cost(&jobs[k]) / 2 <= want {
            got += cost(&jobs[k]);
            k += 1;
        }
        v.take_up(got, k);
    }
    th.barrier();
    let k = v.cut();
    if th.id != 0 || k == 0 {
        return k;
    }
    let (q, q2) = (&b.cq.a, b.cq.two.as_ref().unwrap());
    let no = P(std::ptr::null_mut());
    // the tiles of the first halves (512 rows by 8 slots), then of the second ones
    let mut nt = [0; 2];
    for (h, rows) in [2, 4].into_iter().enumerate() {
        for j in jobs[..k].iter().filter(|j| j.e != NE) {
            for s in (0..j.tk.len()).step_by(8) {
                for r in 0..rows {
                    unsafe { *b.ct.at(nt[0] + nt[1]) = [j.e as u32, r, (j.p0 + s) as u32, (j.tk.len() - s).min(8) as u32] };
                    nt[h] += 1;
                }
            }
        }
    }
    for j in &jobs[..k] {
        unsafe { b.cl.sl(j.p0, j.tk.len()) }.copy_from_slice(&j.tk);
    }
    let last = &jobs[k - 1];
    let slots = last.p0 + last.tk.len();
    let ex = |w: &Kq| ExArgs {
        w: v.at(w.p),
        rs: v.at(w.p) + (w.stride * NE) as u64,
        x: v.at(b.qx.a.q.0),
        s: v.at(b.qx.a.s.0),
        b: v.at(b.qx.a.b.0),
        x2: 0,
        s2: 0,
        b2: 0,
        y: v.at(b.cg.0),
        list: v.at(b.cl.0),
        tiles: v.at(b.ct.0),
        cols: w.cols as u32,
        rows: w.rows as u32,
        stride: (w.stride / 16) as u32,
        two: 0,
        first: 0,
    };
    // the shared expert's tokens lie side by side
    let each = |f: &dyn Fn(&Job, usize)| jobs[..k].iter().filter(|j| j.e == NE).for_each(|j| f(j, j.tk[0] as usize - n * NU));
    v.job(|c| {
        each(&|j, t| {
            let a = args(v, &m.sgu, &b.qx.from(t), j.tk.len(), P(b.cg.at(j.p0 * 1024)), 64, 1024, no);
            c.run(Prog::Mul, 16, 1, &a);
        });
        if let (Ex::K { gu, .. }, true) = (&m.ex, nt[0] > 0) {
            c.run(expert(gu.bits, false), nt[0], 1, &ex(gu));
        }
        c.then();
        let a = ActArgs { y: v.at(b.cg.0), x: v.at(q.q.0), s: v.at(q.s.0), b: v.at(q.b.0), x2: v.at(q2.q.0), s2: v.at(q2.s.0), b2: v.at(q2.b.0), top: 127.0, nought: 0 };
        c.run(Prog::Act, slots, 1, &a);
        c.then();
        each(&|j, t| {
            let a = args(v, &m.sdown, &b.cq.from(j.p0), j.tk.len(), P(b.pair.at((n * NU + t) * D)), 64, D, no);
            c.run(Prog::Mul, 32, 1, &a);
        });
        if let (Ex::K { down, .. }, true) = (&m.ex, nt[1] > 0) {
            let e = ExArgs { x: a.x, s: a.s, b: a.b, x2: a.x2, s2: a.s2, b2: a.b2, y: v.at(b.pair.0), two: 1, first: nt[0] as u32, ..ex(down) };
            c.run(expert(down.bits, true), nt[1], 1, &e);
        }
    });
    k
}
/// Works out the experts that `rank` picked, and sums them up in b.out.
fn work(th: &Th, m: &Moe, b: &Buf, n: usize, shared: bool, lp: &mut Lap) {
    let jobs: &[Job] = unsafe { &*b.jobs.0 };
    let nj = jobs.len();
    let tok = |p: u32| if p as usize >= n * NU { p as usize - n * NU } else { p as usize / NU };
    if n <= SMALL {
        let run = |e: usize, down: bool, r: usize, x: &[Vx], y: &[*mut f32]| unsafe {
            let w = match (&m.ex, down) {
                (Ex::K { gu, .. }, false) if e < NE => return kq_vec(gu, e, r, r + 16, x, y),
                (Ex::K { down, .. }, true) if e < NE => return kq_vec(down, e, r * 2, r * 2 + 32, x, y),
                (Ex::W { gu, .. }, false) if e < NE => &gu[e],
                (Ex::W { down, .. }, true) if e < NE => &down[e],
                #[cfg(gpu)]
                (Ex::R(t), _) => {
                    let k = if down { 2 } else { 1 };
                    return w8_rows(pan_r(t, e, down), r * k, (r + 16) * k, x, y);
                }
                (_, false) => &m.sgu,
                (_, true) => &m.sdown,
            };
            let k = if down { 2 } else { 1 };
            w8_vec(w, r * k, (r + 16) * k, x, y)
        };
        // Every job's gate-and-up items, then every job's down items, in one queue: whoever finishes a job's first half
        // prepares its second, which waits for nothing else.
        const S: usize = 4;
        if th.id == 0 {
            b.left.iter().for_each(|l| l.store(S as u32, Relaxed));
        }
        th.barrier();
        th.each(nj * S * 2, |i| unsafe {
            let (ji, s) = (i / S % nj, i % S);
            let (j, left) = (&jobs[ji], &b.left[ji]);
            let k = j.tk.len();
            if i < nj * S {
                let x: [Vx; SMALL] = std::array::from_fn(|v| b.qx.vx(tok(j.tk[v.min(k - 1)])));
                let y: [*mut f32; SMALL] = std::array::from_fn(|v| b.gu.at((j.p0 + v) * 1024));
                run(j.e, false, s * 16, &x[..k], &y[..k]);
                if left.fetch_sub(1, AcqRel) == 1 {
                    for v in j.p0..j.p0 + k {
                        silu_mul(b.gu.at(v * 1024), b.gu.at(v * 1024 + 512), 512);
                        b.qd.put(v, b.gu.at(v * 1024));
                    }
                    left.store(u32::MAX, Release);
                }
            } else {
                while left.load(Acquire) != u32::MAX {
                    std::hint::spin_loop();
                }
                let x: [Vx; SMALL] = std::array::from_fn(|v| b.qd.vx(j.p0 + v.min(k - 1)));
                let y: [*mut f32; SMALL] = std::array::from_fn(|v| b.pair.at(j.tk[v.min(k - 1)] as usize * D));
                run(j.e, true, s * 16, &x[..k], &y[..k]);
            }
        });
    } else {
        #[allow(unused_mut)]
        let mut k = 0;
        #[cfg(gpu)]
        if shared {
            k = share_experts(th, m, b, n, jobs);
        }
        th.each(nj - k, |i| {
            if shared {
                look(th, n);
            }
            unsafe { expert_batch(th.sme, m, b, &jobs[k + i], tok) };
            // (does nothing where no temperature is watched)
            #[cfg(gpu)]
            crate::gpu::heat::pause();
        });
        if shared {
            join(th, n);
        }
    }
    lp.lap(8);
    // (with a card it adds them up)
    if cfg!(gpu) && !shared && n <= SMALL {
        return;
    }
    th.each(n, |t| unsafe {
        let o = b.out.at(t * D);
        std::ptr::write_bytes(o, 0, D);
        for i in t * NU..(t + 1) * NU {
            axpy(o, (*b.route.at(i)).1, b.pair.at(i * D), D);
        }
        if shared {
            axpy(o, *b.sg.at(t), b.pair.at((n * NU + t) * D), D);
        }
    });
    lp.lap(9);
}
/// Gate and up, or down, of an int8 expert's record.
#[cfg(gpu)]
fn pan_r(t: &Tab, e: usize, down: bool) -> Pan {
    let p = record(t, e);
    let z = crate::gpu::cache::parts(L);
    let o = if down { z[0] + z[1] } else { 0 };
    Pan { p: p.wrapping_add(o) as *const i8, cols: if down { 512 } else { D }, rs: p.wrapping_add(o + if down { z[2] } else { z[0] }) as *const f32 }
}
/// One expert over up to 64 tokens. Its weights are used as they are: the kernels unpack a piece once for all tokens.
#[cfg(target_arch = "x86_64")]
unsafe fn expert_batch(_: bool, m: &Moe, b: &Buf, j: &Job, tok: impl Fn(u32) -> usize) {
    const S5: usize = segs(512);
    scratch(64 * 1024 * 4 + 2 * 64 * (512 + 32 * 4 + S5 * 4), |s| unsafe {
        let k = j.tk.len();
        let gu = s as *mut f32;
        let plane = |i: usize| {
            let q = s.add(64 * 1024 * 4 + i * 64 * (512 + 32 * 4 + S5 * 4)) as *mut i8;
            let b = q.add(64 * 512) as *mut i32;
            (q, b, b.add(64 * 32) as *mut f32)
        };
        let ((q, bs, xs), (q2, bs2, xs2)) = (plane(0), plane(1));
        let two = b.qd.two.is_some();
        let x: [Vx; 64] = std::array::from_fn(|v| b.qx.vx(tok(j.tk[v.min(k - 1)])));
        let y: [*mut f32; 64] = std::array::from_fn(|v| gu.add(v * 1024));
        match &m.ex {
            _ if j.e == NE => w8_vec(&m.sgu, 0, 64, &x[..k], &y[..k]),
            Ex::W { gu, .. } => w8_vec(&gu[j.e], 0, 64, &x[..k], &y[..k]),
            Ex::K { gu, .. } => kq_vec(gu, j.e, 0, 64, &x[..k], &y[..k]),
            #[cfg(gpu)]
            Ex::R(t) => w8_rows(pan_r(t, j.e, false), 0, 64, &x[..k], &y[..k]),
            #[cfg(not(gpu))]
            Ex::R(_) => unreachable!(),
        }
        let no = std::ptr::null();
        let x: [Vx; 64] = std::array::from_fn(|v| {
            let v = v.min(k - 1);
            let mut x = Vx { q: q.add(v * 512), s: xs.add(v * S5), b: bs.add(v * 32), q2: no as *const i8, s2: no, b2: no as *const i32 };
            if two {
                (x.q2, x.s2, x.b2) = (q2.add(v * 512), xs2.add(v * S5), bs2.add(v * 32));
            }
            x
        });
        for v in 0..k {
            let g = y[v];
            silu_mul(g, g.add(512), 512);
            quant(g, 512, q.add(v * 512), xs.add(v * S5), Some(bs.add(v * 32)));
            if two {
                quant2(g, 512, x[v].q, x[v].s, q2.add(v * 512), xs2.add(v * S5), Some(bs2.add(v * 32)));
            }
        }
        let y: [*mut f32; 64] = std::array::from_fn(|v| b.pair.at(j.tk[v.min(k - 1)] as usize * D));
        match &m.ex {
            _ if j.e == NE => w8_vec(&m.sdown, 0, D / 16, &x[..k], &y[..k]),
            Ex::W { down, .. } => w8_vec(&down[j.e], 0, D / 16, &x[..k], &y[..k]),
            Ex::K { down, .. } => kq_vec(down, j.e, 0, D / 16, &x[..k], &y[..k]),
            #[cfg(gpu)]
            Ex::R(t) => w8_rows(pan_r(t, j.e, true), 0, D / 16, &x[..k], &y[..k]),
            #[cfg(not(gpu))]
            Ex::R(_) => unreachable!(),
        }
    })
}
/// One expert over up to 64 tokens: its weights expanded to int8, then gate and up, SiLU, down.
#[cfg(target_arch = "aarch64")]
unsafe fn expert_batch(sme: bool, m: &Moe, b: &Buf, j: &Job, tok: impl Fn(u32) -> usize) {
    const A: usize = 64 * D;
    const S5: usize = segs(512);
    scratch(A + 64 * D + 64 * 512 * 4 + 64 * 1024 * 4 + 64 * D * 4 + 4096 * 4, |s| unsafe {
        let k = j.tk.len();
        let wg = s as *mut i8;
        let xp = wg.add(A);
        let dq = xp.add(64 * D);
        let dp = dq.add(64 * 512);
        let (dq2, dp2) = (dp.add(64 * 512), dp.add(2 * 64 * 512));
        let gu = dp2.add(64 * 512) as *mut f32;
        let dn = gu.add(64 * 1024);
        let rs = std::slice::from_raw_parts_mut(dn.add(64 * D), 4096);
        // rows expanded to int8 and multiplied a slice at a time, which stays in the L2 cache
        let go = |w: &Kq, x: Pk, y: *mut f32, rs: &mut [f32]| {
            let c = if w.cols == D { 64 } else { 256 };
            for r in (0..w.rows).step_by(c) {
                expand(w, j.e, r, r + c, wg, rs);
                mul(sme, Pan { p: wg, cols: w.cols, rs: rs.as_ptr() }, 0, c, x, y.add(r), w.rows);
            }
        };
        let mut xs = [0f32; 64 * segs(D)];
        let mut ds = [0f32; 64 * segs(512)];
        let (mut ds2, mut xs2) = (ds, ds);
        let two = b.qd.two.is_some();
        let none = (std::ptr::null(), std::ptr::null());
        for g in 0..k.div_ceil(16) {
            let r = std::array::from_fn(|v| b.qx.a.q.at(tok(j.tk[(g * 16 + v).min(k - 1)]) * D) as *const i8);
            pack16(&r, D, xp.add(g * 16 * D));
            let r = std::array::from_fn(|v| b.qx.a.s.at(tok(j.tk[(g * 16 + v).min(k - 1)]) * segs(D)) as *const f32);
            pack_s(&r, D, xs.as_mut_ptr().add(g * 16 * segs(D)));
        }
        let x = Pk { p: xp, xs: xs.as_ptr(), n: k, p2: none.0, xs2: none.1 };
        match &m.ex {
            _ if j.e == NE => mul(sme, pan(&m.sgu), 0, 1024, x, gu, 1024),
            Ex::W { gu: w, .. } => mul(sme, pan(&w[j.e]), 0, 1024, x, gu, 1024),
            Ex::K { gu: w, .. } => go(w, x, gu, rs),
            Ex::R(_) => unreachable!(),
        }
        for v in 0..k {
            silu_mul(gu.add(v * 1024), gu.add(v * 1024 + 512), 512);
            quant(gu.add(v * 1024), 512, dq.add(v * 512), ds.as_mut_ptr().add(v * S5), None);
            if two {
                let (q, s) = (dq.add(v * 512), ds.as_ptr().add(v * S5));
                quant2(gu.add(v * 1024), 512, q, s, dq2.add(v * 512), ds2.as_mut_ptr().add(v * S5), None);
            }
        }
        for g in 0..k.div_ceil(16) {
            pack16(&std::array::from_fn(|v| dq.add((g * 16 + v).min(k - 1) * 512) as *const i8), 512, dp.add(g * 8192));
            let r = std::array::from_fn(|v| ds.as_ptr().add((g * 16 + v).min(k - 1) * S5));
            pack_s(&r, 512, xs.as_mut_ptr().add(g * 16 * S5));
            if two {
                let r = std::array::from_fn(|v| dq2.add((g * 16 + v).min(k - 1) * 512) as *const i8);
                pack16(&r, 512, dp2.add(g * 8192));
                let r = std::array::from_fn(|v| ds2.as_ptr().add((g * 16 + v).min(k - 1) * S5));
                pack_s(&r, 512, xs2.as_mut_ptr().add(g * 16 * S5));
            }
        }
        let (p2, x2) = if two { (dp2 as *const i8, xs2.as_ptr()) } else { none };
        let x = Pk { p: dp, xs: xs.as_ptr(), n: k, p2, xs2: x2 };
        match &m.ex {
            _ if j.e == NE => mul(sme, pan(&m.sdown), 0, D, x, dn, D),
            Ex::W { down, .. } => mul(sme, pan(&down[j.e]), 0, D, x, dn, D),
            Ex::K { down, .. } => go(down, x, dn, rs),
            Ex::R(_) => unreachable!(),
        }
        for v in 0..k {
            std::ptr::copy_nonoverlapping(dn.add(v * D), b.pair.at(j.tk[v] as usize * D), D);
        }
    })
}

/// <|image_pad|>
const IMAGE_PAD: i64 = 248056;
impl Ngram {
    /// The byte offsets of the 16 table rows for the token at p: hashes of the last 2 and the last 3 tokens.
    fn rows(&self, tk: &[u32], p: usize) -> [usize; 16] {
        // all rows of a picture are one token here
        let id = |p: usize| if tk[p] >= PIC { IMAGE_PAD } else { tk[p] as i64 };
        let mut c = [id(p), 0, 0];
        let mut cut = false;
        for s in 1..3 {
            let t = if s <= p { id(p - s) } else { -1 };
            cut |= t < 0 || t == self.eos;
            c[s] = if cut { self.eos } else { t };
        }
        let m = |i: usize| (c[i] as u64).wrapping_mul(self.mult[i]);
        let h = [m(0) ^ m(1), m(0) ^ m(1) ^ m(2)];
        std::array::from_fn(|i| self.at + (h[i / 8] % self.voc[i] + self.off[i]) as usize * 88)
    }
}
/// The n-gram table's rows for n tokens from pos0 on, D numbers a token.
fn rows(th: &Th, md: &Model, st: &State, pos0: usize, n: usize, o: P<f32>) {
    let g = &md.ng;
    let tab = md.g.maps[g.part].as_ref().unwrap().all();
    let c = if n > SMALL { 1 } else { 16 };
    th.each(n * c, |i| unsafe {
        let (t, k) = (i / c, i % c);
        let r = g.rows(&st.toks, pos0 + t);
        for i in k * 16 / c..(k + 1) * 16 / c {
            gguf::row(6, &tab[r[i]..r[i] + 88], o.sl(t * D + i * 128, 128));
        }
    });
}
fn ngram(th: &Th, md: &Model, b: &Buf, st: &State, pos0: usize, n: usize, lp: &mut Lap) {
    let g = &md.ng;
    rows(th, md, st, pos0, n, b.emb);
    let (ng, gs) = groups(n);
    th.each(ng, |k| unsafe {
        for t in k * gs..(k * gs + gs).min(n) {
            b.qx.put(t, b.emb.at(t * D));
        }
        if gs > 1 {
            b.qx.pack(k);
        }
    });
    matmul(th, &g.key, &b.qx, n, b.key, D4);
    matmul(th, &g.val, &b.qx, n, b.val, D);
    th.each(n, |t| unsafe {
        let (k, h) = (b.key.at(t * D4), st.ng.at((pos0 + t) % RING * D4));
        let (mut kn, mut qn) = ([0f32; D], [0f32; D]);
        for s in (0..D4).step_by(D) {
            rms(kn.as_mut_ptr(), k.add(s), g.nk.as_ptr().add(s), D);
            rms(qn.as_mut_ptr(), b.res.at(t * D4 + s), g.nq.as_ptr().add(s), D);
            let c = dot(kn.as_ptr(), qn.as_ptr(), D) / (D as f32).sqrt();
            let w = sigmoid(if c == 0.0 { 0.0 } else { c.signum() * c.abs().max(1e-6).sqrt() });
            for i in 0..D {
                *k.add(s + i) = *b.val.at(t * D + i) * w;
            }
            rms(h.add(s), k.add(s), g.nc.as_ptr().add(s), D);
        }
    });
    th.each(n, |t| unsafe {
        let (p, r, k) = (pos0 + t, b.res.at(t * D4), b.key.at(t * D4));
        let x = std::array::from_fn(|j| {
            let back = (3 - j) * 3;
            if back <= p { st.ng.at((p - back) % RING * D4) as *const f32 } else { std::ptr::null() }
        });
        ngram_add(r, k, x, g.conv.as_ptr(), D4);
    });
    lp.lap(10);
}
unsafe fn embed(md: &Model, st: &State, t: u32, o: &mut [f32]) {
    if t >= PIC {
        let (id, r) = ((t - PIC) / CELLS, ((t - PIC) % CELLS) as usize);
        return o.copy_from_slice(&st.pics.iter().find(|p| p.id == id).unwrap().rows[r * D..][..D]);
    }
    const RB: usize = D / 32 * 34;
    unsafe { gguf::row(8, std::slice::from_raw_parts(md.embd.at(t as usize * RB), RB), o) }
}
#[allow(clippy::too_many_arguments)]
fn one_layer(
    th: &Th,
    md: &Model,
    ly: &Layer,
    b: &Buf,
    st: &State,
    l: usize,
    pos0: usize,
    n: usize,
    add: bool,
    lp: &mut Lap,
) {
    // all but the experts in chunks of tokens whose intermediate results stay in the caches
    for t0 in (0..n).step_by(CHUNK) {
        let (b, m, pos) = (&b.from(t0), (n - t0).min(CHUNK), pos0 + t0);
        // the kernels differ for few tokens: a short last chunk is fine, its packed rows are its own
        mix(th, &ly.m1, b, 0, m, add, lp);
        match &ly.tok {
            Tok::R(r) => rec(th, r, b, st, l - l / 4, m, lp),
            Tok::A(a) => attn(th, md, a, b, st, l / 4, pos, m, false, lp),
        }
        mix(th, &ly.m2, b, 0, m, true, lp);
    }
    moe(th, &ly.moe, b, l, n, lp);
}
/// Which rows' logits a pass returns.
#[derive(Clone, Copy, PartialEq)]
pub enum Want {
    None,
    Last,
    All,
}

/// Runs n tokens from st.pos on (they are in st.toks already). With All, up to 4 rows of logits.
pub fn forward(pool: &Pool, nt: usize, md: &Model, st: &mut State, b: &Buf, n: usize, want: Want) {
    let pos0 = st.pos;
    assert!(n > 0 && n <= b.nmax && st.toks.len() >= pos0 + n && pos0 + n <= st.cap);
    let s: &State = st;
    pool.run(nt, &|th: &Th| {
        let mut lp = Lap { t: std::time::Instant::now(), b, on: th.id == 0 };
        th.each(n, |t| unsafe {
            embed(md, s, s.toks[pos0 + t], b.res.sl(t * D4, D));
            for k in 1..4 {
                std::ptr::copy_nonoverlapping(b.res.at(t * D4), b.res.at(t * D4 + k * D), D);
            }
        });
        for (l, ly) in md.layers.iter().enumerate() {
            if l == 1 {
                th.each(n, |t| unsafe { combine(b, t) });
                ngram(th, md, b, s, pos0, n, &mut lp);
            }
            one_layer(th, md, ly, b, s, l, pos0, n, l > 1, &mut lp);
        }
        th.each(n, |t| unsafe { combine(b, t) });
        lp.lap(9);
        if want != Want::None {
            head(th, md, &md.head, b, if want == Want::Last { n - 1 } else { 0 }, n, &mut lp);
        }
    });
    st.pos += n;
}
/// The final mixer and the vocabulary, for rows a..n of the streams (at most 4 rows), which stay as they are.
fn head(th: &Th, md: &Model, m: &Mixer, b: &Buf, a: usize, n: usize, lp: &mut Lap) {
    assert!(n - a <= SMALL);
    mix(th, m, b, a, n - a, false, lp);
    matmul(th, &md.out, &b.qx, n - a, b.logits, VOCAB);
    lp.lap(11);
}
/// The ids a draft is picked from: the first DRAFT, and the panels of 16 ids around every later id seen so far.
pub const DRAFT: usize = 32768;
pub struct Seen {
    has: Vec<bool>,
    pub panels: Vec<u32>,
}
impl Seen {
    pub fn new() -> Seen {
        Seen { has: vec![false; VOCAB / 16], panels: vec![] }
    }
    pub fn note(&mut self, ids: &[u32]) {
        for &t in ids {
            let p = t as usize / 16;
            if t as usize >= DRAFT && p < self.has.len() && !self.has[p] {
                self.has[p] = true;
                self.panels.push(p as u32);
            }
        }
    }
}
/// Runs the draft block over rows 0..n of the streams a pass left in b.res: row j is position pos0 + j's streams with
/// the token after it, toks[j]. With `seen`, returns the last row's draft and its probability, and leaves the block's
/// own streams for that row in row 0, from which the next draft can go on. Without, only fills the block's keys and
/// values.
#[allow(clippy::too_many_arguments)]
pub fn draft(
    pool: &Pool,
    nt: usize,
    md: &Model,
    st: &State,
    b: &Buf,
    pos0: usize,
    toks: &[u32],
    seen: Option<&Seen>,
) -> (u32, f32) {
    let (n, m) = (toks.len(), &md.mtp);
    assert!(n > 0 && n <= b.nmax);
    pool.run(nt, &|th: &Th| {
        let mut lp = Lap { t: std::time::Instant::now(), b, on: false };
        let gs = if 4 * n > SMALL { 4 } else { 1 };
        th.each(n, |t| unsafe {
            let mut c = [0f32; 2 * D];
            let mut e = [0f32; D];
            embed(md, st, toks[t], &mut e);
            rms(c.as_mut_ptr(), e.as_ptr(), m.enorm.as_ptr(), D);
            for s in 0..4 {
                rms(c.as_mut_ptr().add(D), b.res.at(t * D4 + s * D), m.hnorm.as_ptr().add(s * D), D);
                b.qe.put(t * 4 + s, c.as_ptr());
            }
        });
        if gs > 1 {
            th.each(n.div_ceil(4), |g| unsafe { b.qe.pack(g) });
        }
        matmul(th, &m.eh, &b.qe, 4 * n, b.res, D);
        let Tok::A(a) = &m.ly.tok else { unreachable!() };
        mix(th, &m.ly.m1, b, 0, n, false, &mut lp);
        attn(th, md, a, b, st, 10, pos0, n, seen.is_none(), &mut lp);
        let Some(seen) = seen else { return };
        mix(th, &m.ly.m2, b, 0, n, true, &mut lp);
        moe(th, &m.ly.moe, b, L, n, &mut lp);
        th.one(|| unsafe {
            combine(b, n - 1);
            if n > 1 {
                std::ptr::copy_nonoverlapping(b.res.at((n - 1) * D4), b.res.0, D4);
            }
        });
        mix(th, &m.head, b, 0, 1, false, &mut lp);
        let x = [b.qx.vx(0)];
        let ns = seen.panels.len();
        th.each(64 + ns.div_ceil(32), |i| unsafe {
            if i < 64 {
                return w8_vec(&md.out, i * 32, i * 32 + 32, &x, &[b.dl.0]);
            }
            for j in (i - 64) * 32..((i - 64) * 32 + 32).min(ns) {
                let p = seen.panels[j] as usize;
                w8_vec(&md.out, p, p + 1, &x, &[b.dl.at(DRAFT + j * 16).wrapping_sub(p * 16)]);
            }
        });
    });
    let Some(seen) = seen else { return (0, 0.0) };
    best(unsafe { b.dl.sl(0, DRAFT + seen.panels.len() * 16) }, seen)
}
/// The likeliest token of a draft's logits, and its probability.
fn best(l: &[f32], seen: &Seen) -> (u32, f32) {
    let (i, mx) = l.iter().enumerate().fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m });
    let sum = unsafe { sum_exp(l, mx) };
    let id = if i < DRAFT { i as u32 } else { seen.panels[(i - DRAFT) / 16] * 16 + (i % 16) as u32 };
    (id, 1.0 / sum)
}
/// After a revertible pass of n tokens (st.spec): keeps the first `kept`.
pub fn commit(pool: &Pool, nt: usize, md: &Model, st: &mut State, n: usize, kept: usize) {
    if kept < n {
        let s: &State = st;
        let (c, o) = (s.cur, 1 - s.cur);
        pool.run(nt, &|th: &Th| {
            th.each(30 * 8, |i| unsafe {
                let (ri, h0) = (i / 8, i % 8 * 4);
                let Tok::R(r) = &md.layers[ri / 3 * 4 + ri % 3].tok else { unreachable!() };
                let x = |t: usize| s.log.at((ri * SMALL + t) * (D4 + 64)) as *const f32;
                let ssm = (P(s.ssm[c].at(ri * SSM)), P(s.ssm[o].at(ri * SSM)));
                let (a, z) = (P(s.hist[c].at(ri * 3 * D4)), P(s.hist[o].at(ri * 3 * D4)));
                let mut sink = [0f32; 128];
                let sp = sink.as_mut_ptr();
                for h in h0..h0 + 4 {
                    rec_head(r, ssm, a, h, 0, 128, kept, x, |t| x(t).add(D4), |_| sp);
                }
                if h0 == 0 {
                    shift_hist(a, z, kept, x);
                }
            });
        });
        st.pos -= n - kept;
    }
    st.cur = 1 - st.cur;
}
/// Asks the OS for the n-gram rows of tokens a..b ahead of time.
pub fn prefetch(md: &Model, toks: &[u32], a: usize, b: usize) {
    let v: Vec<(usize, usize)> =
        (a..b.min(toks.len())).flat_map(|p| md.ng.rows(toks, p)).map(|o| (o, 88)).collect();
    md.g.maps[md.ng.part].as_ref().unwrap().prefetch(&v);
}
