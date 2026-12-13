//! The forward pass, as one parallel region, and the state a sequence leaves behind.
//!
//! Four residual streams go through 40 layers. Each layer is (mix the streams -> DeltaNet, or on every fourth layer
//! sparse attention -> add back) then (mix -> 8 of 256 experts -> add back). An n-gram lookup joins at layer 1.
use crate::gguf;
use crate::kern::*;
use crate::load::*;
use crate::pool::{Pool, Th};
use std::arch::aarch64::*;
use std::sync::atomic::{AtomicU64, Ordering::*};

const NU: usize = 8;
/// the mixers' low rank (256), the 4 scatter weights, padding
const LO: usize = 288;
/// DeltaNet's products: q 2048, k 2048, v 4096, z 4096, beta 32, alpha 32
const BIG_R: usize = 12352;
/// attention's: 16 x (q 256, gate 256), k 512, v 512, index key 128, index query 512
const BIG_A: usize = 9856;
const HD: usize = 256;
const POOL: usize = 4;
/// the pools of 4 positions a token attends to
const TOP: usize = 512;
const RING: usize = 4096;
/// above this many tokens the batch kernels take over
pub const SMALL: usize = 4;
const SSM: usize = 32 * 128 * 128;
/// attention layers, the draft block's included
const NA: usize = 11;

pub struct State {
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
    ng: P<f32>,
    /// DeltaNet's inputs in the last revertible pass, to replay a shorter one
    log: P<f32>,
    /// passes are revertible: they write the other copy of the recurrent state, and commit() decides
    pub spec: bool,
}
impl State {
    pub fn new(cap: usize) -> State {
        let cap = cap.div_ceil(64) * 64;
        State {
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
            ng: P::new(RING * D4),
            log: P::new(30 * SMALL * (D4 + 64)),
            spec: false,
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
/// int8 activations of a pass: plain rows, and (batches) the packed groups.
pub struct Q {
    q: P<i8>,
    pk: P<i8>,
    s: P<f32>,
    ps: P<f32>,
    f: P<f32>,
    b: P<i32>,
    cols: usize,
}
impl Q {
    fn new(n: usize, cols: usize) -> Q {
        let n = n.div_ceil(16) * 16;
        Q { q: P::new(n * cols), pk: P::new(n * cols), s: P::new(n * cols / SEG), ps: P::new(n * cols / SEG), f: P::new(n * cols), b: P::new(n * cols / 16), cols }
    }
    fn vx(&self, t: usize) -> Vx {
        Vx { q: self.q.at(t * self.cols), s: self.s.at(t * self.cols / SEG), b: self.b.at(t * self.cols / 16), f: self.f.at(t * self.cols) }
    }
    unsafe fn put(&self, t: usize, x: *const f32) {
        let (c, s) = (self.cols, self.s.at(t * self.cols / SEG));
        unsafe { std::ptr::copy_nonoverlapping(x, self.f.at(t * c), c); quant(x, c, self.q.at(t * c), s, Some(self.b.at(t * c / 16))) }
    }
    unsafe fn pack(&self, g: usize) {
        let r = std::array::from_fn(|i| self.q.at((g * 16 + i) * self.cols) as *const i8);
        let s = std::array::from_fn(|i| self.s.at((g * 16 + i) * self.cols / SEG) as *const f32);
        unsafe { pack16(&r, self.cols, self.pk.at(g * 16 * self.cols)) }
        unsafe { pack_s(&s, self.cols, self.ps.at(g * 16 * self.cols / SEG)) }
    }
}
#[derive(Clone)]
struct Job {
    e: usize,
    /// the pairs (token x 8 + choice; the shared expert's after all of them)
    tk: Vec<u32>,
    p0: usize,
}
pub struct Buf {
    pub nmax: usize,
    pub res: P<f32>,
    xn: P<f32>,
    q4: Q,
    ql: Q,
    qx: Q,
    qa: Q,
    qd: Q,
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
    route: P<(u32, f32)>,
    sg: P<f32>,
    jobs: P<Vec<Job>>,
    pub logits: P<f32>,
    emb: P<f32>,
    key: P<f32>,
    val: P<f32>,
    pub prof: [AtomicU64; 12],
}
impl Buf {
    pub fn new(nmax: usize) -> Buf {
        let n = nmax.div_ceil(32) * 32;
        let jobs = P::new(1);
        unsafe { std::ptr::write(jobs.0, Vec::new()) };
        Buf {
            nmax: n,
            res: P::new(n * D4),
            xn: P::new(n * D4),
            q4: Q::new(n, D4),
            ql: Q::new(n, 256),
            qx: Q::new(n, D),
            qa: Q::new(n, 2 * D),
            qd: Q::new(SMALL * 9, 512),
            lo: P::new(n * LO),
            mix: P::new(n * D),
            big: P::new(n * BIG_R),
            att: P::new(n * 2 * D),
            out: P::new(n * D),
            pair: P::new(n * 9 * D),
            gu: P::new(SMALL * 9 * 1024),
            lg: P::new(n * NE),
            sel: P::new(n * TOP),
            nsel: P::new(n),
            route: P::new(n * NU),
            sg: P::new(n),
            jobs,
            logits: P::new(VOCAB * SMALL),
            emb: P::new(n * D),
            key: P::new(n * D4),
            val: P::new(n * D),
            prof: Default::default(),
        }
    }
}
pub const PROF: [&str; 12] = [
    "mix:norm", "mix:down", "mix:up", "rec:in", "rec:state", "rec:out", "attn", "router", "experts", "combine", "ngram",
    "head",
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
/// This thread's scratch space (64-byte aligned).
fn scratch<R>(bytes: usize, f: impl FnOnce(*mut u8) -> R) -> R {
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

/// y[t] = w x[t] for all tokens, then a barrier.
fn matmul(th: &Th, w: &W8, x: &Q, n: usize, y: P<f32>, stride: usize) {
    if n <= SMALL {
        let v: [Vx; SMALL] = std::array::from_fn(|t| x.vx(t.min(n - 1)));
        let o: [*mut f32; SMALL] = std::array::from_fn(|t| y.at(t * stride));
        let pn = w.padded() / 16;
        let c = (131072 / (16 * w.cols)).clamp(1, pn);
        th.each(pn.div_ceil(c), |i| unsafe { w8_vec(w, i * c, (i * c + c).min(pn), &v[..n], &o[..n]) });
    } else {
        let c = if w.cols <= 512 { 256 } else { 64 };
        let (nr, nv) = (w.padded().div_ceil(c), n.div_ceil(64));
        th.each(nr * nv, |i| unsafe {
            let (r, v) = (i / nv * c, i % nv * 64);
            let k = Pk { p: x.pk.at(v * w.cols), xs: x.ps.at(v * w.cols / SEG), n: (n - v).min(64) };
            mul(th.sme, pan(w), r, (r + c).min(w.padded()), k, y.at(v * stride + r), stride);
        });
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
fn mix(th: &Th, m: &Mixer, b: &Buf, n: usize, add: bool, lp: &mut Lap) {
    let (ng, gs) = groups(n);
    th.each(ng, |g| unsafe {
        for t in g * gs..(g * gs + gs).min(n) {
            if add {
                combine(b, t);
            }
            for s in 0..4 {
                rms(b.xn.at(t * D4 + s * D), b.res.at(t * D4 + s * D), m.norm.as_ptr().add(s * D), D);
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
    // the gates and the gated mean together, 512 positions of the four streams an item
    let step = |t: usize, c: usize, gp: *const f32| unsafe {
        for i in (0..512).step_by(4) {
            let mut a = vdupq_n_f32(0.0);
            for s in 0..4 {
                a = vfmaq_f32(a, vld1q_f32(b.xn.at(t * D4 + s * D + c + i)), sig4(vld1q_f32(gp.add(s * 512 + i))));
            }
            vst1q_f32(b.mix.at(t * D + c + i), vmulq_n_f32(a, 0.25));
        }
    };
    if n <= SMALL {
        let v: [Vx; SMALL] = std::array::from_fn(|t| b.ql.vx(t.min(n - 1)));
        th.each(4, |i| {
            scratch(n * D * 4, |s| unsafe {
                let s = s as *mut f32;
                for k in 0..4 {
                    let r = k * D + i * 512;
                    let o: [*mut f32; SMALL] =
                        std::array::from_fn(|t| s.wrapping_add(t * D + k * 512).wrapping_sub(r));
                    w8_vec(&m.up, r / 16, r / 16 + 32, &v[..n], &o[..n]);
                }
                for t in 0..n {
                    step(t, i * 512, s.add(t * D));
                }
            })
        });
    } else {
        th.each(n.div_ceil(32) * 4, |i| {
            scratch(32 * D * 4, |s| unsafe {
                let (v, c, s) = (i / 4 * 32, i % 4 * 512, s as *mut f32);
                let k = (n - v).min(32);
                for q in 0..4 {
                    let x = Pk { p: b.ql.pk.at(v * 256), xs: b.ql.ps.at(v), n: k };
                    mul(th.sme, pan(&m.up), q * D + c, q * D + c + 512, x, s.add(q * 512), D);
                }
                for t in 0..k {
                    step(v + t, c, s.add(t * D));
                }
            })
        });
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
            let (a, w) = ([row(0), row(1), row(2), row(3)], r.conv.as_ptr().add(c0));
            for c in (0..nc).step_by(4) {
                let mut s = vmulq_f32(vld1q_f32(a[0].add(c)), vld1q_f32(w.add(c)));
                for k in 1..4 {
                    s = vfmaq_f32(s, vld1q_f32(a[k].add(c)), vld1q_f32(w.add(k * D4 + c)));
                }
                vst1q_f32(y.add(c), vmulq_f32(s, sig4(s)));
            }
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
fn rec(th: &Th, r: &Rec, b: &Buf, st: &State, ri: usize, n: usize, lp: &mut Lap) {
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

unsafe fn to_f16(d: *mut u16, s: *const f32, n: usize) {
    unsafe {
        for i in (0..n).step_by(4) {
            let h: uint16x4_t;
            let x = vld1q_f32(s.add(i));
            std::arch::asm!("fcvtn {0:v}.4h, {1:v}.4s", out(vreg) h, in(vreg) x, options(pure, nomem, nostack));
            vst1_u16(d.add(i), h);
        }
    }
}
#[inline(always)]
unsafe fn ld16(p: *const u16) -> [float32x4_t; 2] {
    unsafe {
        let x = vld1q_u16(p);
        let (a, b): (float32x4_t, float32x4_t);
        std::arch::asm!("fcvtl {0:v}.4s, {1:v}.4h", out(vreg) a, in(vreg) x, options(pure, nomem, nostack));
        std::arch::asm!("fcvtl2 {0:v}.4s, {1:v}.8h", out(vreg) b, in(vreg) x, options(pure, nomem, nostack));
        [a, b]
    }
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
/// The scores of NP positions' keys (f16, one after another) against a query.
#[inline(always)]
unsafe fn score<const NP: usize>(k: *const u16, q: *const f32) -> [f32; NP] {
    unsafe {
        let mut a = [[vdupq_n_f32(0.0); 2]; NP];
        for i in (0..HD).step_by(8) {
            let (q0, q1) = (vld1q_f32(q.add(i)), vld1q_f32(q.add(i + 4)));
            for p in 0..NP {
                let kv = ld16(k.add(p * HD + i));
                a[p] = [vfmaq_f32(a[p][0], kv[0], q0), vfmaq_f32(a[p][1], kv[1], q1)];
            }
        }
        a.map(|s| vaddvq_f32(vaddq_f32(s[0], s[1])))
    }
}
/// o += the sum of NP positions' values times their weights
#[inline(always)]
unsafe fn values<const NP: usize>(v: *const u16, w: &[f32], o: *mut f32) {
    unsafe {
        for c in (0..HD).step_by(8) {
            let mut y = [vld1q_f32(o.add(c)), vld1q_f32(o.add(c + 4))];
            for p in 0..NP {
                let a = ld16(v.add(p * HD + c));
                y = [vfmaq_n_f32(y[0], a[0], w[p]), vfmaq_n_f32(y[1], a[1], w[p])];
            }
            vst1q_f32(o.add(c), y[0]);
            vst1q_f32(o.add(c + 4), y[1]);
        }
    }
}
/// One token's query head over the chosen pools of 4 positions, then the positions t0..t1 after the last whole pool.
#[allow(clippy::too_many_arguments)]
unsafe fn attend(
    k: *const u16,
    v: *const u16,
    q: *const f32,
    pools: &[u32],
    t0: usize,
    t1: usize,
    w: &mut [f32],
    o: *mut f32,
) {
    unsafe {
        let np = pools.len() * 4;
        for (i, &p) in pools.iter().enumerate() {
            w[i * 4..i * 4 + 4].copy_from_slice(&score::<4>(k.add(p as usize * 4 * HD), q));
        }
        for p in t0..t1 {
            w[np + p - t0] = score::<1>(k.add(p * HD), q)[0];
        }
        let n = np + t1 - t0;
        let n4 = n.div_ceil(4) * 4;
        let mx = w[..n].iter().fold(f32::MIN, |m, &x| m.max(x));
        for i in (0..n4).step_by(4) {
            let p = w.as_mut_ptr().add(i);
            vst1q_f32(p, exp4(vmulq_n_f32(vsubq_f32(vld1q_f32(p), vdupq_n_f32(mx)), 1.0 / 16.0)));
        }
        let mut sum = vdupq_n_f32(0.0);
        w[n..n4].fill(0.0);
        for i in (0..n4).step_by(4) {
            sum = vaddq_f32(sum, vld1q_f32(w.as_ptr().add(i)));
        }
        let inv = 1.0 / vaddvq_f32(sum);
        for x in &mut w[..n] {
            *x *= inv;
        }
        std::ptr::write_bytes(o, 0, HD);
        for (i, &p) in pools.iter().enumerate() {
            values::<4>(v.add(p as usize * 4 * HD), &w[i * 4..], o);
        }
        for p in t0..t1 {
            values::<1>(v.add(p * HD), &w[np + p - t0..], o);
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn attn(th: &Th, md: &Model, a: &Att, b: &Buf, st: &State, ai: usize, pos0: usize, n: usize, lp: &mut Lap) {
    matmul(th, &a.qkv, &b.qx, n, b.big, BIG_A);
    let cap = st.cap;
    let (kc, vc) = (P(st.k.at(ai * 2 * cap * HD)), P(st.v.at(ai * 2 * cap * HD)));
    let (ir, ip) = (P(st.ir.at(ai * cap * 128)), P(st.ip.at(ai * (cap / POOL + 1) * 128)));
    let cs = |p: usize| -> Cs {
        let t: [f32; 32] = std::array::from_fn(|i| p as f32 * md.freq[i]);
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
        }
    });
    // each token picks its 512 best pools
    th.each(n, |t| unsafe {
        let np = (pos0 + t + 1) / POOL;
        let sel = b.sel.sl(t * TOP, TOP);
        *b.nsel.at(t) = np.min(TOP) as u32;
        if np <= TOP {
            for (i, s) in sel[..np].iter_mut().enumerate() {
                *s = i as u32;
            }
            return;
        }
        let q = b.big.at(t * BIG_A + 9344);
        let r = cs(pos0 + t);
        for h in 0..4 {
            rms(q.add(h * 128), q.add(h * 128), a.iqn.as_ptr(), 128);
            rope(q.add(h * 128), &r);
        }
        scratch(np * 8, |s| {
            let s = std::slice::from_raw_parts_mut(s as *mut u64, np);
            for (i, s) in s.iter_mut().enumerate() {
                let mut f = 0f32;
                for h in 0..4 {
                    f += dot(q.add(h * 128), ip.at(i * 128), 128).max(0.0);
                }
                // the larger score first, then the earlier pool: scores are never negative, so their bits sort
                *s = ((!f.to_bits()) as u64) << 32 | i as u64;
            }
            s.select_nth_unstable(TOP - 1);
            for (o, s) in sel.iter_mut().zip(s.iter()) {
                *o = *s as u32;
            }
            sel.sort_unstable();
        });
    });
    let hg = if n > SMALL { 4 } else { 1 };
    th.each(n * 16 / hg, |i| {
        scratch((TOP * 4 + 16) * 4, |w| unsafe {
            let (t, h0) = (i * hg / 16, i * hg % 16);
            let w = std::slice::from_raw_parts_mut(w as *mut f32, TOP * 4 + 16);
            let p = pos0 + t + 1;
            let sel = b.sel.sl(t * TOP, *b.nsel.at(t) as usize);
            for h in h0..h0 + hg {
                let (kh, q) = (h / 8 * cap * HD, b.big.at(t * BIG_A + h * 512));
                attend(kc.at(kh), vc.at(kh), q, sel, p / POOL * POOL, p, w, b.att.at(t * 2 * D + h * HD));
            }
        })
    });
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

/// Picks each token's experts and groups the work by expert.
fn route(th: &Th, m: &Moe, b: &Buf, n: usize) {
    let (c, gs) = if n > SMALL { (1, 8) } else { (4, 1) };
    th.each(n.div_ceil(gs) * c, |i| unsafe {
        for t in i / c * gs..(i / c * gs + gs).min(n) {
            for e in i % c * NE / c..(i % c + 1) * NE / c {
                *b.lg.at(t * NE + e) = dot(m.router.as_ptr().add(e * D), b.mix.at(t * D), D);
            }
        }
    });
    th.each(n, |t| unsafe {
        let l = b.lg.sl(t * NE, NE);
        let mut id: [u32; NE] = std::array::from_fn(|i| i as u32);
        id.select_nth_unstable_by(NU - 1, |a, b| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b)));
        id[..NU].sort_unstable();
        let mx = id[..NU].iter().fold(f32::MIN, |m, &e| m.max(l[e as usize]));
        let ex: [f32; NU] = std::array::from_fn(|i| (l[id[i] as usize] - mx).exp());
        let s: f32 = ex.iter().sum();
        for i in 0..NU {
            *b.route.at(t * NU + i) = (id[i], ex[i] / s);
        }
        *b.sg.at(t) = sigmoid(dot(m.sgate.as_ptr(), b.mix.at(t * D), D));
    });
    th.one(|| unsafe {
        let j = &mut b.jobs.sl(0, 1)[0];
        j.clear();
        let mut by: Vec<Vec<u32>> = vec![vec![]; NE];
        for p in 0..n * NU {
            by[(*b.route.at(p)).0 as usize].push(p as u32);
        }
        by.push((n * NU..n * NU + n).map(|p| p as u32).collect()); // the shared expert: everyone
        for (e, v) in by.iter().enumerate() {
            for v in v.chunks(if n > SMALL { 64 } else { SMALL }) {
                j.push(Job { e, tk: v.to_vec(), p0: 0 });
            }
        }
        // the longest first, so the last items to finish are short
        j.sort_by_key(|j| std::cmp::Reverse(j.tk.len()));
        let mut p = 0;
        for j in j.iter_mut() {
            j.p0 = p;
            p += j.tk.len();
        }
    });
}
fn moe(th: &Th, m: &Moe, b: &Buf, n: usize, lp: &mut Lap) {
    route(th, m, b, n);
    lp.lap(7);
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
                (_, false) => &m.sgu,
                (_, true) => &m.sdown,
            };
            let k = if down { 2 } else { 1 };
            w8_vec(w, r * k, (r + 16) * k, x, y)
        };
        th.each(nj * 4, |i| {
            let j = &jobs[i / 4];
            let k = j.tk.len();
            let x: [Vx; SMALL] = std::array::from_fn(|v| b.qx.vx(tok(j.tk[v.min(k - 1)])));
            let y: [*mut f32; SMALL] = std::array::from_fn(|v| b.gu.at((j.p0 + v) * 1024));
            run(j.e, false, i % 4 * 16, &x[..k], &y[..k]);
        });
        th.each(nj, |i| unsafe {
            for v in jobs[i].p0..jobs[i].p0 + jobs[i].tk.len() {
                silu_mul(b.gu.at(v * 1024), b.gu.at(v * 1024 + 512), 512);
                b.qd.put(v, b.gu.at(v * 1024));
            }
        });
        th.each(nj * 4, |i| {
            let j = &jobs[i / 4];
            let k = j.tk.len();
            let x: [Vx; SMALL] = std::array::from_fn(|v| b.qd.vx(j.p0 + v.min(k - 1)));
            let y: [*mut f32; SMALL] = std::array::from_fn(|v| b.pair.at(j.tk[v.min(k - 1)] as usize * D));
            run(j.e, true, i % 4 * 16, &x[..k], &y[..k]);
        });
    } else {
        th.each(nj, |i| unsafe { expert_batch(th.sme, m, b, &jobs[i], tok) });
    }
    lp.lap(8);
    th.each(n, |t| unsafe {
        let o = b.out.at(t * D);
        std::ptr::write_bytes(o, 0, D);
        for i in t * NU..(t + 1) * NU {
            axpy(o, (*b.route.at(i)).1, b.pair.at(i * D), D);
        }
        axpy(o, *b.sg.at(t), b.pair.at((n * NU + t) * D), D);
    });
    lp.lap(9);
}
/// One expert over up to 64 tokens: its weights expanded to int8, then gate and up, SiLU, down.
unsafe fn expert_batch(sme: bool, m: &Moe, b: &Buf, j: &Job, tok: impl Fn(u32) -> usize) {
    const A: usize = 1024 * D;
    scratch(A + 512 * D + 64 * D + 64 * 512 * 2 + 64 * 1024 * 4 + 64 * D * 4 + 1024 * 8 * 4 + D * 2 * 4, |s| unsafe {
        let k = j.tk.len();
        let (wg, wd) = (s as *mut i8, s.add(A) as *mut i8);
        let xp = wd.add(512 * D);
        let dq = xp.add(64 * D);
        let dp = dq.add(64 * 512);
        let gu = dp.add(64 * 512) as *mut f32;
        let dn = gu.add(64 * 1024);
        let rg = std::slice::from_raw_parts_mut(dn.add(64 * D), 1024 * D / SEG);
        let rd = std::slice::from_raw_parts_mut(dn.add(64 * D + rg.len()), D * 512 / SEG);
        let (pg, pd) = match &m.ex {
            _ if j.e == NE => (pan(&m.sgu), pan(&m.sdown)),
            Ex::W { gu, down } => (pan(&gu[j.e]), pan(&down[j.e])),
            Ex::K { gu, down } => {
                expand(gu, j.e, wg, rg);
                expand(down, j.e, wd, rd);
                (Pan { p: wg, cols: D, rs: rg.as_ptr() }, Pan { p: wd, cols: 512, rs: rd.as_ptr() })
            }
        };
        let mut xs = [0f32; 64 * D / SEG];
        let mut ds = [0f32; 64 * 512 / SEG];
        for g in 0..k.div_ceil(16) {
            let r = std::array::from_fn(|v| b.qx.q.at(tok(j.tk[(g * 16 + v).min(k - 1)]) * D) as *const i8);
            pack16(&r, D, xp.add(g * 16 * D));
            let r = std::array::from_fn(|v| b.qx.s.at(tok(j.tk[(g * 16 + v).min(k - 1)]) * D / SEG) as *const f32);
            pack_s(&r, D, xs.as_mut_ptr().add(g * 16 * D / SEG));
        }
        mul(sme, pg, 0, 1024, Pk { p: xp, xs: xs.as_ptr(), n: k }, gu, 1024);
        for v in 0..k {
            silu_mul(gu.add(v * 1024), gu.add(v * 1024 + 512), 512);
            quant(gu.add(v * 1024), 512, dq.add(v * 512), ds.as_mut_ptr().add(v * 2), None);
        }
        for g in 0..k.div_ceil(16) {
            pack16(&std::array::from_fn(|v| dq.add((g * 16 + v).min(k - 1) * 512) as *const i8), 512, dp.add(g * 8192));
            let r = std::array::from_fn(|v| ds.as_ptr().add((g * 16 + v).min(k - 1) * 2));
            pack_s(&r, 512, xs.as_mut_ptr().add(g * 32));
        }
        mul(sme, pd, 0, D, Pk { p: dp, xs: xs.as_ptr(), n: k }, dn, D);
        for v in 0..k {
            std::ptr::copy_nonoverlapping(dn.add(v * D), b.pair.at(j.tk[v] as usize * D), D);
        }
    })
}

impl Ngram {
    /// The byte offsets of the 16 table rows for the token at p: hashes of the last 2 and the last 3 tokens.
    fn rows(&self, tk: &[u32], p: usize) -> [usize; 16] {
        let mut c = [tk[p] as i64, 0, 0];
        let mut cut = false;
        for s in 1..3 {
            let t = if s <= p { tk[p - s] as i64 } else { -1 };
            cut |= t < 0 || t == self.eos;
            c[s] = if cut { self.eos } else { t };
        }
        let m = |i: usize| (c[i] as u64).wrapping_mul(self.mult[i]);
        let h = [m(0) ^ m(1), m(0) ^ m(1) ^ m(2)];
        std::array::from_fn(|i| self.at + (h[i / 8] % self.voc[i] + self.off[i]) as usize * 88)
    }
}
fn ngram(th: &Th, md: &Model, b: &Buf, st: &State, pos0: usize, n: usize, lp: &mut Lap) {
    let g = &md.ng;
    let tab = md.g.maps[g.part].as_ref().unwrap().all();
    let (ng, gs) = groups(n);
    th.each(n, |t| unsafe {
        for (i, o) in g.rows(&st.toks, pos0 + t).into_iter().enumerate() {
            gguf::row(6, &tab[o..o + 88], b.emb.sl(t * D + i * 128, 128));
        }
    });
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
    let zero = [0f32; 4];
    th.each(n, |t| unsafe {
        let (p, r, k) = (pos0 + t, b.res.at(t * D4), b.key.at(t * D4));
        for c in (0..D4).step_by(4) {
            let mut a = vdupq_n_f32(0.0);
            for j in 0..4 {
                let back = (3 - j) * 3;
                let x = if back <= p { st.ng.at((p - back) % RING * D4 + c) as *const f32 } else { zero.as_ptr() };
                a = vfmaq_f32(a, vld1q_f32(x), vld1q_f32(g.conv.as_ptr().add(j * D4 + c)));
            }
            let y = vaddq_f32(vld1q_f32(k.add(c)), vmulq_f32(a, sig4(a)));
            vst1q_f32(r.add(c), vaddq_f32(vld1q_f32(r.add(c)), y));
        }
    });
    lp.lap(10);
}
unsafe fn embed(md: &Model, t: u32, o: &mut [f32]) {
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
    mix(th, &ly.m1, b, n, add, lp);
    match &ly.tok {
        Tok::R(r) => rec(th, r, b, st, l - l / 4, n, lp),
        Tok::A(a) => attn(th, md, a, b, st, l / 4, pos0, n, lp),
    }
    mix(th, &ly.m2, b, n, true, lp);
    moe(th, &ly.moe, b, n, lp);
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
            embed(md, s.toks[pos0 + t], b.res.sl(t * D4, D));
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
/// The final mixer and the vocabulary, for rows a..n of the streams (at most 4 rows).
fn head(th: &Th, md: &Model, m: &Mixer, b: &Buf, a: usize, n: usize, lp: &mut Lap) {
    let k = n - a;
    assert!(k <= SMALL);
    if a > 0 {
        th.one(|| unsafe { std::ptr::copy(b.res.at(a * D4), b.res.at(0), k * D4) });
    }
    mix(th, m, b, k, false, lp);
    matmul(th, &md.out, &b.qx, k, b.logits, VOCAB);
    lp.lap(11);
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
