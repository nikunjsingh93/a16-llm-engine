//! The drafter of Muse Glimmer 1.5 (DFlash-2): five blocks that guess up to 15 tokens at once. They attend to what they made of the
//! model's own layers for the tokens so far, and to each other's places; a selector then scores which guess follows which.
use crate::bfatt::{self, HD, Kv, Run};
use crate::gguf::Gguf;
use crate::glimmer::{self, A, BASE, D, EPS, FF, Model, NH, TAPS, VOCAB, WINDOW, gated, norm, product};
use crate::kern::{Pan, Pk, SEG, W8, dot, mul, pack_s, pack16, quant, segs};
use crate::load::{P, each_par};
use crate::pool::{Pool, Th};
use crate::q4::{Q4, Tmp, Xq};
use std::path::Path;

const L: usize = 5;
/// key heads
const NK: usize = 8;
/// the rows of a layer's first product: queries, keys, values
const QKV: usize = A + 2 * NK * HD;
/// tokens guessed at once, the last known one among them
pub const BLOCK: usize = 16;
/// guesses for a place
pub const TOP: usize = 16;
const RANK: usize = 256;
const GROUPS: usize = D / 16;
const MASK: u32 = 201818;

struct Conv {
    /// [side][tap][channel]
    base: Vec<f32>,
    proj: W8,
}
struct Layer {
    /// the keys' and values' rows alone are also read for the tokens so far
    q: Q4,
    kv: Q4,
    out: Q4,
    gu: Q4,
    down: Q4,
    qn: Vec<f32>,
    kn: Vec<f32>,
    norm: [Vec<f32>; 2],
    conv: [Conv; 2],
}
pub struct Drafter {
    l: Vec<Layer>,
    fc: Q4,
    cnorm: Vec<f32>,
    onorm: Vec<f32>,
    hid: W8,
    /// bf16, RANK a token
    pred: Vec<u16>,
    succ: Vec<u16>,
    kv: Vec<[Kv; NK]>,
    /// the tokens of positions from .. to are known to it
    from: usize,
    to: usize,
    tail: [Kv; NK],
    x: P<f32>,
    h: P<f32>,
    y: P<f32>,
    a: P<f32>,
    gu: P<f32>,
    qb: P<u16>,
    dy: P<f32>,
    xq: Xq,
    qi: P<i8>,
    qs: P<f32>,
    pi: P<i8>,
    ps: P<f32>,
    tmp: Vec<Tmp>,
    at: Vec<P<f32>>,
    logits: P<f32>,
    turn: P<f32>,
    block: usize,
}
/// What may follow the last token: for each place, its candidates and how likely each follows each of the place before
/// ([before][candidate]; the first place has one before it, the last token).
#[derive(Default)]
pub struct Lattice {
    pub ids: Vec<[u32; TOP]>,
    pub p: Vec<[[f32; TOP]; TOP]>,
}
/// A small matrix in bf16 or f32 as int8.
fn small(g: &Gguf, n: &str) -> W8 {
    let t = g.tensor(n);
    let w = W8::new(t.rows, t.cols);
    let (d, rb) = (g.data(t), t.cols * 2);
    assert_eq!(t.ty, 30, "{n} is not bf16");
    let p = P(std::ptr::from_ref(&w).cast_mut());
    each_par(t.rows, |r| {
        let mut o = vec![0f32; t.cols];
        crate::gguf::row(30, &d[r * rb..][..rb], &mut o);
        unsafe { (*p.at(0)).set_row(r, &o) };
    });
    w
}
impl Drafter {
    pub fn load(path: &Path, cap: usize, block: usize, nt: usize) -> Drafter {
        let g = Gguf::open(path);
        let is = |k: &str, v: usize| g.int(&format!("dflash.{k}")) == Some(v as i64);
        let same = is("block_count", L) && is("embedding_length", D) && is("block_size", BLOCK) && is("selector_rank", RANK);
        assert!(same && is("conv_group_size", D / GROUPS) && is("conv_kernel_size", 2) && is("attention.sliding_window", WINDOW), "this is not Muse Glimmer 1.5's drafter");
        assert!(g.ints("dflash.target_layers").iter().map(|&x| x as usize).eq(TAPS), "the drafter reads other layers");
        let l = (0..L).map(|l| {
            let n = |s: &str| format!("blk.{l}.{s}");
            let q4 = |v: &[&str]| {
                let v: Vec<String> = v.iter().map(|s| n(&format!("{s}.weight"))).collect();
                Q4::open(&g, &v.iter().map(|s| &s[..]).collect::<Vec<_>>())
            };
            Layer {
                q: q4(&["attn_q"]),
                kv: q4(&["attn_k", "attn_v"]),
                out: q4(&["attn_output"]),
                gu: q4(&["ffn_gate", "ffn_up"]),
                down: q4(&["ffn_down"]),
                qn: g.f32s(&n("attn_q_norm.weight")),
                kn: g.f32s(&n("attn_k_norm.weight")),
                norm: ["attn", "ffn"].map(|s| g.f32s(&n(&format!("{s}_norm.weight")))),
                conv: ["attn", "ffn"].map(|s| Conv { base: conv_base(&g, &n(&format!("{s}_conv_base"))), proj: small(&g, &n(&format!("{s}_conv_proj.weight"))) }),
            }
        });
        let half = |n: &str| {
            let t = g.tensor(n);
            assert!(t.ty == 30 && t.cols == RANK && t.rows == VOCAB);
            g.data(t).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>()
        };
        Drafter {
            l: l.collect(),
            fc: Q4::open(&g, &["fc.weight"]),
            cnorm: g.f32s("enc.output_norm.weight"),
            onorm: g.f32s("output_norm.weight"),
            hid: small(&g, "selector_hidden.weight"),
            pred: half("selector_predecessor.weight"),
            succ: half("selector_successor.weight"),
            kv: (0..L).map(|_| [(); NK].map(|_| Kv::new(cap))).collect(),
            from: 0,
            to: 0,
            tail: [(); NK].map(|_| Kv::new(BLOCK + 4)),
            x: P::new(BLOCK * D),
            h: P::new(block.max(BLOCK) * D),
            y: P::new(block.max(BLOCK) * QKV.max(D)),
            a: P::new(BLOCK * A.max(D)),
            gu: P::new(BLOCK * 2 * FF),
            qb: P::new(BLOCK * A),
            dy: P::new(BLOCK * 4 * GROUPS),
            xq: Xq::new(block.max(BLOCK), TAPS.len() * D),
            qi: P::new(BLOCK * D),
            qs: P::new(BLOCK * segs(D)),
            pi: P::new(BLOCK * D),
            ps: P::new(BLOCK * segs(D)),
            tmp: (0..nt).map(|_| Tmp::new(block)).collect(),
            at: (0..nt).map(|_| P::new(bfatt::room(WINDOW + 64))).collect(),
            logits: P::new(BLOCK * VOCAB),
            turn: P::new(block.max(BLOCK) * HD),
            block,
        }
    }
    /// Forgets the positions from p on.
    pub fn cut(&mut self, p: usize) {
        self.to = self.to.min(p);
        self.from = self.from.min(self.to);
    }
    /// Takes in what the model's layers held (`taps`) for tokens pos.., those of the rows `rows`.
    pub fn feed(&mut self, pool: &Pool, nt: usize, taps: P<f32>, pos: usize, rows: &[usize]) {
        let n = rows.len();
        if n == 0 {
            return;
        }
        assert!(n <= self.block);
        if pos != self.to {
            (self.from, self.to) = (pos, pos);
        }
        let s = &*self;
        pool.run(nt, &|th: &Th| {
            const T: usize = TAPS.len() * D;
            s.xq.set(th, n, T, glimmer::za(n), |v| taps.at(rows[v] * T));
            product(th, &s.fc, &s.xq, n, s.y, D, &s.tmp);
            th.each(n, |t| {
                norm(s.y.at(t * D), &s.cnorm, s.h.at(t * D));
                bfatt::turns(pos + t, BASE, unsafe { s.turn.sl(t * HD, HD) });
            });
            s.xq.set(th, n, D, glimmer::za(n), |v| s.h.at(v * D));
            for (l, kv) in s.l.iter().zip(&s.kv) {
                product(th, &l.kv, &s.xq, n, s.y, 2 * NK * HD, &s.tmp);
                // (fours of positions: no two threads write into one)
                th.each((pos % 4 + n).div_ceil(4), |g| {
                    for t in (g * 4).max(pos % 4) - pos % 4..((g + 1) * 4 - pos % 4).min(n) {
                        for h in 0..NK {
                            unsafe { l.store(s.y.at(t * 2 * NK * HD), h, s.turn.sl(t * HD, HD), &kv[h], pos + t) };
                        }
                    }
                });
            }
        });
        self.to = pos + n;
    }
    /// Guesses what follows `last`, the token at position self.to.
    pub fn draft(&mut self, pool: &Pool, nt: usize, md: &Model, last: u32, m: usize, o: &mut Lattice) {
        let m = m.min(BLOCK);
        let (pos, cut) = (self.to, self.to / 4 * 4);
        let s = &*self;
        let n = m - 1;
        o.ids.resize(n, [0; TOP]);
        o.p.resize(n, [[0.0; TOP]; TOP]);
        let mut un = vec![[0f32; TOP]; n];
        let (ids, ps, uns) = (P(o.ids.as_mut_ptr()), P(o.p.as_mut_ptr()), P(un.as_mut_ptr()));
        pool.run(nt, &|th: &Th| {
            th.each(m, |t| unsafe {
                md.embed(if t == 0 { last } else { MASK }, s.x.sl(t * D, D));
                bfatt::turns(pos + t, BASE, s.turn.sl(t * HD, HD));
            });
            for (l, kv) in s.l.iter().zip(&s.kv) {
                s.mix(th, m, l, 0);
                s.xq.set(th, m, D, false, |v| s.a.at(v * D));
                product(th, &l.q, &s.xq, m, s.y, QKV, &s.tmp);
                product(th, &l.kv, &s.xq, m, P(s.y.at(A)), QKV, &s.tmp);
                th.each(m * NH / 2, |i| unsafe {
                    let (t, h) = (i / (NH / 2), i % (NH / 2) * 2);
                    let mut q = [[0f32; HD]; 2];
                    for j in 0..2 {
                        norm(s.y.at(t * QKV + (h + j) * HD), &l.qn, q[j].as_mut_ptr());
                        bfatt::rope(&mut q[j], s.turn.sl(t * HD, HD), false);
                    }
                    bfatt::pair(q[0].as_ptr(), q[1].as_ptr(), s.qb.at(t * A + h * HD));
                });
                th.each(NK, |h| unsafe {
                    for p in cut.max(s.from)..pos {
                        let mut b = [[0u16; HD]; 2];
                        kv[h].get(p, b[0].as_mut_ptr(), b[1].as_mut_ptr());
                        s.tail[h].put(p - cut, b[0].as_ptr(), b[1].as_ptr());
                    }
                    for t in 0..m {
                        l.store(s.y.at(t * QKV + A), h, s.turn.sl(t * HD, HD), &s.tail[h], pos - cut + t);
                    }
                });
                th.each(m * NK, |i| unsafe {
                    let (t, h) = (i / NK, i % NK);
                    let a = (pos + t + 1).saturating_sub(WINDOW).max(s.from);
                    let g = (a / 4).min(cut / 4);
                    let runs = [Run { kv: kv[h], a: g, b: cut / 4 }, Run { kv: s.tail[h], a: 0, b: (pos - cut + m).div_ceil(4) }];
                    let e = h * NH / NK * HD;
                    bfatt::attend::<2>(s.qb.at(t * A + e), &runs, a - g * 4, pos + m - g * 4, s.at[th.id].0, s.a.at(t * A + e));
                });
                s.xq.set(th, m, A, false, |v| s.a.at(v * A));
                product(th, &l.out, &s.xq, m, s.h, D, &s.tmp);
                s.join(th, m, l, 0);
                s.mix(th, m, l, 1);
                s.xq.set(th, m, D, false, |v| s.a.at(v * D));
                product(th, &l.gu, &s.xq, m, s.gu, 2 * FF, &s.tmp);
                gated(th, s.gu, m);
                s.xq.set(th, m, FF, false, |v| s.gu.at(v * 2 * FF));
                product(th, &l.down, &s.xq, m, s.h, D, &s.tmp);
                s.join(th, m, l, 1);
            }
            th.each(m, |t| norm(s.x.at(t * D), &s.onorm, s.h.at(t * D)));
            s.xq.set(th, n, D, false, |v| s.h.at((v + 1) * D));
            product(th, &md.out, &s.xq, n, s.logits, VOCAB, &s.tmp);
            s.small(th, m, &s.hid, s.h, s.dy, RANK);
            th.each(n, |i| unsafe {
                let (a, b) = (&mut *ids.at(i), &mut *uns.at(i));
                top(s.logits.sl(i * VOCAB, VOCAB), a, b);
            });
            th.each(n, |i| unsafe {
                let gate = s.dy.sl((i + 1) * RANK, RANK);
                let row = |t: &[u16], i: u32| -> [f32; RANK] { std::array::from_fn(|r| f32::from_bits((t[i as usize * RANK + r] as u32) << 16)) };
                let next: [[f32; RANK]; TOP] = (*ids.at(i)).map(|t| row(&s.succ, t));
                for j in 0..if i == 0 { 1 } else { TOP } {
                    let mut c = row(&s.pred, if i == 0 { last } else { (*ids.at(i - 1))[j] });
                    c.iter_mut().zip(gate.iter()).for_each(|(c, g)| *c *= g);
                    let mut z: [f32; TOP] = std::array::from_fn(|k| dot(c.as_ptr(), next[k].as_ptr(), RANK) + (*uns.at(i))[k]);
                    let m = z.iter().fold(f32::MIN, |m, &x| m.max(x));
                    let sum: f32 = z.iter().map(|x| (x - m).exp()).sum();
                    z.iter_mut().for_each(|x| *x = (*x - m).exp() / sum);
                    (*ps.at(i))[j] = z;
                }
            });
        });
    }
    /// y = W x for a small matrix and the m rows of x (D wide).
    fn small(&self, th: &Th, m: usize, w: &W8, x: P<f32>, y: P<f32>, stride: usize) {
        let sg = segs(D);
        th.each(m, |t| unsafe { quant(x.at(t * D), D, self.qi.at(t * D), self.qs.at(t * sg), None) });
        th.one(|| unsafe {
            let v = |t: usize| t.min(m - 1);
            pack16(&std::array::from_fn(|t| self.qi.at(v(t) * D) as *const i8), D, self.pi.0);
            pack_s(&std::array::from_fn(|t| self.qs.at(v(t) * sg) as *const f32), D, self.ps.0);
        });
        let pk = Pk { p: self.pi.0, xs: self.ps.0, n: m, p2: std::ptr::null(), xs2: std::ptr::null() };
        th.each(w.rows / 32, |r| unsafe {
            mul(false, Pan { p: w.p, cols: D, rs: w.rs.as_ptr() }, r * 32, r * 32 + 32, pk, y.at(r * 32), stride);
        });
    }
    /// a = the first mixing of neighbours on the normed rows (kept in h; what it is mixed by, in dy)
    fn mix(&self, th: &Th, m: usize, l: &Layer, part: usize) {
        th.each(m, |t| norm(self.x.at(t * D), &l.norm[part], self.h.at(t * D)));
        self.small(th, m, &l.conv[part].proj, self.h, self.dy, 4 * GROUPS);
        th.each(m, |t| unsafe { self.conv(&l.conv[part], 0, t, self.a.sl(t * D, D), false) });
    }
    /// x += the second mixing, of the rows in h
    fn join(&self, th: &Th, m: usize, l: &Layer, part: usize) {
        th.each(m, |t| unsafe { self.conv(&l.conv[part], 1, t, self.x.sl(t * D, D), true) });
    }
    unsafe fn conv(&self, c: &Conv, side: usize, t: usize, o: &mut [f32], add: bool) {
        unsafe {
            let dy = self.dy.sl((t * 2 + side) * 2 * GROUPS, 2 * GROUPS);
            let base = &c.base[side * 2 * D..][..2 * D];
            let now = self.h.sl(t * D, D);
            let zero = [0f32; D];
            let before = if t > 0 { &*self.h.sl((t - 1) * D, D) } else { &zero[..] };
            for g in 0..GROUPS {
                let (a, b) = (dy[g], dy[GROUPS + g]);
                for i in g * 16..g * 16 + 16 {
                    let y = (a + base[i]) * now[i] + (b + base[D + i]) * before[i];
                    o[i] = if add { o[i] + y } else { y };
                }
            }
        }
    }
}
impl Layer {
    /// Norms, turns and stores a token's key of head h (at y, its value NK heads on).
    unsafe fn store(&self, y: *const f32, h: usize, turn: &[f32], kv: &Kv, p: usize) {
        unsafe {
            let (mut k, mut b) = ([0f32; HD], [[0u16; HD]; 2]);
            crate::dit::norm(y.add(h * HD), &self.kn, None, EPS, k.as_mut_ptr());
            bfatt::rope(&mut k, turn, false);
            bfatt::to_bf16(b[0].as_mut_ptr(), k.as_ptr(), HD);
            bfatt::to_bf16(b[1].as_mut_ptr(), y.add((NK + h) * HD), HD);
            kv.put(p, b[0].as_ptr(), b[1].as_ptr());
        }
    }
}
fn conv_base(g: &Gguf, n: &str) -> Vec<f32> {
    let t = g.tensor(n);
    assert!(t.ty == 0 && t.cols == D && t.rows == 2 && t.n3 == 2);
    g.f32s(n)
}
/// The TOP largest of l, the best first.
fn top(l: &[f32], ids: &mut [u32; TOP], v: &mut [f32; TOP]) {
    let mut c: Vec<(f32, u32)> = Vec::with_capacity(4 * TOP + 64);
    let mut th = f32::MIN;
    let cut = |c: &mut Vec<(f32, u32)>| {
        c.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        c.truncate(TOP);
        c[TOP - 1].0
    };
    for (b, x) in l.chunks(64).enumerate() {
        if x.iter().fold(f32::MIN, |m, &v| if v > m { v } else { m }) <= th {
            continue;
        }
        c.extend(x.iter().enumerate().filter(|(_, v)| **v > th).map(|(i, v)| (*v, (b * 64 + i) as u32)));
        if c.len() >= 4 * TOP {
            th = cut(&mut c);
        }
    }
    cut(&mut c);
    for i in 0..TOP {
        (v[i], ids[i]) = c[i];
    }
}
const _: () = assert!(D % SEG == 0);
