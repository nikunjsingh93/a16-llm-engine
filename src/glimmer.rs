//! Muse Glimmer 1.5 30B: its weights and the forward pass. 52 plain blocks: attention (32 heads over 2 key heads, three
//! layers in four see the last 2,048 positions only), then a gated feed-forward, each normed before and after. ARM only.
use crate::bfatt::{self, HD, Kv, Run};
use crate::gguf::{Gguf, V, krow};
use crate::kern::{dot, sig_mul, sig4, silu_mul};
use crate::load::P;
use crate::pool::{Pool, Th};
use crate::q4::{FEW, Q4, Tmp, Xq, few, many};
use std::arch::aarch64::*;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub const L: usize = 52;
pub const D: usize = 6656;
pub const FF: usize = 3 * D;
pub const VOCAB: usize = 202048;
/// query heads, key heads
pub const NH: usize = 32;
pub const NK: usize = 2;
pub const A: usize = NH * HD;
/// the rows of the first product: queries, keys, values, gates
const QKVG: usize = 2 * A + 2 * NK * HD;
pub const WINDOW: usize = 2048;
pub const EPS: f32 = 1e-5;
/// the layers whose inputs the drafter reads
pub const TAPS: [usize; 5] = [2, 14, 26, 38, 50];
pub const BASE: f64 = 500_000.0;
/// token ids from here on are pictures' rows
pub const PIC: u32 = 1 << 24;

pub struct Layer {
    qkvg: Q4,
    out: Q4,
    gu: Q4,
    down: Q4,
    qn: Vec<f32>,
    kn: Vec<f32>,
    /// before and after attention, before and after the feed-forward
    norm: [Vec<f32>; 4],
    /// sees everything, and is told no positions
    far: bool,
}
pub struct Model {
    pub l: Vec<Layer>,
    pub out: Q4,
    pub onorm: Vec<f32>,
    embd: P<u8>,
    scale: f32,
    cap: f32,
}
pub fn is(g: &Gguf) -> bool {
    matches!(g.kv.get("general.architecture"), Some(V::S(s)) if s == b"muse-glimmer")
}
impl Model {
    pub fn load(path: &Path) -> Model {
        let mut g = Gguf::open(path);
        let int = |k: &str, v: usize| assert!(g.int(&format!("muse-glimmer.{k}")) == Some(v as i64), "this engine runs Muse Glimmer 1.5 30B only ({k})");
        int("block_count", L);
        int("embedding_length", D);
        int("feed_forward_length", FF);
        int("attention.sliding_window", WINDOW);
        let l = (0..L).map(|l| {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let q4 = |v: &[&str]| {
                let v: Vec<String> = v.iter().map(|s| n(s)).collect();
                Q4::open(&g, &v.iter().map(|s| &s[..]).collect::<Vec<_>>())
            };
            Layer {
                qkvg: q4(&["attn_q", "attn_k", "attn_v", "attn_gate"]),
                out: q4(&["attn_output"]),
                gu: q4(&["ffn_gate", "ffn_up"]),
                down: q4(&["ffn_down"]),
                qn: g.f32s(&n("attn_q_norm")),
                kn: g.f32s(&n("attn_k_norm")),
                norm: ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"].map(|s| g.f32s(&n(s))),
                far: l % 4 == 3,
            }
        });
        let l = l.collect();
        let out = Q4::open(&g, &["output.weight"]);
        let t = g.tensor("token_embd.weight");
        assert!(t.ty == 12 && t.cols == D && t.rows == VOCAB);
        let d = g.data(t);
        let embd = P::new(d.len());
        unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), embd.0, d.len()) };
        let f = |k: &str| match g.kv.get(k) {
            Some(V::F(x)) => *x as f32,
            _ => panic!("gguf: missing {k}"),
        };
        let (scale, cap) = (f("muse-glimmer.logit_scale"), f("muse-glimmer.final_logit_softcapping"));
        let onorm = g.f32s("output_norm.weight");
        g.maps.iter_mut().for_each(|m| *m = None);
        Model { l, out, onorm, embd, scale, cap }
    }
    /// A token's embedding, as the file has it.
    pub fn embed(&self, t: u32, o: &mut [f32]) {
        const RB: usize = D / 256 * 144;
        let (mut q, mut st, mut of) = ([0u8; D], [0f32; D / 16], [0f32; D / 16]);
        krow(12, unsafe { self.embd.sl(t as usize * RB, RB) }, &mut q, &mut st, &mut of);
        for i in 0..D {
            o[i] = st[i / 16] * q[i] as f32 - of[i / 16];
        }
    }
}
/// o = x / rms(x) * w
pub fn norm(x: *const f32, w: &[f32], o: *mut f32) {
    crate::dit::norm(x, w, None, EPS, o);
}
/// x += y / rms(y) * w
unsafe fn add_norm(x: *mut f32, y: *const f32, w: &[f32]) {
    unsafe {
        let n = w.len();
        let k = 1.0 / (dot(y, y, n) / n as f32 + 1e-8).sqrt();
        let (x, y) = (std::slice::from_raw_parts_mut(x, n), std::slice::from_raw_parts(y, n));
        for i in 0..n {
            x[i] += y[i] * k * w[i];
        }
    }
}
/// What the tokens read so far leave: their keys and values, for every position.
pub struct State {
    pub cap: usize,
    kv: Vec<[Kv; NK]>,
    /// how many tokens they are of
    pub pos: usize,
    pub toks: Vec<u32>,
    /// pictures' rows by their first id
    pub pics: Vec<(u32, Vec<f32>)>,
}
impl State {
    pub fn new(cap: usize) -> State {
        // (memory is taken as it is first used)
        State { cap, kv: (0..L).map(|_| [(); NK].map(|_| Kv::new(cap))).collect(), pos: 0, toks: vec![], pics: vec![] }
    }
}
/// Tokens of one pass that are guesses: for each, the pass's tokens on the way to it, itself last.
pub type Ways = [Vec<usize>];

pub struct Buf {
    most: usize,
    pub x: P<f32>,
    h: P<f32>,
    y: P<f32>,
    qb: P<u16>,
    a: P<f32>,
    z: P<f32>,
    gu: P<f32>,
    xq: Xq,
    tmp: Vec<Tmp>,
    at: Vec<P<f32>>,
    turn: P<f32>,
    /// [token][TAPS][D]: what the drafter reads
    pub taps: P<f32>,
    /// the keys and values of a pass of guesses: [layer][token][key head], and their last fours as attention reads them
    nk: P<u16>,
    nv: P<u16>,
    tail: Vec<[Kv; NK]>,
    pub logits: P<f32>,
    pub prof: [AtomicU64; PROF.len()],
}
pub const PROF: [&str; 8] = ["embed", "norms", "qkv", "heads", "attention", "out", "ffn", "logits"];
impl Buf {
    pub fn new(most: usize, cap: usize, nt: usize) -> Buf {
        let most = most.max(FEW);
        Buf {
            most,
            x: P::new(most * D),
            h: P::new(most * D),
            y: P::new(most * QKVG),
            qb: P::new(most * A),
            a: P::new(most * A),
            z: P::new(most * D),
            gu: P::new(most * 2 * FF),
            xq: { let mut x = Xq::new(most, FF); if std::env::var("A16_EXACT").is_ok() { x.exact(); } x },
            tmp: (0..nt).map(|_| Tmp::new(most)).collect(),
            at: (0..nt).map(|_| P::new(bfatt::room(cap + 64))).collect(),
            turn: P::new(most * HD),
            taps: P::new(most * TAPS.len() * D),
            nk: P::new(L * FEW * NK * HD),
            nv: P::new(L * FEW * NK * HD),
            tail: (0..FEW).map(|_| [(); NK].map(|_| Kv::new(FEW + 4))).collect(),
            logits: P::new(FEW * VOCAB),
            prof: Default::default(),
        }
    }
}
/// y[v] = w x[v] for the n vectors in xq, y's rows `stride` apart.
pub fn product(th: &Th, w: &Q4, xq: &Xq, n: usize, y: P<f32>, stride: usize, tmp: &[Tmp]) {
    if xq.is_exact() {
        th.each(w.rows / 64, |i| unsafe { _ = xq.plain(w, i * 4, i * 4 + 4, n, &|v| y.at(v * stride)) });
    } else if n <= FEW {
        th.each(w.rows / 64, |i| unsafe { few(th.sme, w, i * 4, i * 4 + 4, xq, n, &|v| y.at(v * stride)) });
    } else {
        th.each(w.rows / 32, |i| unsafe { many(th.sme, w, i * 2, i * 2 + 2, xq, n, y.at(i * 32), stride, &tmp[th.id]) });
    }
}
pub const fn za(n: usize) -> bool {
    n > 16
}
/// a = silu(gate) * up of n tokens, in pieces
pub fn gated(th: &Th, gu: P<f32>, n: usize) {
    const K: usize = FF / 6;
    th.each(n * 6, |i| unsafe {
        let g = gu.at(i / 6 * 2 * FF + i % 6 * K);
        silu_mul(g, g.add(FF), K);
    });
}
/// Runs n tokens after the st.pos there are. `ways`: they are guesses, and nothing of the state changes until `keep`
/// (n <= FEW); else they follow each other and their keys and values are stored. `rows`: the tokens whose logits are wanted.
pub fn forward(pool: &Pool, nt: usize, md: &Model, st: &State, b: &Buf, toks: &[u32], ways: Option<&Ways>, rows: &[usize]) {
    let (n, base) = (toks.len(), st.pos);
    assert!(n > 0 && n <= b.most && rows.len() <= FEW && ways.is_none_or(|w| w.len() == n && n <= FEW));
    let pos = |t: usize| base + ways.map_or(t, |w| w[t].len() - 1);
    // where the guesses' own positions begin to count: the four that the state's last position is in
    let cut = base / 4 * 4;
    pool.run(nt, &|th: &Th| {
        let t = std::cell::Cell::new(std::time::Instant::now());
        let lap = |i: usize| {
            if th.id == 0 {
                b.prof[i].fetch_add(t.get().elapsed().as_nanos() as u64, Relaxed);
                t.set(std::time::Instant::now());
            }
        };
        th.each(n, |t| unsafe {
            let h = b.h.sl(t * D, D);
            if toks[t] >= PIC {
                let p = st.pics.iter().rev().find(|p| p.0 <= toks[t]).unwrap();
                h.copy_from_slice(&p.1[(toks[t] - p.0) as usize * D..][..D]);
            } else {
                md.embed(toks[t], h);
            }
            const ONE: [f32; D] = [1.0; D];
            norm(h.as_ptr(), &ONE, b.x.at(t * D));
            bfatt::turns(pos(t), BASE, b.turn.sl(t * HD, HD));
        });
        lap(0);
        for (li, l) in md.l.iter().enumerate() {
            th.each(n, |t| unsafe {
                if let Some(i) = TAPS.iter().position(|&x| x == li) {
                    std::ptr::copy_nonoverlapping(b.x.at(t * D), b.taps.at((t * TAPS.len() + i) * D), D);
                }
                norm(b.x.at(t * D), &l.norm[0], b.h.at(t * D));
            });
            b.xq.set(th, n, D, za(n), |v| b.h.at(v * D));
            lap(1);
            product(th, &l.qkvg, &b.xq, n, b.y, QKVG, &b.tmp);
            lap(2);
            // fours of positions, so that no two threads write into one
            let group = if ways.is_some() { 1 } else { 4 };
            let first = if ways.is_some() { 0 } else { base % 4 };
            th.each((first + n).div_ceil(group), |g| unsafe {
                for t in (g * group).max(first) - first..((g + 1) * group - first).min(n) {
                    let y = b.y.at(t * QKVG);
                    let turn = b.turn.sl(t * HD, HD);
                    let mut q = [[0f32; HD]; 2];
                    for h in 0..NH {
                        norm(y.add(h * HD), &l.qn, q[h % 2].as_mut_ptr());
                        if !l.far {
                            bfatt::rope(&mut q[h % 2], turn, true);
                        }
                        if h % 2 == 1 {
                            bfatt::pair(q[0].as_ptr(), q[1].as_ptr(), b.qb.at(t * A + (h - 1) * HD));
                        }
                    }
                    for h in 0..NK {
                        let at = ((li * FEW + t % FEW) * NK + h) * HD;
                        let (mut k, mut kv) = ([0f32; HD], [[0u16; HD]; 2]);
                        norm(y.add(A + h * HD), &l.kn, k.as_mut_ptr());
                        if !l.far {
                            bfatt::rope(&mut k, turn, true);
                        }
                        bfatt::to_bf16(kv[0].as_mut_ptr(), k.as_ptr(), HD);
                        bfatt::to_bf16(kv[1].as_mut_ptr(), y.add(A + (NK + h) * HD), HD);
                        if ways.is_some() {
                            b.nk.sl(at, HD).copy_from_slice(&kv[0]);
                            b.nv.sl(at, HD).copy_from_slice(&kv[1]);
                        } else {
                            st.kv[li][h].put(base + t, kv[0].as_ptr(), kv[1].as_ptr());
                        }
                    }
                }
            });
            if let Some(w) = ways {
                th.each(n * NK, |i| unsafe {
                    let (t, h) = (i / NK, i % NK);
                    for p in cut..base {
                        let mut kv = [[0u16; HD]; 2];
                        st.kv[li][h].get(p, kv[0].as_mut_ptr(), kv[1].as_mut_ptr());
                        b.tail[t][h].put(p - cut, kv[0].as_ptr(), kv[1].as_ptr());
                    }
                    for (p, &s) in w[t].iter().enumerate() {
                        let at = ((li * FEW + s) * NK + h) * HD;
                        b.tail[t][h].put(base - cut + p, b.nk.at(at), b.nv.at(at));
                    }
                });
            }
            lap(3);
            // a token's query heads eight at a time
            const E: usize = NH / 8;
            th.each(n * E, |i| unsafe {
                let (t, e) = (i / E, i % E);
                let (p, h) = (pos(t), e * NK / E);
                let a = if l.far { 0 } else { (p + 1).saturating_sub(WINDOW) };
                let g = a / 4;
                let kv = st.kv[li][h];
                let runs = match ways {
                    None => [Run { kv, a: g, b: p / 4 + 1 }, Run { kv, a: 0, b: 0 }],
                    Some(_) => [Run { kv, a: g, b: cut / 4 }, Run { kv: b.tail[t][h], a: 0, b: (p - cut) / 4 + 1 }],
                };
                let o = b.a.at(t * A + e * 8 * HD);
                bfatt::attend::<4>(b.qb.at(t * A + e * 8 * HD), &runs, a - g * 4, p + 1 - g * 4, b.at[th.id].0, o);
                sig_mul(o, b.y.at(t * QKVG + A + 2 * NK * HD + e * 8 * HD), 8 * HD);
            });
            lap(4);
            b.xq.set(th, n, A, za(n), |v| b.a.at(v * A));
            product(th, &l.out, &b.xq, n, b.z, D, &b.tmp);
            lap(5);
            th.each(n, |t| unsafe {
                add_norm(b.x.at(t * D), b.z.at(t * D), &l.norm[1]);
                norm(b.x.at(t * D), &l.norm[2], b.h.at(t * D));
            });
            b.xq.set(th, n, D, za(n), |v| b.h.at(v * D));
            lap(1);
            product(th, &l.gu, &b.xq, n, b.gu, 2 * FF, &b.tmp);
            gated(th, b.gu, n);
            b.xq.set(th, n, FF, za(n), |v| b.gu.at(v * 2 * FF));
            product(th, &l.down, &b.xq, n, b.z, D, &b.tmp);
            lap(6);
            th.each(n, |t| unsafe { add_norm(b.x.at(t * D), b.z.at(t * D), &l.norm[3]) });
            lap(1);
        }
        if !rows.is_empty() {
            let m = rows.len();
            th.each(m, |i| norm(b.x.at(rows[i] * D), &md.onorm, b.h.at(i * D)));
            b.xq.set(th, m, D, za(m), |v| b.h.at(v * D));
            product(th, &md.out, &b.xq, m, b.logits, VOCAB, &b.tmp);
            const K: usize = VOCAB / 16;
            th.each(m * 16, |i| unsafe { soft_cap(b.logits.at(i * K), K, md.scale, md.cap) });
            lap(7);
        }
    });
}
/// x = c tanh(k x / c)
unsafe fn soft_cap(x: *mut f32, n: usize, k: f32, c: f32) {
    unsafe {
        for i in (0..n).step_by(4) {
            let s = sig4(vmulq_n_f32(vld1q_f32(x.add(i)), 2.0 * k / c));
            vst1q_f32(x.add(i), vmulq_n_f32(vfmaq_n_f32(vdupq_n_f32(-1.0), s, 2.0), c));
        }
    }
}
/// Makes the guesses along `way` (as `Ways` has them) part of the state.
pub fn keep(st: &mut State, b: &Buf, way: &[usize]) {
    for li in 0..L {
        for (p, &s) in way.iter().enumerate() {
            for h in 0..NK {
                let at = ((li * FEW + s) * NK + h) * HD;
                unsafe { st.kv[li][h].put(st.pos + p, b.nk.at(at), b.nv.at(at)) };
            }
        }
    }
    st.pos += way.len();
}
