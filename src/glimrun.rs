//! Reading a prompt and writing a reply with Muse Glimmer 1.5. Each pass checks a small tree of guesses: the drafter says
//! what may follow the last token and what may follow that, and the likeliest ways go in, as many as are worth their time.
use crate::dflash::{Drafter, Lattice, TOP};
use crate::glimeye::Tower;
use crate::glimmer::{self, Buf, Model, PIC, PROF, State, VOCAB};
use crate::image::Pixmap;
use crate::pool::Pool;
use crate::q4::FEW;
use crate::run::Stats;
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

/// The most tokens of a picture: how far apart the pictures' ids are.
const CELLS: u32 = 4096;
#[derive(Clone, Copy)]
pub struct Conf {
    /// threads for reading and for writing
    pub pt: usize,
    pub dt: usize,
    pub block: usize,
    /// the most guesses a pass
    pub drafts: usize,
}
/// Seconds a pass of so many tokens takes, until that is measured (only the shape stays).
const TIMES: [(usize, f64); 9] = [(1, 0.094), (4, 0.099), (8, 0.108), (12, 0.122), (16, 0.142), (20, 0.166), (24, 0.186), (28, 0.212), (32, 0.240)];
/// and what each token adds a pass for each position before it (attention; measured at 20k)
const LOOK: f64 = 1.5e-7;
fn time(n: usize, at: usize) -> f64 {
    let i = TIMES.iter().position(|t| t.0 >= n).unwrap_or(TIMES.len() - 1).max(1);
    let ((a, x), (b, y)) = (TIMES[i - 1], TIMES[i]);
    x + (y - x) * (n as f64 - a as f64) / (b - a) as f64 + LOOK * (n * at) as f64
}
/// The guesses of a pass: each one's token, the one before it (0 is the last known token), and how likely all up to it are.
#[derive(Default)]
struct Tree {
    tok: Vec<u32>,
    up: Vec<usize>,
    p: Vec<f64>,
    /// the guess that the text goes on as it did before, if it is the tree's first
    again: Option<u32>,
}
/// Where the last tokens stood before: what followed them there may follow again.
#[derive(Clone, Copy, Default)]
struct Again<'a> {
    next: &'a [u32],
    /// how likely each token of it is if those before it were right
    p: f64,
}
/// The kinds of such places, by how many tokens are the same.
const SAME: [usize; 4] = [3, 5, 9, 17];
/// The latest place before the end of t where the most tokens (three at least) are the same: what follows it, and its kind.
fn again(t: &[u32]) -> Option<(&[u32], usize)> {
    let n = t.len();
    let (mut best, mut at) = (SAME[0] - 1, 0);
    for e in (SAME[0]..n).rev() {
        if t[e - 1] == t[n - 1] && t[e - 2] == t[n - 2] {
            let k = (0..e.min(SAME[3])).take_while(|&i| t[e - 1 - i] == t[n - 1 - i]).count();
            if k > best {
                (best, at) = (k, e);
                if k == SAME[3] {
                    break;
                }
            }
        }
    }
    let next = &t[at..(at + FEW).min(n)];
    // (a picture's rows are no guesses)
    let next = &next[..next.iter().position(|&t| t >= PIC).unwrap_or(next.len())];
    (at > 0 && !next.is_empty()).then(|| (next, SAME.iter().rposition(|&s| best >= s).unwrap()))
}
struct Open {
    p: f64,
    up: usize,
    tok: u32,
    /// its place and candidate in the lattice
    l: Option<(usize, usize)>,
    /// how many tokens of `Again` it ends
    a: Option<usize>,
}
impl Tree {
    /// The likeliest ways through the lattice and on as before, `most` guesses at most, as many as bring the most tokens a
    /// second.
    fn grow(&mut self, last: u32, l: &Lattice, a: Again, most: usize, scale: f64, extra: f64, at: usize) {
        (self.tok, self.up, self.p, self.again) = (vec![last], vec![0], vec![1.0], None);
        let mut open: Vec<Open> = vec![];
        // a guess's followers; `from`: its own place in the lattice, or None at the root
        let add = |open: &mut Vec<Open>, p: f64, up: usize, at: Option<usize>, from: usize, same: Option<usize>| {
            let mut on = same.and_then(|i| a.next.get(i).map(|&t| (i, t)));
            let mut sure = 0.0;
            if let Some(at) = at.filter(|&at| at < l.ids.len()) {
                for c in 0..TOP {
                    let (mut q, tok) = (l.p[at][from][c] as f64, l.ids[at][c]);
                    sure = q.max(sure);
                    let mut s = None;
                    if let Some((i, _)) = on.filter(|o| o.1 == tok) {
                        // both say so
                        q = 1.0 - (1.0 - q) * (1.0 - a.p);
                        (s, on) = (Some(i + 1), None);
                    }
                    if p * q > 0.004 {
                        open.push(Open { p: p * q, up, tok, l: Some((at, c)), a: s });
                    }
                }
            }
            if let Some((i, tok)) = on {
                open.push(Open { p: p * a.p * (1.0 - sure), up, tok, l: None, a: Some(i + 1) });
            }
        };
        add(&mut open, 1.0, 0, Some(0), 0, Some(0));
        let (mut sum, mut best) = (1.0, (1.0 / (time(1, at) * scale + extra), 1));
        while self.tok.len() <= most && !open.is_empty() {
            let i = (0..open.len()).max_by(|&a, &b| open[a].p.total_cmp(&open[b].p)).unwrap();
            let o = open.swap_remove(i);
            let me = self.tok.len();
            self.tok.push(o.tok);
            self.up.push(o.up);
            self.p.push(o.p);
            sum += o.p;
            let r = sum / (time(me + 1, at) * scale + extra);
            if r > best.0 {
                best = (r, me + 1);
            }
            add(&mut open, o.p, me, o.l.map(|l| l.0 + 1), o.l.map_or(0, |l| l.1), o.a);
        }
        self.tok.truncate(best.1);
        self.up.truncate(best.1);
        self.p.truncate(best.1);
        self.again = a.next.first().copied();
    }
    fn ways(&self) -> Vec<Vec<usize>> {
        let mut w: Vec<Vec<usize>> = vec![vec![0]];
        for i in 1..self.tok.len() {
            let mut v = w[self.up[i]].clone();
            v.push(i);
            w.push(v);
        }
        w
    }
}
pub struct Runner {
    pub md: Model,
    pub dr: Option<Drafter>,
    pub pool: Pool,
    pub b: Buf,
    pub st: State,
    pub c: Conf,
    pub stats: Stats,
    pub eye: Option<Tower>,
    /// the pictures seen: pixels' hash, first token id, tokens
    seen_pics: Vec<(u64, u32, usize)>,
    next_pic: u32,
    lat: Lattice,
    tree: Tree,
    /// how often the text went on as before, by kind
    seen: [f64; SAME.len()],
    /// a pass's time against TIMES, and a draft's with what follows it
    scale: f64,
    extra: f64,
}
impl Runner {
    pub fn new(md: Model, dr: Option<&Path>, cap: usize, c: Conf) -> Runner {
        let pool = Pool::new(crate::pool::all());
        Runner {
            dr: dr.filter(|_| c.drafts > 0).map(|p| Drafter::load(p, cap, c.block, pool.n)),
            b: Buf::new(c.block, cap, pool.n),
            st: State::new(cap),
            pool,
            md,
            c,
            stats: Stats::default(),
            eye: None,
            seen_pics: vec![],
            next_pic: PIC,
            lat: Lattice::default(),
            tree: Tree::default(),
            seen: [0.4, 0.6, 0.8, 0.95],
            scale: 1.0,
            extra: 0.02,
        }
    }
    pub fn logits(&self, row: usize) -> &[f32] {
        unsafe { self.b.logits.sl(row * VOCAB, VOCAB) }
    }
    /// The pictures' rows, each computed once while it is among the last ones: its first token id, and its count.
    pub fn see(&mut self, pics: Vec<Pixmap>) -> Vec<(u32, usize)> {
        let mut v = vec![];
        for p in pics {
            let h = p.rgb.iter().fold(p.w as u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
            let e = self.seen_pics.iter().find(|s| s.0 == h).copied().unwrap_or_else(|| {
                let rows = self.eye.as_ref().unwrap().see(&self.pool, self.c.pt, &p);
                let e = (h, self.next_pic, rows.len() / glimmer::D);
                self.next_pic = self.next_pic.checked_add(CELLS).unwrap();
                self.st.pics.push((e.1, rows));
                self.seen_pics.push(e);
                e
            });
            v.push((e.1, e.2));
        }
        // the oldest ones that this prompt has not are forgotten, and with them what was read from there on
        while self.seen_pics.len() > 24 {
            let Some(i) = self.seen_pics.iter().position(|s| !v.contains(&(s.1, s.2))) else { break };
            let id = self.seen_pics.remove(i).1;
            self.st.pics.retain(|p| p.0 != id);
        }
        v
    }
    /// Reads a prompt, but for what it has in common with the tokens before. Its last token's logits are in row 0 then.
    /// Returns how many tokens were not read again, or None if `go`, asked between blocks, stopped it.
    pub fn prompt(&mut self, toks: &[u32], mut go: impl FnMut(usize) -> bool) -> Option<usize> {
        let n = toks.len();
        let same = self.st.toks.iter().take(self.st.pos).zip(toks).take_while(|(a, b)| a == b).count().min(n - 1);
        self.st.pos = same;
        self.st.toks.truncate(same);
        if let Some(d) = &mut self.dr {
            d.cut(same);
        }
        while self.st.pos < n {
            let p = self.st.pos;
            if !go(p) {
                return None;
            }
            let k = self.c.block.min(n - p);
            let end = p + k == n;
            let nt = if k <= FEW { self.c.dt } else { self.c.pt };
            glimmer::forward(&self.pool, nt, &self.md, &self.st, &self.b, &toks[p..p + k], None, &[k - 1][..end as usize]);
            self.st.pos += k;
            self.st.toks.extend_from_slice(&toks[p..p + k]);
            if let Some(d) = &mut self.dr {
                // it looks back so far only
                let from = (n.saturating_sub(glimmer::WINDOW)).clamp(p, p + k) - p;
                d.feed(&self.pool, nt, self.b.taps, p + from, &(from..k).collect::<Vec<_>>());
            }
        }
        Some(same)
    }
    /// Runs t, the token picked last, and returns the tokens after it: `pick` is given each row of logits in order.
    pub fn write(&mut self, t: u32, mut pick: impl FnMut(&[f32]) -> u32, out: &mut Vec<u32>) {
        out.clear();
        let p = self.st.pos;
        let most = self.c.drafts.min(FEW - 1).min(self.st.cap - p - 1);
        let i = Instant::now();
        self.st.toks.truncate(p);
        self.st.toks.push(t);
        let before = again(&self.st.toks);
        let kind = before.map(|b| b.1);
        match &mut self.dr {
            Some(d) if most > 0 => {
                d.draft(&self.pool, self.c.dt, &self.md, t, crate::dflash::BLOCK.min(self.st.cap - p), &mut self.lat);
                let a = before.map_or(Again::default(), |(next, k)| Again { next, p: self.seen[k] });
                self.tree.grow(t, &self.lat, a, most, self.scale, self.extra, p);
            }
            _ => (self.tree.tok, self.tree.up, self.tree.p, self.tree.again) = (vec![t], vec![0], vec![1.0], None),
        }
        self.st.toks.pop();
        let t0 = i.elapsed().as_secs_f64();
        let ways = self.tree.ways();
        let n = ways.len();
        let i = Instant::now();
        glimmer::forward(&self.pool, self.c.dt, &self.md, &self.st, &self.b, &self.tree.tok, Some(&ways), &(0..n).collect::<Vec<_>>());
        let t1 = i.elapsed().as_secs_f64();
        self.scale += 0.05 * ((t1 / time(n, p)).min(2.0 * self.scale) - self.scale);
        let i = Instant::now();
        let mut at = 0;
        loop {
            let x = pick(self.logits(at));
            out.push(x);
            if let (1, Some(a), Some(k)) = (out.len(), self.tree.again, kind) {
                self.seen[k] += 0.05 * (((a == x) as usize as f64).clamp(0.02, 0.98) - self.seen[k]);
            }
            match (at + 1..n).find(|&j| self.tree.up[j] == at && self.tree.tok[j] == x) {
                Some(j) => at = j,
                None => break,
            }
        }
        let t2 = i.elapsed().as_secs_f64();
        let i = Instant::now();
        let way = &ways[at];
        glimmer::keep(&mut self.st, &self.b, way);
        let t3 = i.elapsed().as_secs_f64();
        let i = Instant::now();
        self.st.toks.extend(way.iter().map(|&j| self.tree.tok[j]));
        if let Some(d) = &mut self.dr {
            d.feed(&self.pool, self.c.dt, self.b.taps, p, way);
        }
        let t4 = i.elapsed().as_secs_f64();
        self.extra += 0.05 * ((t0 + t2 + t3 + t4).min(2.0 * self.extra) - self.extra);
        self.stats.passes += 1;
        self.stats.drafted += n - 1;
        self.stats.accepted += way.len() - 1;
        for (s, t) in self.stats.t.iter_mut().zip([t0, t1, t2, t3, t4]) {
            *s += t;
        }
    }
    /// The time of each part of the passes so far.
    pub fn prof(&self, n: usize) -> String {
        let v: Vec<f64> = self.b.prof.iter().map(|p| p.swap(0, Relaxed) as f64 / 1e3 / n as f64).collect();
        let s: Vec<_> = PROF.iter().zip(&v).map(|(n, t)| format!("{n} {t:.0}")).collect();
        format!("us each: {}  total {:.0}", s.join(", "), v.iter().sum::<f64>())
    }
}
/// The drafter's file: the one named, or the one beside the model.
pub fn drafter(model: &Path) -> Option<std::path::PathBuf> {
    match crate::arg("drafter") {
        Some(p) if p == "off" => None,
        Some(p) => Some(p.into()),
        None => beside(model, "dflash"),
    }
}
/// The first .gguf in the model's folder whose name begins so.
pub fn beside(model: &Path, name: &str) -> Option<std::path::PathBuf> {
    let d = std::fs::read_dir(model.parent()?).ok()?;
    let mut v: Vec<_> = d.flatten().map(|e| e.path()).collect();
    v.retain(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(name) && n.to_string_lossy().ends_with(".gguf")));
    v.sort();
    v.into_iter().next()
}
pub fn conf() -> Conf {
    let num = crate::num;
    let n = crate::pool::all();
    Conf { pt: num("pt", n), dt: num("dt", n), block: num("block", 512).clamp(FEW, 2048), drafts: num("guesses", FEW - 1) }
}
/// a16 glimmer <model.gguf> tokens=<int32 file> [n=] [block=] [gen=] [rounds=] [guesses=] [dt=] [pt=] [dump= from= step=] [sizes=1]
pub fn cli(path: &str, tk: Vec<u32>) {
    let num = crate::num;
    let t = Instant::now();
    let path = Path::new(path);
    let md = Model::load(path);
    let c = conf();
    let (n, want) = (tk.len(), num("gen", 64));
    let dump = crate::arg("dump");
    let dr = if dump.is_some() { None } else { drafter(path) };
    let mut r = Runner::new(md, dr.as_deref(), n + want + 64, c);
    println!("loaded in {:.1} s", t.elapsed().as_secs_f64());
    let chain = |k: usize| (0..k).map(|i| (0..=i).collect()).collect::<Vec<Vec<usize>>>();
    if let Some(d) = dump {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(d).unwrap());
        let (from, step) = (num("from", 1).max(1), num("step", 1));
        r.prompt(&tk[..from], |_| true);
        while r.st.pos < n {
            let k = step.min(n - r.st.pos).min(FEW);
            let w = chain(k);
            glimmer::forward(&r.pool, c.dt, &r.md, &r.st, &r.b, &tk[r.st.pos..r.st.pos + k], Some(&w), &w[k - 1]);
            glimmer::keep(&mut r.st, &r.b, &w[k - 1]);
            f.write_all(unsafe { std::slice::from_raw_parts(r.b.logits.0 as *const u8, k * VOCAB * 4) }).unwrap();
        }
        return;
    }
    let top = |l: &[f32]| l.iter().enumerate().fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0 as u32;
    for round in 0..num("rounds", 1) {
        r.st.pos = 0;
        let t = Instant::now();
        r.prompt(&tk, |_| true);
        let e = t.elapsed().as_secs_f64();
        println!("round {round}: read {n} tokens in {e:.2} s = {:.1} tok/s\n  {}", n as f64 / e, r.prof(n));
        let mut out = vec![top(r.logits(0))];
        let t = Instant::now();
        r.stats = Stats::default();
        let mut v = vec![];
        while out.len() <= want {
            r.write(*out.last().unwrap(), top, &mut v);
            out.extend_from_slice(&v);
        }
        let (e, k, s) = (t.elapsed().as_secs_f64(), out.len() - 1, r.stats);
        let m = s.passes.max(1);
        println!("round {round}: wrote {k} tokens in {e:.2} s = {:.1} tok/s\n  {}", k as f64 / e, r.prof(m));
        println!("  {} passes of {:.1}, {:.2} tokens each; ms a pass: draft {:.1}, pass {:.1}, pick {:.1}, keep {:.1}, feed {:.1}", s.passes,
            1.0 + s.drafted as f64 / m as f64, k as f64 / m as f64, s.t[0] * 1e3 / m as f64, s.t[1] * 1e3 / m as f64, s.t[2] * 1e3 / m as f64, s.t[3] * 1e3 / m as f64, s.t[4] * 1e3 / m as f64);
        println!("  ids {:?}\n  first {want} ids {:016x}", &out[..out.len().min(num("show", 24))], out.iter().take(want).fold(0u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3).rotate_left(5)));
        if crate::arg("sizes").is_some() {
            for k in [1, 4, 8, 12, 16, 20, 24, 28, 32] {
                let w = chain(k);
                let mut v = vec![];
                for _ in 0..num("sizes", 1) {
                    let t = Instant::now();
                    glimmer::forward(&r.pool, c.dt, &r.md, &r.st, &r.b, &tk[..k], Some(&w), &(0..k).collect::<Vec<_>>());
                    v.push(t.elapsed().as_secs_f64() * 1e3);
                }
                v.sort_by(f64::total_cmp);
                println!("passes of {k}: least {:.1} ms, middle {:.1}; {}", v[0], v[v.len() / 2], r.prof(v.len()));
            }
        }
    }
}
