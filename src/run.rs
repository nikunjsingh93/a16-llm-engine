//! Reading a prompt and writing a reply: blocks, drafting with the model's own draft block, and verification.
use crate::load::{D, Model, VOCAB};
use crate::model::*;
use crate::pool::Pool;
use crate::vision::{CELL, Tower};
use std::time::Instant;

/// Thread counts and sizes.
#[derive(Clone, Copy)]
pub struct Conf {
    /// threads for reading and for writing
    pub pt: usize,
    pub dt: usize,
    pub block: usize,
    /// the most drafts a pass (0 to 3)
    pub drafts: usize,
}
#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub passes: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// seconds: the chain of drafts, the pass, picking, commit, the next draft
    pub t: [f64; 5],
}
/// how many pictures are kept, those of the running chat aside
const PICS: usize = 32;
/// how many states are kept
const KEPT: usize = 8;
/// Seconds a pass of 1 to 4 tokens takes, and a draft, until they are measured.
const TV: [f64; SMALL] = if cfg!(target_arch = "aarch64") { [0.030, 0.037, 0.044, 0.051] } else { [0.070, 0.081, 0.091, 0.097] };
const TD: f64 = if cfg!(target_arch = "aarch64") { 0.002 } else { 0.0036 };

pub struct Runner {
    pub md: &'static Model,
    pub pool: Pool,
    pub b: Buf,
    pub st: State,
    pub c: Conf,
    pub seen: Seen,
    /// the streams of the last token read, for the draft block
    tail: Vec<f32>,
    /// the next token's draft, how sure the block is of it
    next: Option<(u32, f32)>,
    /// seconds a pass of 1 to 4 tokens takes, and a draft
    tv: [f64; SMALL],
    td: f64,
    pub stats: Stats,
    /// asks a helper thread to fetch the n-gram rows of the last token of these
    fetch: std::sync::mpsc::Sender<([u32; 3], usize)>,
    /// states to go on from: position, state, and the last token's streams
    kept: Vec<(usize, Saved, Vec<f32>)>,
    pub tower: Option<Tower>,
    /// how many pictures were read
    seen_pics: u32,
}
impl Runner {
    pub fn new(md: &'static Model, cap: usize, c: Conf) -> Runner {
        let (fetch, rx) = std::sync::mpsc::channel::<([u32; 3], usize)>();
        std::thread::spawn(move || {
            crate::sys::aside();
            while let Ok((t, n)) = rx.recv() {
                prefetch(md, &t[..n], n - 1, n);
            }
        });
        Runner {
            md,
            pool: Pool::new(crate::pool::ALL),
            b: Buf::new(c.block.max(32)),
            st: State::new(cap),
            c,
            seen: Seen::new(),
            tail: vec![0.0; 4 * D],
            next: None,
            tv: TV,
            td: TD,
            stats: Stats::default(),
            kept: vec![],
            fetch,
            tower: None,
            seen_pics: 0,
        }
    }
    /// The token ids of these pictures' rows, the first of each and how many; reads those it does not know.
    pub fn see(&mut self, v: Vec<crate::image::Pixmap>) -> Vec<(u32, usize)> {
        let mut ids = vec![];
        for p in v {
            // (the last used is the last in the list)
            let pic = match self.st.pics.iter().position(|x| x.of == p) {
                Some(i) => self.st.pics.remove(i),
                None => {
                    self.seen_pics += 1;
                    let rows = self.tower.as_ref().unwrap().see(&self.pool, self.c.pt, &p);
                    Pic { id: self.seen_pics % ((u32::MAX - PIC) / CELLS), nx: p.w / CELL, ny: p.h / CELL, rows, of: p }
                }
            };
            ids.push((PIC + pic.id * CELLS, pic.nx * pic.ny));
            self.st.pics.push(pic);
        }
        let n = self.st.pics.len();
        self.st.pics.drain(..n.saturating_sub(PICS.max(ids.len())));
        ids
    }
    /// Has the n-gram rows of the last token in st.toks fetched.
    fn ahead(&self) {
        let t = &self.st.toks;
        let n = t.len().min(3);
        let mut a = [0; 3];
        a[..n].copy_from_slice(&t[t.len() - n..]);
        let _ = self.fetch.send((a, n));
    }
    pub fn logits(&self, row: usize) -> &[f32] {
        unsafe { self.b.logits.sl(row * VOCAB, VOCAB) }
    }
    /// Reads a prompt, going on from the longest kept state it starts with, and keeps the state at the places asked
    /// for. Returns how many tokens were not read again, or None if it was stopped.
    pub fn prompt(&mut self, toks: &[u32], keep: &[usize], mut go: impl FnMut(usize) -> bool) -> Option<usize> {
        let same = self.st.toks.iter().zip(toks).take_while(|(a, b)| a == b).count();
        // (the last token is always read, for its logits)
        let most = same.min(toks.len() - 1);
        let live = self.st.pos <= most;
        // positions past the common part are about to be overwritten
        self.kept.retain(|k| k.0 <= same);
        let best = self.kept.iter().enumerate().filter(|(_, k)| k.0 <= most).max_by_key(|(_, k)| k.0).map(|x| x.0);
        match best {
            Some(i) if !live || self.kept[i].0 > self.st.pos => {
                self.st.load(&self.kept[i].1, self.kept[i].0);
                self.tail.copy_from_slice(&self.kept[i].2);
            }
            _ if live => {}
            _ => self.st.clear(),
        }
        let had = self.st.pos;
        for &p in keep.iter().filter(|&&p| p > had && p < toks.len()).chain([&toks.len()]) {
            if !self.read(&toks[..p], &mut go) {
                return None;
            }
            if p < toks.len() {
                if self.kept.len() >= KEPT {
                    // the first is the system prompt's; after it, the oldest goes
                    self.kept.remove(1);
                }
                self.kept.push((p, self.st.save(), self.tail.clone()));
            }
        }
        Some(had)
    }
    /// Reads the tokens from st.pos on; the last one's logits are in row 0 afterwards. `go` is asked between blocks
    /// whether to go on. Returns false if it was stopped.
    pub fn read(&mut self, toks: &[u32], go: impl FnMut(usize) -> bool) -> bool {
        let (n, from) = (toks.len(), self.st.pos);
        self.st.toks.truncate(from);
        self.st.toks.extend_from_slice(&toks[from..]);
        self.st.look();
        self.st.spec = false;
        self.seen.note(toks);
        self.next = None;
        // the row before this read has its next token now
        if from > 0 && self.c.drafts > 0 {
            unsafe { self.b.res.sl(0, 4 * D) }.copy_from_slice(&self.tail);
            draft(&self.pool, self.c.dt, self.md, &self.st, &self.b, from - 1, &toks[from..from + 1], None);
        }
        let (md, ids) = (self.md, &toks[..n]);
        std::thread::scope(|s| {
            let next = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(from));
            for _ in 0..12.min((n - from).div_ceil(32)) {
                let next = next.clone();
                s.spawn(move || { crate::sys::aside(); loop {
                    let a = next.fetch_add(32, std::sync::atomic::Ordering::Relaxed);
                    if a >= n {
                        break;
                    }
                    prefetch(md, ids, a, a + 32);
                } });
            }
            self.blocks(toks, go)
        })
    }
    fn blocks(&mut self, toks: &[u32], mut go: impl FnMut(usize) -> bool) -> bool {
        let n = toks.len();
        while self.st.pos < n {
            let p = self.st.pos;
            if !go(p) {
                return false;
            }
            let k = self.c.block.min(n - p);
            let want = if p + k == n { Want::Last } else { Want::None };
            let nt = if k <= SMALL { self.c.dt } else { self.c.pt };
            forward(&self.pool, nt, self.md, &mut self.st, &self.b, k, want);
            self.tail.copy_from_slice(unsafe { self.b.res.sl((k - 1) * 4 * D, 4 * D) });
            let m = if p + k == n { k - 1 } else { k };
            if self.c.drafts > 0 && m > 0 {
                draft(&self.pool, self.c.pt, self.md, &self.st, &self.b, p, &toks[p + 1..p + 1 + m], None);
            }
        }
        true
    }
    /// Runs t, the token picked last, and returns the tokens after it: `pick` is given each row of logits in order.
    /// They are all in st.toks but the last, which the next call takes.
    pub fn write(&mut self, t: u32, mut pick: impl FnMut(&[f32]) -> u32, out: &mut Vec<u32>) {
        out.clear();
        let p = self.st.pos;
        let room = self.st.cap - p;
        let dmax = self.c.drafts.min(SMALL - 1).min(room - 1);
        self.seen.note(&[t]);
        self.st.toks.truncate(p);
        self.st.toks.push(t);
        if self.next.is_none() {
            self.ahead();
        }
        if self.c.drafts == 0 {
            self.st.spec = false;
            forward(&self.pool, self.c.dt, self.md, &mut self.st, &self.b, 1, Want::Last);
            out.push(pick(self.logits(0)));
            self.stats.passes += 1;
            return;
        }
        if self.next.is_none() {
            unsafe { self.b.res.sl(0, 4 * D) }.copy_from_slice(&self.tail);
            let s = Some(&self.seen);
            self.next = Some(draft(&self.pool, self.c.dt, self.md, &self.st, &self.b, p - 1, &[t], s));
        }
        let lap = Instant::now();
        // a chain of drafts, as long as one more is expected to pay
        let (mut d, mut c) = self.next.unwrap();
        let (mut ds, mut sum) = (vec![], 0.0);
        let mut surv = 1.0;
        while ds.len() < dmax {
            let g = ds.len();
            surv *= c as f64;
            // tokens a second now, against those of one more draft
            let (t0, t1) = (self.tv[g] + self.td, self.tv[g + 1] + self.td);
            if surv * t0 < (1.0 + sum) * (t1 - t0) {
                break;
            }
            ds.push(d);
            self.st.toks.push(d);
            self.ahead();
            sum += surv;
            if ds.len() == dmax || surv * 0.9 * t1 < (1.0 + sum) * (self.tv[(g + 2).min(3)] - self.tv[g + 1] + self.td) {
                break;
            }
            let s = Some(&self.seen);
            let i = Instant::now();
            (d, c) = draft(&self.pool, self.c.dt, self.md, &self.st, &self.b, p + g, &[d], s);
            self.td += 0.1 * (i.elapsed().as_secs_f64() - self.td);
        }
        self.stats.t[0] += lap.elapsed().as_secs_f64();
        self.st.spec = true;
        let n = 1 + ds.len();
        let i = Instant::now();
        forward(&self.pool, self.c.dt, self.md, &mut self.st, &self.b, n, Want::All);
        let e = i.elapsed().as_secs_f64();
        let v = &mut self.tv[n - 1];
        *v += 0.1 * (e.min(2.0 * *v) - *v);
        self.stats.t[1] += e;
        let lap = Instant::now();
        let mut acc = 0;
        loop {
            let x = pick(self.logits(acc));
            out.push(x);
            if acc == ds.len() || x != ds[acc] {
                break;
            }
            acc += 1;
        }
        self.stats.t[2] += lap.elapsed().as_secs_f64();
        let lap = Instant::now();
        commit(&self.pool, self.c.dt, self.md, &mut self.st, n, acc + 1);
        self.tail.copy_from_slice(unsafe { self.b.res.sl(acc * 4 * D, 4 * D) });
        self.st.toks.truncate(p + acc + 1);
        self.stats.t[3] += lap.elapsed().as_secs_f64();
        let lap = Instant::now();
        self.seen.note(out);
        self.st.toks.push(*out.last().unwrap());
        self.ahead();
        self.st.toks.pop();
        self.next = Some(draft(&self.pool, self.c.dt, self.md, &self.st, &self.b, p, out, Some(&self.seen)));
        self.stats.t[4] += lap.elapsed().as_secs_f64();
        self.stats.passes += 1;
        self.stats.drafted += ds.len();
        self.stats.accepted += acc;
    }
    pub fn times(&self) -> String {
        let t: Vec<_> = self.tv.iter().map(|t| format!("{:.1}", t * 1e3)).collect();
        format!("ms a pass of 1-4 tokens: {}; a draft {:.1}", t.join(" "), self.td * 1e3)
    }
}
