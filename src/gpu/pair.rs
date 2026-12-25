//! Mistral 5 Nano on two computers with an NVIDIA card each, joined by a network. Both go through the same steps with the same
//! streams. Of every layer a card makes half of the heads and half of the feed-forward; after each the halves are swapped.
//! An expert is run by a computer that has it. Who has what is worked out by both alike (`Dir`), so nothing need be said.
use super::card::{open, put};
use super::*;
use crate::gpu::cuda::{Cu, Event, Lane};
use crate::model::{CELLS, PIC};
use std::io::{ErrorKind::WouldBlock, Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// heads of a DeltaProduct layer on a card, their channels and outputs, numbers of a token's row of products
const HS: usize = H / 2;
const CS: usize = C / 2;
const GS: usize = HS * 64;
const YS: usize = CS + GS + 64;
/// the same of an attention layer
const GA: usize = NH / 2 * HD;
const YA: usize = GA + 2 * HD + 128;
/// a layer's state in bytes; tokens a pass at most of which only the first may be kept (`keep`; three more fit in `past`)
const STATE: usize = HS * 64 * 128 * 4;
pub const DRAFT: usize = 5;
/// places for kept states (about 0.7 MB a DeltaProduct layer each, on both computers), and the bytes of one
pub const PLACES: usize = 6;
const HELD: usize = STATE + 8 * CS * 4;
/// how many of the first computer's eighths of the output table a guess is chosen from (tokens with low numbers are common)
const COMMON: usize = 2;
/// Guesses go on while they are all right with at least this chance.
fn unsure() -> f32 { static F: std::sync::OnceLock<f32> = std::sync::OnceLock::new(); *F.get_or_init(|| std::env::var("A16_UNSURE").ok().and_then(|s| s.parse().ok()).unwrap_or(0.4)) }
/// The largest of these logits, and its chance.
fn top(v: &[f32]) -> (usize, f32) {
    let m = v.iter().copied().fold(f32::MIN, f32::max);
    let s: f32 = v.iter().map(|x| x - m).filter(|&x| x > -20.0).map(f32::exp).sum();
    (v.iter().position(|&x| x == m).unwrap(), 1.0 / s)
}
/// tokens whose logits are worked out together
const LR: usize = 4;
/// Attention: how many tokens choose their positions at once; the bytes of a position in a layer's caches (key, value, index key).
const PICK: usize = 16;
const INDEX: usize = 128 * 4;
const KEYS: usize = HD * 4 + INDEX;
/// How many positions have their keys and values on the card at most. (With the shelf the later ones cost little, and the card has
/// more use for experts.)
const CLOSE: usize = 12288;
/// The shelf: places a layer has, and after how many turns (one for each layer and pass) a place counts as not read lately.
const SHELF: usize = 4096;
const OLD: usize = 128;
/// how many experts a card keeps when the longest context is full
const LEFT: usize = 32;

/// How many tokens a long reading takes through a layer together, at most (`Pair::long`): the more, the less often an expert is
/// sent to the card. (A16_WIDE: a test, a multiple of MOST; the same on both computers.)
fn wide() -> usize { static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *F.get_or_init(|| std::env::var("A16_WIDE").ok().and_then(|s| s.parse().ok()).unwrap_or(2048).max(MOST)) }

// ---- the network ----
/// Thunderbolt's network driver holds back small packets (up to a millisecond) until others follow. So while a pass runs, a
/// thread on both sides sends a few bytes on a second connection all the time: a question and its answer then take 45 us, not 700.
struct Link { f: TcpStream, last: Arc<AtomicU64>, from: Instant,
    /// how long the other computer may be silent when it is to say something
    patience: Duration }
fn beat() -> Duration { Duration::from_micros(std::env::var("A16_BEAT").ok().and_then(|s| s.parse().ok()).unwrap_or(15)) }
impl Link {
    /// `nt`: the threads that run experts, on the cores after the first.
    fn new(f: TcpStream, mut beat_: TcpStream, nt: usize, help: bool) -> Link {
        for s in [&f, &beat_] { s.set_nodelay(true).unwrap(); s.set_nonblocking(true).unwrap(); #[cfg(target_os = "linux")] crate::sys::quick(s); }
        let (last, from) = (Arc::new(AtomicU64::new(0)), Instant::now());
        let l = last.clone();
        std::thread::spawn(move || {
            // (the last core, or its second thread if the experts need the core)
            let n = crate::pool::usual().0;
            crate::pool::here(if nt + 1 < n { n - 1 } else { crate::pool::all() - 1 });
            let (every, mut b) = (beat(), [0; 4096]);
            let (mut next, mut heard) = (Instant::now(), Instant::now());
            loop {
                let _ = beat_.write(&[0; 64]);
                while let Ok(n) = beat_.read(&mut b) { if n > 0 { heard = Instant::now(); } if n < 4096 { break; } }
                // (switched off or asleep: the second computer must not keep its memory full for nothing)
                if help && heard.elapsed().as_secs() > 120 { eprintln!("the first computer has been silent for two minutes"); std::process::exit(3) }
                // (between passes, slowly)
                if from.elapsed().as_micros() as u64 > l.load(Relaxed) + 100_000 { std::thread::sleep(Duration::from_micros(200)); }
                next += every;
                let now = Instant::now();
                if next < now { next = now; }
                while Instant::now() < next { std::hint::spin_loop(); }
            }
        });
        Link { f, last, from, patience: Duration::from_secs(300) }
    }
    #[inline]
    fn idle(&mut self) { std::hint::spin_loop(); }
    /// Sends one and receives the other, together.
    fn swap(&mut self, out: &[u8], inp: &mut [u8]) {
        let (mut o, mut i, mut k, mut since) = (0, 0, 0u32, None::<Instant>);
        self.last.store(self.from.elapsed().as_micros() as u64, Relaxed);
        while o < out.len() || i < inp.len() {
            let mut idle = true;
            if o < out.len() { match self.f.write(&out[o..]) { Ok(n) if n > 0 => { o += n; idle = false; } Err(e) if e.kind() == WouldBlock => {} e => lost(e) } }
            if i < inp.len() { match self.f.read(&mut inp[i..]) { Ok(n) if n > 0 => { i += n; idle = false; } Err(e) if e.kind() == WouldBlock => {} e => lost(e) } }
            if !idle { since = None; continue; }
            self.idle();
            k = k.wrapping_add(1);
            if k % 4096 == 0 && since.get_or_insert_with(Instant::now).elapsed() > self.patience { lost(Ok(0)) }
        }
    }
}
fn lost(e: std::io::Result<usize>) -> ! {
    eprintln!("the other computer is gone ({e:?})");
    std::process::exit(3)
}
fn raw<T>(p: P<T>, i: usize, n: usize) -> &'static mut [u8] { unsafe { std::slice::from_raw_parts_mut(p.at(i) as *mut u8, n * size_of::<T>()) } }

// ---- who has which expert ----
/// What a computer has, in memory or on its card: whose each place is; and what is on its way, in this order. (`has` only
/// when it has come.) With each the expert that made way for it.
struct Set { slots: Vec<usize>, has: Vec<bool>, fly: VecDeque<(usize, usize)> }
impl Set {
    fn new(n: usize) -> Set { Set { slots: vec![NONE; n], has: vec![false; XL * NE], fly: VecDeque::new() } }
    /// Gives place i to x: who had it.
    fn give(&mut self, i: usize, x: usize) -> usize {
        let o = std::mem::replace(&mut self.slots[i], x);
        if o != NONE { self.has[o] = false; }
        o
    }
}
const NONE: usize = usize::MAX;
/// What a side is to do: read an expert from the file now, or when there is time; put one on the card; hurry with one that
/// waits to be read. (side, what, place, expert)
#[derive(Clone, Copy, PartialEq)]
enum Do { Now, Later, Card, Hurry }
type Task = (usize, Do, usize, usize);
/// From this many tokens a pass on the cards also run experts that are sent to them for it.
const MANY: usize = 16;
/// What both computers have, kept alike on both.
struct Dir {
    ram: [Set; 2], card: [Set; 2],
    /// how many of the cards' places the context leaves; for whom some went before their expert had come: how many were on their way
    open: [usize; 2], late: [usize; 2],
    /// on its way anywhere: it must stay where it is
    fly: Vec<bool>,
    /// how much each was used, older uses counting less; what a use counts now
    score: Vec<f64>, unit: f64, uses: Vec<f32>, stamp: Vec<u32>, turn: u32, pass: u32, few: bool,
    /// the processors: work in this pass, time for a unit of it, time a pass lately
    sum: [f64; 2], rate: [f64; 2], load: [f64; 2],
    asked: u64, missed: u64, hot: u64,
    /// how long each computer takes to send an expert to its card (seconds)
    each: [f64; 2],
}
impl Dir {
    fn new(room: [usize; 2], card: [usize; 2]) -> Dir {
        Dir { ram: room.map(Set::new), card: card.map(Set::new), open: card, late: [0; 2], fly: vec![false; XL * NE], score: vec![0.0; XL * NE], unit: 1.0, uses: vec![0.0; XL * NE], stamp: vec![0; XL * NE], turn: 0, pass: 0, few: false,
            sum: [0.0; 2], rate: [1.0; 2], load: [0.0; 2], asked: 0, missed: 0, hot: 0, each: [0.0005; 2] }
    }
    /// The start: all of the experts, as far as there is room, by how much each was `used` before. The most used also go to
    /// the cards; of the others both computers get as much work, as long as there is room.
    fn fill(&mut self, all: &[usize], used: &[f32]) -> Vec<Task> {
        let mut o = vec![];
        let mut v = all.to_vec();
        // (a stable sort: those never used stay spread over the layers)
        v.sort_by(|&a, &b| used[b].total_cmp(&used[a]));
        let sum: f64 = used.iter().map(|&u| u as f64).sum();
        // (counts like this many passes)
        if sum > 0.0 { for &x in all { self.score[x] = used[x] as f64 / sum * (28 * K * 60) as f64; } }
        let r = [0, 1].map(|s: usize| self.ram[s].slots.len());
        let (mut n, mut c, mut w) = ([0; 2], [0; 2], [0.0; 2]);
        for &x in &v {
            let to = (0..2).filter(|&s| used[x] > 0.0 && c[s] < self.card[s].slots.len()).min_by_key(|&s| c[s]);
            let hot = to.is_some();
            let s = if let Some(s) = to { s } else if self.score[x] > 0.0 { (w[1] < w[0]) as usize } else { (n[1] * r[0] < n[0] * r[1]) as usize };
            let s = if n[s] < r[s] { s } else { 1 - s };
            if n[s] == r[s] { break; }
            (self.ram[s].slots[n[s]], self.ram[s].has[x]) = (x, true);
            o.push((s, Do::Later, n[s], x));
            n[s] += 1;
            if hot && c[s] < self.card[s].slots.len() {
                (self.card[s].slots[c[s]], self.card[s].has[x]) = (x, true);
                o.push((s, Do::Card, c[s], x));
                c[s] += 1;
            } else { w[s] += self.score[x]; }
        }
        o
    }
    /// When all that has come: the most used of the rest, in place of those that the cards have.
    fn rest(&mut self, all: &[usize], used: &[f32]) -> Vec<Task> {
        let mut v: Vec<usize> = all.iter().copied().filter(|&x| !self.ram[0].has[x] && !self.ram[1].has[x]).collect();
        v.sort_by(|&a, &b| used[b].total_cmp(&used[a]));
        let free: Vec<Vec<usize>> = (0..2).map(|s| (0..self.ram[s].slots.len()).filter(|&i| { let x = self.ram[s].slots[i]; x != NONE && self.card[s].has[x] }).collect()).collect();
        let mut o = vec![];
        let mut v = v.into_iter();
        for j in 0..free[0].len().max(free[1].len()) { for s in 0..2 {
            let Some(&i) = free[s].get(j) else { continue };
            let Some(x) = v.next() else { return o };
            self.ram[s].give(i, x);
            self.ram[s].has[x] = true;
            o.push((s, Do::Later, i, x));
        } }
        o
    }
    /// The experts of layer l and how many of the pass's n tokens want each: who runs it (side, or 2 + side for its card), and
    /// what must be read first.
    fn assign(&mut self, l: usize, n: usize, v: &[(usize, usize)], who: &mut [u8; NE], todo: &mut Vec<Task>) {
        self.turn += 1;
        self.asked += v.len() as u64;
        // what work it is for a side: the first of up to four tokens costs most; in long readings the cards do nearly all
        let (r, each) = (self.rate, self.each);
        let cost = |s: usize, k: usize| if n > MOST { each[s] + k as f64 * USE } else { (k.div_ceil(4) as f64 + 0.5 * (k - k.div_ceil(4)) as f64) * r[s] };
        let most = most() * n.div_ceil(MOST);
        let (mut w, mut both, mut miss) = ([0.0; 2], vec![], vec![]);
        for &(e, k) in v {
            let x = l * NE + e;
            // (a prompt tells what the answer will want)
            self.score[x] += k.min(most) as f64 * self.unit;
            self.uses[x] += k.min(most) as f32;
            self.stamp[x] = self.turn;
            if let Some(s) = (0..2).find(|&s| self.card[s].has[x]) { who[e] = 2 + s as u8; self.hot += 1; continue; }
            match [0, 1].map(|s: usize| self.ram[s].has[x]) {
                [true, true] => both.push((e, k)),
                [false, false] => miss.push((e, k)),
                [_, b] => { who[e] = b as u8; w[b as usize] += cost(b as usize, k); }
            }
        }
        for (e, k) in both { let s = (w[1] + cost(1, k) < w[0] + cost(0, k)) as usize; who[e] = s as u8; w[s] += cost(s, k); }
        self.missed += miss.len() as u64;
        // (some are on their way)
        miss.retain(|&(e, k)| {
            let x = l * NE + e;
            let Some(s) = (0..2).find(|&s| self.fly[x] && self.ram[s].fly.iter().any(|f| f.0 == x)) else { return true };
            who[e] = s as u8;
            w[s] += cost(s, k);
            todo.push((s, Do::Hurry, self.ram[s].slots.iter().position(|&y| y == x).unwrap(), x));
            false
        });
        if !miss.is_empty() {
            let far = |x: usize| if n >= 32 { (x / NE + XL - 1 - l) % XL } else { 0 };
            // each side's places that may go, the least useful last
            let mut free: [Vec<(usize, f64, usize)>; 2] = [0, 1].map(|s: usize| {
                let mut c: Vec<_> = self.ram[s].slots.iter().enumerate().filter(|(_, x)| **x == NONE || self.stamp[**x] != self.turn && !self.fly[**x])
                    .map(|(i, &x)| if x == NONE { (NONE, 0.0, i) } else { { let w = self.worth(s, x); (if w < 0.0 { NONE - 1 } else { far(x) }, w, i) } }).collect();
                let by = |a: &(usize, f64, usize), b: &(usize, f64, usize)| b.0.cmp(&a.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2));
                if c.len() > miss.len() { c.select_nth_unstable_by(miss.len() - 1, by); c.truncate(miss.len()); }
                c.sort_unstable_by(|a, b| by(b, a));
                c
            });
            for (e, k) in miss {
                let s = if free[0].is_empty() { 1 } else if free[1].is_empty() { 0 } else { (w[1] < w[0]) as usize };
                let (_, _, i) = free[s].pop().expect("no room for a layer's experts");
                w[s] += cost(s, k);
                who[e] = s as u8;
                let x = l * NE + e;
                self.ram[s].give(i, x);
                self.ram[s].has[x] = true;
                todo.push((s, Do::Now, i, x));
            }
        }
        for s in 0..2 { self.sum[s] += w[s] / r[s]; }
    }
    /// What it is worth to side s to have an expert in memory: less if the other has it too, nothing if a card has it.
    fn worth(&self, s: usize, x: usize) -> f64 { if self.card[0].has[x] || self.card[1].has[x] { -0.5 } else { self.score[x] * if self.ram[1 - s].has[x] { 0.25 } else { 1.0 } } }
    /// The k places of `set`, of the first `of`, whose experts are worth least and may go, the least first: (worth, place).
    fn least(&self, set: &Set, of: usize, k: usize, worth: impl Fn(usize) -> f64) -> Vec<(f64, usize)> {
        let mut c: Vec<(f64, usize)> = set.slots.iter().enumerate().take(of).filter(|(_, x)| **x == NONE || !self.fly[**x]).map(|(i, &x)| (if x == NONE { -1.0 } else { worth(x) }, i)).collect();
        let by = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if c.len() > k { c.select_nth_unstable_by(k, by); c.truncate(k); }
        c.sort_unstable_by(by);
        c
    }
    /// The k most used experts of which `f` is true.
    fn most(&self, k: usize, f: impl Fn(usize) -> bool) -> Vec<usize> {
        let mut v: Vec<usize> = (0..XL * NE).filter(|&x| self.score[x] > 0.0 && !self.fly[x] && f(x)).collect();
        let by = |x: &usize, y: &usize| self.score[*y].total_cmp(&self.score[*x]).then(x.cmp(y));
        if v.len() > k { v.select_nth_unstable_by(k, by); v.truncate(k); }
        v.sort_unstable_by(by);
        v
    }
    /// Before a pass of n tokens: `news` of each side, how many experts have come to its memory and to its card, and how long
    /// its processor took for experts in the last pass (us). Then the most used experts go to the cards, and of the busier
    /// processor's some change places with the other's least used.
    /// `open`: the cards' places that the context leaves.
    fn balance(&mut self, n: usize, news: [[u32; 3]; 2], open: [usize; 2]) -> Vec<Task> {
        let mut o = vec![];
        self.pass += 1;
        for (s, [ram, card, us]) in news.into_iter().enumerate() {
            for _ in 0..card {
                let (x, gone) = self.card[s].fly.pop_front().unwrap();
                self.fly[x] = false;
                // (its place may have gone meanwhile)
                if !self.card[s].slots.contains(&x) { continue; }
                self.card[s].has[x] = true;
                // what made way on the card takes its place in memory
                if gone != NONE && !self.fly[gone] && !(0..2).any(|s| self.ram[s].has[gone]) {
                    if let Some(i) = self.ram[s].slots.iter().position(|&y| y == x) {
                        self.ram[s].give(i, gone);
                        self.ram[s].fly.push_back((gone, NONE));
                        self.fly[gone] = true;
                        o.push((s, Do::Later, i, gone));
                    }
                }
            }
            for _ in 0..ram {
                let (x, gone) = self.ram[s].fly.pop_front().unwrap();
                self.ram[s].has[x] = true;
                self.fly[x] = false;
                let h = 1 - s;
                // the other computer takes what made way
                if gone != NONE && self.ram[h].has[x] && !self.ram[s].has[gone] && !self.ram[h].has[gone] && !self.fly[gone] {
                    let i = self.ram[h].slots.iter().position(|&y| y == x).unwrap();
                    self.ram[h].give(i, gone);
                    self.ram[h].fly.push_back((gone, NONE));
                    self.fly[gone] = true;
                    o.push((h, Do::Later, i, gone));
                }
            }
            // (long passes are another matter)
            if self.sum[s] > 0.0 && us > 0 && self.few {
                let r = us as f64 / self.sum[s];
                (self.rate[s], self.load[s]) = if self.load[s] == 0.0 { (r, us as f64) } else { (self.rate[s] * 0.95 + r * 0.05, self.load[s] * 0.9 + us as f64 * 0.1) };
            }
            self.sum[s] = 0.0;
        }
        for s in 0..2 {
            self.open[s] = open[s].min(self.card[s].slots.len());
            self.late[s] = 0;
            for i in self.open[s]..self.card[s].slots.len() {
                let x = self.card[s].give(i, NONE);
                if x != NONE && self.fly[x] { self.late[s] = self.card[s].fly.len(); }
            }
        }
        // (after a long pass much is new)
        let long = !self.few || n >= MANY;
        self.few = n < MANY;
        // (now and then will do while writing)
        if !long && self.pass % 4 > 0 { return o; }
        for s in 0..2 {
            let k = if long { NONE } else { 8 }.min(self.open[s]).saturating_sub(self.card[s].fly.len());
            if k == 0 { continue; }
            let v = self.most(k, |x| self.ram[s].has[x] && !self.card[0].has[x] && !self.card[1].has[x]);
            let c = self.least(&self.card[s], self.open[s], k, |x| self.score[x]);
            for (x, (old, i)) in v.into_iter().zip(c) {
                if self.score[x] <= 1.3 * old { break; }
                let gone = self.card[s].give(i, x);
                self.card[s].fly.push_back((x, gone));
                self.fly[x] = true;
                o.push((s, Do::Card, i, x));
            }
        }
        let s = (self.load[1] < self.load[0]) as usize;
        let k = if long { swaps() * 16 } else if self.load[s] < 0.75 * self.load[1 - s] { swaps() * 3 } else { swaps() }.saturating_sub(self.ram[s].fly.len());
        if k == 0 || self.load[1 - s] == 0.0 || self.load[s] > 0.95 * self.load[1 - s] { return o; }
        let v = self.most(k, |x| self.ram[1 - s].has[x] && !self.ram[s].has[x] && !self.card[0].has[x] && !self.card[1].has[x]);
        let c = self.least(&self.ram[s], NONE, k, |x| self.worth(s, x));
        for (x, (old, i)) in v.into_iter().zip(c) {
            // (only for one used far less)
            if self.score[x] <= 1.5 * old { break; }
            let gone = self.ram[s].give(i, x);
            self.ram[s].fly.push_back((x, gone));
            self.fly[x] = true;
            o.push((s, Do::Later, i, x));
        }
        o
    }
    fn age(&mut self) {
        self.unit *= 0.5f64.powf(-0.01);
        if self.unit > 1e9 { self.score.iter_mut().for_each(|s| *s /= self.unit); self.unit = 1.0; }
    }
}
/// How many of a pass's uses of an expert count.
fn most() -> usize { static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *F.get_or_init(|| std::env::var("A16_MOST").ok().and_then(|s| s.parse().ok()).unwrap_or(64)) }
/// Experts changing computers at a time, at most.
fn swaps() -> usize { static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *F.get_or_init(|| std::env::var("A16_SWAPS").ok().and_then(|s| s.parse().ok()).unwrap_or(4)) }

// ---- experts on the card ----
/// A place: for both products the 4-bit numbers, 16 bytes a block, all rows of one block after the other, then the exponents.
const SPOT: usize = 2 * HALF;
#[repr(C)]
#[derive(Clone, Copy)]
struct Job<const T: usize> { w: u64, n: i32, u: i32, t: [i32; T], by: [f32; T] }
/// tokens of a job in long readings, which have a kernel of their own
const EIGHT: usize = 8;
/// uses of experts that are run together at most
const USES: usize = 512;
struct Hot { end: u64, go: std::sync::mpsc::Sender<(usize, usize)>, come: Arc<AtomicU64>, h: P<u8>, sums: P<i64>, j: u64, q: u64, qs: u64, acc: u64,
    /// for experts sent for one layer: as the file has it, and laid out
    raw: u64, spot: u64,
    /// what goes to `raw` waits here. (To pin all of the experts' memory instead leaves the system without any.)
    way: [(P<u8>, Event); 4],
    /// how much longer the card is busy than the processor, beside the experts sent (seconds)
    ahead: f64,
    /// how long it takes to send an expert (seconds): the computers' links to their cards differ
    each: f64 }
/// Place i for an expert on the card: the first is the last in its memory, as the context grows from the other end.
fn spot(end: u64, i: usize) -> u64 { end - ((i + 1) * SPOT) as u64 }
impl Hot {
    fn new(cu: &'static Cu, md: &'static Model, end: u64, ro: &Room) -> Hot {
        let (go, todo) = std::sync::mpsc::channel::<(usize, usize)>();
        let come = Arc::new(AtomicU64::new(0));
        let c = come.clone();
        std::thread::spawn(move || {
            // (this thread would share its parent's core)
            crate::sys::aside();
            cu.here();
            let (st, ev) = (P(cu.host::<u8>(SPOT)), cu.event());
            for (i, x) in todo {
                for (h, w) in md.expert(x / NE, x % NE).iter().enumerate() {
                    let nb = w.cols / 32;
                    for r in 0..w.rows { for b in 0..nb { unsafe {
                        let p = w.p.add((r * nb + b) * 17);
                        let k = h * HALF;
                        *st.at(k + w.rows * nb * 16 + b * w.rows + r) = *p;
                        std::ptr::copy_nonoverlapping(p.add(1), st.at(k + (b * w.rows + r) * 16), 16);
                    } } }
                }
                cu.bring(None, &[(spot(end, i), st.0, SPOT)], ev);
                cu.sync_beside();
                c.fetch_add(1, Release);
            }
        });
        let f = |b: usize| ro.alloc(b);
        let sz = size_of::<Job<4>>();
        Hot { end, go, come, h: P(cu.host(MOST * K * sz + MOST * (LAT + LAT / 8))), sums: P(cu.host(MOST * LAT)), j: f(MOST * K * sz + MOST * (LAT + LAT / 8)), q: f(USES * EF), qs: f(USES * EF / 8), acc: f(MOST * LAT * 8), raw: f(2 * PIECE), spot: f(SPOT), way: std::array::from_fn(|_| (P(cu.host(2 * PIECE)), cu.event())), ahead: 0.01, each: 0.0004 }
    }
    /// Times the way to the card, as `run` goes it.
    fn time(&mut self, cu: &Cu, md: &Model) { unsafe {
        let v: Vec<usize> = (0..XL * NE).filter(|&x| !md.tab[x].load(Acquire).is_null()).step_by(37).take(48).collect();
        if v.len() < 48 { return; }
        cu.sync();
        let mut t = Instant::now();
        for (i, x) in v.iter().enumerate() {
            if i == 8 { cu.sync(); t = Instant::now(); }
            let (h, ev) = &self.way[i % 4];
            cu.wait(*ev);
            std::ptr::copy_nonoverlapping((md.expert(x / NE, x % NE)[0].p as usize - md.skew[x / NE][0]) as *const u8, h.0, 2 * PIECE);
            cu.send(self.raw, h.0, 2 * PIECE);
            cu.mark(*ev);
        }
        cu.sync();
        self.each = t.elapsed().as_secs_f64() / 40.0;
        println!("an expert is sent to the card in {:.2} ms", self.each * 1e3);
    } }
    /// Starts these experts: `here` are on the card, for `sent` it is where they are in memory. The inputs of the n tokens
    /// are in b.xl. The sums come to `sums`.
    fn run(&self, cu: &Cu, md: &Model, b: &Buf, li: usize, here: &[Job<4>], sent: &[(usize, Vec<Job<4>>)], n: usize) { unsafe {
        let sz = size_of::<Job<4>>();
        for t in 0..n {
            let i = b.xl.at(t);
            std::ptr::copy_nonoverlapping(i.q as *const u8, self.h.at(t * LAT), LAT);
            std::ptr::copy_nonoverlapping(i.s as *const u8, self.h.at(n * LAT + t * LAT / 8), LAT / 8);
        }
        let first = n * (LAT + LAT / 8);
        let mut k = 0;
        for j in here.iter().chain(sent.iter().flat_map(|s| &s.1)) { (self.h.at(first + k * sz) as *mut Job<4>).write_unaligned(*j); k += 1; }
        cu.send(self.j, self.h.0, first + k * sz);
        cu.go("nzero", (n * LAT).div_ceil(256), 1, 256, &[self.acc, (n * LAT) as u64]);
        let go = |a: usize, k: usize| {
            let j = self.j + (first + a * sz) as u64;
            cu.go("nx1", EF / 64, k, 256, &[j, self.j, self.j + (n * LAT) as u64, self.q, self.qs]);
            cu.go("nx2", LAT / 64, k, 256, &[j, self.q, self.qs, self.acc]);
        };
        // (as many at a time as there is room for what is between the products)
        let mut a = 0;
        while a < here.len() { let k = 1 + here[a + 1..].iter().take_while(|j| j.u > 0).count(); go(a, k); a += k; }
        for (i, (e, v)) in sent.iter().enumerate() {
            let p = md.expert(li, *e)[0].p as usize - md.skew[li][0];
            let (h, ev) = &self.way[i % 4];
            // (four behind: its last load has left)
            cu.wait(*ev);
            std::ptr::copy_nonoverlapping(p as *const u8, h.0, 2 * PIECE);
            cu.send(self.raw, h.0, 2 * PIECE);
            cu.mark(*ev);
            cu.go("nlay", 768, 1, 256, &[self.raw, self.spot, md.skew[li][0] as u64, (PIECE + md.skew[li][1]) as u64]);
            go(a, v.len());
            a += v.len();
        }
        cu.fetch(self.sums.0, self.acc, n * LAT);
    } }
}
/// About how long a card takes for an expert and one token more, in seconds.
const USE: f64 = 0.00001;

// ---- experts of a long reading, on the card ----
/// How many are under way at once: while one is sent another is run. Each lane has its memory on the card: an expert as the file
/// has it with what is to be done with it, then laid out, then what is between its products.
const LANES: usize = 2;
const RAW: usize = 2 * PIECE + (64 << 10);
const LANE: usize = RAW + (SPOT + 255) / 256 * 256 + USES * EF / 8 * 9;
/// One layer's: `here`, those on the card already; `todo`, the others, with the tokens that want them. `at`: the lanes' memory; j: the
/// tokens' inputs, then the jobs of `here`.
struct Load { li: usize, n: usize, here: Vec<Job<EIGHT>>, todo: Mutex<VecDeque<(usize, Vec<Job<EIGHT>>)>>, at: u64, j: u64, acc: u64, begun: Event, left: AtomicU64, end: Mutex<Option<Instant>>, done: AtomicBool }
/// What a long reading needs beside the rest, for `wide()` tokens. (Of each: mine and the other's.)
struct Far2 { ha: P<u8>, hb: P<u8>, fa: P<f32>, fb: P<f32>, hq: P<i8>, hs: P<f32>, h: P<u8>, sums: P<i64>, theirs: P<i64>,
    heads: Vec<Event>, ffn: Vec<Event>, asked: Event, begun: Event, q: Lane, go: Vec<std::sync::mpsc::Sender<Arc<Load>>>,
    /// the processor's part of the experts' work, by `ours`, for a token: in layers with attention, in others
    part: [f64; 2] }
/// Where a long reading's things lie on the card: streams, outputs of the feed-forward, the experts' sums, the lanes' part.
#[derive(Clone, Copy)]
struct Spots { x: u64, u: u64, acc: u64, j: u64, at: u64 }
impl Spots {
    fn at(p: u64, n: usize) -> (Spots, usize) {
        let mut o = 0;
        let mut f = |b: usize| { let a = p + o as u64; o += b.next_multiple_of(256); a };
        let s = Spots { x: f(n * S * D * 4), u: f(n * D * 4), acc: f(n * LAT * 8), j: f(n * (LAT + LAT / 8) + (n * K / EIGHT + NE) * size_of::<Job<EIGHT>>()), at: f(LANES * LANE) };
        (s, o)
    }
}
impl Far2 {
    fn new(cu: &'static Cu, md: &'static Model) -> Far2 {
        let n = wide();
        let ev = |k: usize| (0..k).map(|_| cu.event()).collect::<Vec<_>>();
        let sums = P(cu.host::<i64>(n * LAT));
        let ends: Arc<Vec<Event>> = Arc::new(ev(LANES));
        let go = (0..LANES).map(|i| {
            let (go, todo) = std::sync::mpsc::channel::<Arc<Load>>();
            let (q, way, ends) = (cu.lane(), [0; 2].map(|_| (P(cu.host::<u8>(RAW)), cu.event())), ends.clone());
            std::thread::spawn(move || {
                crate::sys::aside();
                cu.here();
                for w in todo { lane(cu, md, i, q, &way, &ends, &w, sums); }
            });
            go
        }).collect();
        Far2 { ha: P(cu.host(n * GA / 32 * 36)), hb: P(cu.host(n * GA / 32 * 36)), fa: P(cu.host(n * D)), fb: P(cu.host(n * D)), hq: P(cu.host(n * LAT)), hs: P(cu.host(n * LAT / 32)),
            h: P(cu.host(n * (LAT + LAT / 8) + (n * K / EIGHT + NE) * size_of::<Job<EIGHT>>())), sums, theirs: P::new(MOST * LAT), heads: ev(n / MOST), ffn: ev(n / MOST), asked: cu.event(), begun: cu.event(), q: cu.lane(), go, part: [0.00003; 2] }
    }
}
/// Waits for the card without keeping a core busy.
fn nap(cu: &Cu, e: Event) { while !cu.done(e) { std::thread::sleep(Duration::from_micros(20)); } }
/// A lane's share of a layer's experts. The last lane to end has the sums sent.
fn lane(cu: &Cu, md: &Model, me: usize, q: Lane, way: &[(P<u8>, Event); 2], ends: &[Event], w: &Load, sums: P<i64>) { unsafe {
    let raw = w.at + (me * LANE) as u64;
    let spot = raw + RAW as u64;
    let mid = spot + SPOT.next_multiple_of(256) as u64;
    let (mids, sz) = (mid + (USES * EF) as u64, size_of::<Job<EIGHT>>());
    let run = |j: u64, v: &[Job<EIGHT>]| {
        let mut a = 0;
        while a < v.len() {
            let k = 1 + v[a + 1..].iter().take_while(|j| j.u > 0).count();
            let j = j + (a * sz) as u64;
            cu.go_in(q, "nw1", EF / 64, k, 64, &[j, w.j, w.j + (w.n * LAT) as u64, mid, mids]);
            cu.go_in(q, "nw2", LAT / 64, k, 64, &[j, mid, mids, w.acc]);
            a += k;
        }
    };
    cu.attend_in(q, w.begun);
    if me == 0 { run(w.j + (w.n * (LAT + LAT / 8)) as u64, &w.here); }
    for i in 0.. {
        // (first those that are in memory)
        let (e, mut v) = loop {
            let mut t = w.todo.lock().unwrap();
            if let Some(i) = t.iter().position(|x| !md.tab[w.li * NE + x.0].load(Acquire).is_null()) { break t.remove(i).unwrap(); }
            if t.is_empty() { break (NONE, vec![]); }
            drop(t);
            std::thread::sleep(Duration::from_micros(50));
        };
        if e == NONE { break; }
        let (h, ev) = &way[i % 2];
        nap(cu, *ev);
        std::ptr::copy_nonoverlapping((md.expert(w.li, e)[0].p as usize - md.skew[w.li][0]) as *const u8, h.0, 2 * PIECE);
        for (k, j) in v.iter_mut().enumerate() { j.w = spot; (h.at(2 * PIECE + k * sz) as *mut Job<EIGHT>).write_unaligned(*j); }
        assert!(2 * PIECE + v.len() * sz <= RAW);
        cu.send_in(q, raw, h.0, 2 * PIECE + v.len() * sz);
        cu.mark_in(q, *ev);
        cu.go_in(q, "nlay", 768, 1, 256, &[raw, spot, md.skew[w.li][0] as u64, (PIECE + md.skew[w.li][1]) as u64]);
        run(raw + 2 * PIECE as u64, &v);
    }
    cu.mark_in(q, ends[me]);
    if w.left.fetch_sub(1, AcqRel) == 1 {
        for (i, e) in ends.iter().enumerate() { if i != me { cu.attend_in(q, *e); } }
        cu.fetch_in(q, sums.0 as *mut u8, w.acc, w.n * LAT * 8);
        cu.mark_in(q, ends[me]);
        nap(cu, ends[me]);
        *w.end.lock().unwrap() = Some(Instant::now());
        w.done.store(true, Release);
    }
} }
/// The tokens that want an expert, T at a time; `u` counts the uses, so that a piece's lie in one lot of USES.
fn jobs<const T: usize>(w: u64, v: &[(i32, f32)], u: &mut usize, o: &mut Vec<Job<T>>) {
    for c in v.chunks(T) {
        if *u % USES + c.len() > USES { *u = u.next_multiple_of(USES); }
        let mut j = Job { w, n: c.len() as i32, u: (*u % USES) as i32, t: [0; T], by: [0.0; T] };
        for (i, &(t, by)) in c.iter().enumerate() { (j.t[i], j.by[i]) = (t, by); }
        *u += c.len();
        o.push(j);
    }
}

// ---- threads for the experts, beside the one that has the card and the network ----
struct Team { job: AtomicPtr<Work>, busy: AtomicBool, ns: AtomicU64, file: AtomicU64, wake: AtomicU64, at: Mutex<Instant>, end: Mutex<Instant>, by: Mutex<[(u64, u64); 11]> }
impl Team {
    fn start(md: &'static Model, b: &'static Buf, acc: P<i64>, nt: usize) -> &'static Team {
        let t: &'static Team = Box::leak(Box::new(Team { job: Default::default(), busy: AtomicBool::new(false), ns: AtomicU64::new(0), file: AtomicU64::new(0), wake: AtomicU64::new(0), at: Mutex::new(Instant::now()), end: Mutex::new(Instant::now()), by: Default::default() }));
        crate::gpu::heat::board(crate::arg("board").and_then(|s| s.parse().ok()).unwrap_or(75));
        std::thread::spawn(move || {
            let pool = Pool::at(nt, 1);
            let mut since = Instant::now();
            loop {
                let j = t.job.swap(std::ptr::null_mut(), Acquire);
                if j.is_null() {
                    if since.elapsed() > Duration::from_millis(50) { std::thread::sleep(Duration::from_micros(50)); } else { std::hint::spin_loop(); }
                    continue;
                }
                let (w, t0) = (unsafe { &*j }, Instant::now());
                t.wake.fetch_add(t.at.lock().unwrap().elapsed().as_nanos() as u64, Relaxed);
                let f = AtomicU64::new(0);
                pool.run(if w.v.is_empty() { 1 } else { nt }, &|th: &Th| {
                    let from = Cell::new(t0);
                    experts(th, md, w, b, acc, &|i| if th.id == 0 { if i == 5 { f.store(from.get().elapsed().as_nanos() as u64, Relaxed); } else { from.set(Instant::now()); } });
                });
                if w.n == 1 { let mut b = t.by.lock().unwrap(); let b = &mut b[w.v.len()]; b.0 += 1; b.1 += t0.elapsed().as_nanos() as u64 - f.load(Relaxed); }
                t.file.fetch_add(f.load(Relaxed), Relaxed);
                t.ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                *t.end.lock().unwrap() = Instant::now();
                t.busy.store(false, Release);
                since = Instant::now();
            }
        });
        t
    }
    fn go(&self, w: &Work) { *self.at.lock().unwrap() = Instant::now(); self.busy.store(true, Relaxed); self.job.store(w as *const Work as *mut Work, Release); }
}

// ---- a card's half ----
struct Rd { w: u64, norm: u64 }
struct PRec { p: W, out: W, conv: u64, dt: u64, a: u64, norm: u64, s: u64, past: u64, snap: u64, kept: P<u8> }
struct PAtt { p: W, out: W, iq: W, kn: [u64; 2], qn: [u64; 2], proj: u64, k: u64, v: u64, ik: u64,
    /// the same for the positions from Pair::near on: keys and values in this computer's memory
    k2: u64, v2: u64, ik2: u64,
    /// the shelf (nano.cu): its places, where the later positions stand on it, whose the places are
    shelf: u64, wh: u64, own: u64 }
struct PMoe { read: Rd, router: u64, down: W, up: W }
struct PFfn { read: Rd, write: u64, up: W, down: W, moe: Option<PMoe> }
/// the draft layer: the product before it, what the token and the last output are normed by, and what follows
struct PNext { l: PL, eh: W, en: Rd, hn: Rd, head: Rd }
struct PL { read: Rd, write: u64, rec: Option<PRec>, att: Option<PAtt>, ffn: Option<PFfn> }
use super::card::{Room, W};

pub const LAPS: [&str; 14] = ["starting kernels", "wait for the router", "choose", "wait for the heads", "swap the heads", "wait for the experts", "wait for the feed-forward", "swap", "sums", "logits", "(the experts, beside)", "(waiting for the file)", "(until they start)", "guessing"];
pub struct Pair {
    cu: &'static Cu, me: usize, md: &'static Model, b: &'static Buf, team: &'static Team, link: Link, dir: Dir, work: Work, hot: Hot, jobs: Vec<Job<4>>, carded: bool,
    /// uses of the experts before this run; how many the card gets at the start
    used: Vec<f32>, all: Vec<usize>, first: u64,
    l: Vec<PL>, next: Option<PNext>,
    /// what the model made of the tokens from position `h0` on; the tokens so far; how many of these the draft layer has seen
    hh: u64, h0: usize, pub hist: Vec<u32>, fed: usize,
    head: Rd, out: Vec<W>, pub cap: usize, pub pos: usize,
    /// the bytes a position takes in the attention's caches; what of the cards these and the experts share
    step: usize, share: [usize; 2],
    /// how many positions have their keys and values on the card; from there on, the bytes a position takes on the card and beside it
    near: usize, thin: usize, off: usize,
    /// for the shelf: which positions a pass wants, what to bring, and how many times it was asked
    want: u64, list: u64, turn: usize,
    /// a long pass has all layers' places together: their number, where the positions stand; since then the layers' own are void
    most: usize, wide: u64, void: bool, shelf: u64,
    /// where the kept states stand
    held: [usize; PLACES],
    /// the pictures' rows, by the numbers in their tokens' ids
    pics: Vec<(u32, Vec<f32>)>,
    x: u64, q: u64, qs: u64, o: u64, big: u64, qk: u64, v: u64, ab: u64, mid: u64, mq: u64, ms: u64, u: u64, ub: u64, u2: u64, lg: u64, la: u64,
    iq: u64, hw: u64, f: u64, sel: u64, w: u64, m: u64, po: u64, ps: u64, lo: u64,
    hx: P<f32>,
    /// halves of the heads' outputs, as they are sent: n rows of int8, then their scales; mine and the other's
    ha: P<u8>, hb: P<u8>,
    /// halves of the feed-forward, then the experts' sums
    fa: P<u8>, fb: P<u8>,
    hq: P<i8>, hs: P<f32>, hl: P<f32>,
    ev: [Event; 3], far: Far2, pub laps: [f64; LAPS.len()], t: Instant,
}
impl Pair {
    fn new(md: &'static Model, link: Link, me: usize, cap: usize, mut room: [usize; 2], nt: usize) -> Pair {
        let cu = open().expect("this needs an NVIDIA card");
        cu.here();
        let g = &md._g;
        let ro = Room::new(cu, cu.free() - (40 << 20));
        let stage = P(cu.host::<u8>(VOCAB / 16 * D / 32 * 34));
        let read = |r: &Read| Rd { w: ro.put(&r.w), norm: ro.put(&r.norm) };
        let write = |w: &Write| ro.put(&[&w.mix[..], &w.w[..]].concat());
        let (h0, h1) = (me * HS, me * HS + HS);
        let make = |i: usize, l: &Layer, g: &Gguf| {
            let n = |s: &str| format!("blk.{i}.{s}.weight");
            let w = |s: &str| put(&ro, g, &[(n(s), 0, usize::MAX)], (0, usize::MAX), stage);
            let (mut rec, mut att) = (None, None);
            match &l.tok {
                Tok::R(r) => {
                    let mut p = vec![(n("attn_q"), h0 * 128, h1 * 128)];
                    p.extend((0..R).map(|j| (n("attn_k"), (j * H + h0) * 128, (j * H + h1) * 128)));
                    p.extend((0..R).map(|j| (n("attn_v"), (j * H + h0) * 64, (j * H + h1) * 64)));
                    p.push((n("attn_gate"), h0 * 64, h1 * 64));
                    p.extend((0..R).map(|j| (n("ssm_beta"), j * H + h0, j * H + h1)));
                    p.push((n("ssm_alpha"), h0, h1));
                    // the channels of these heads, in the products' order
                    let at: Vec<usize> = (0..1 + R).flat_map(|j| (j * H + h0) * 128..(j * H + h1) * 128)
                        .chain((0..R).flat_map(|j| ((1 + R) * H * 128 + (j * H + h0) * 64)..((1 + R) * H * 128 + (j * H + h1) * 64))).collect();
                    let conv: Vec<f32> = (0..4).flat_map(|k| at.iter().map(move |c| k * C + c)).map(|i| r.conv[i]).collect();
                    rec = Some(PRec { p: put(&ro, g, &p, (0, usize::MAX), stage), out: w("attn_output"), conv: ro.put(&conv), dt: ro.put(&r.dt[h0..h1]), a: ro.put(&r.a[h0..h1]), norm: ro.put(&r.norm[h0 * 64..h1 * 64]), s: ro.alloc(STATE), past: ro.alloc(8 * CS * 4), snap: ro.alloc((DRAFT - 1) * STATE), kept: P(cu.host(PLACES * HELD)) });
                }
                Tok::A(r) => {
                    let p = [(n("attn_q"), me * GA, me * GA + GA), (n("attn_k"), 0, HD), (n("attn_v"), 0, HD), (n("indexer.attn_k"), 0, 128)];
                    att = Some(PAtt { p: put(&ro, g, &p, (0, usize::MAX), stage), out: w("attn_output"), iq: w("indexer.attn_q_b"), kn: [ro.put(&r.kn[0]), ro.put(&r.kn[1])], qn: [ro.put(&r.qn[0]), ro.put(&r.qn[1])],
                        proj: ro.put(&r.proj), k: 0, v: 0, ik: 0, k2: 0, v2: 0, ik2: 0, shelf: 0, wh: 0, own: 0 });
                }
            }
            let ffn = l.ffn.as_ref().map(|f| {
                let e = if f.moe.is_some() { "_shexp" } else { "" };
                let k = f.up.rows / 2;
                let moe = f.moe.as_ref().map(|m| {
                    let r: Vec<f32> = (0..NE * D).map(|i| m.router[i % NE * D + i / NE]).collect();
                    PMoe { read: read(&m.read), router: ro.put(&r), down: w("ffn_latent_down"), up: w("ffn_latent_up") }
                });
                PFfn { read: read(&f.read), write: write(&f.write), up: put(&ro, g, &[(n(&format!("ffn_up{e}")), me * k, me * k + k)], (0, usize::MAX), stage),
                    down: put(&ro, g, &[(n(&format!("ffn_down{e}")), 0, usize::MAX)], (me * k, me * k + k), stage), moe }
            });
            PL { read: read(&l.read), write: write(&l.write), rec, att, ffn }
        };
        let l = md.l.iter().enumerate().map(|(i, l)| make(i, l, g)).collect();
        let next = md.next.as_ref().map(|x| {
            let r = |s: &str, w: [f32; S]| Rd { w: ro.put(&w), norm: ro.put(&x.g.f32s(&format!("blk.{L}.nextn.{s}.weight"))) };
            PNext { l: make(L, &x.l, &x.g), eh: put(&ro, &x.g, &[(format!("blk.{L}.nextn.eh_proj.weight"), 0, usize::MAX)], (0, usize::MAX), stage),
                en: r("enorm", [1.0, 0.0, 0.0]), hn: r("hnorm", [0.0, 1.0, 0.0]), head: r("shared_head_norm", [1.0, 0.0, 0.0]) }
        });
        let (hv, hp) = (VOCAB / 2, VOCAB / 16);
        let out = (0..8).map(|i| put(&ro, g, &[("output.weight".into(), me * hv + i * hp, me * hv + i * hp + hp)], (0, usize::MAX), stage)).collect();
        let m = MOST;
        // (q: a token has up to 2 D numbers, before the draft layer)
        let f = |n: usize| ro.alloc(n * 4);
        let b: &'static Buf = Box::leak(Box::new(Buf::new(md, 1, 1, wide())));
        for (p, n) in [(b.lg, wide() * NE), (b.la, wide() * LAT)] { assert!(cu.pin(p.0 as *mut u8, n * 4), "can't pin memory"); }
        let far = md.far.lock().unwrap();
        assert!(room[me] <= far.slots.len());
        drop(far);
        let fa = P(cu.host::<u8>(m * (D * 4 + LAT * 8)));
        // (the experts' sums go right where they are sent from; for fewer tokens they are moved)
        let team = Team::start(md, b, b.acc, nt);
        let p = Pair {
            cu, me, md, b, team, link, dir: Dir::new(room, [0; 2]), work: Work::default(), hot: Hot::new(cu, md, 0, &ro), jobs: vec![], carded: false, used: vec![], all: vec![], first: 0, l, next, hh: f(m * D), h0: 0, hist: vec![], fed: 0, head: read(&md.head), out, cap, pos: 0, held: [0; PLACES], step: 0, share: [0; 2], near: 0, thin: 0, off: 0, want: 0, list: 0, turn: SHELF, most: 0, wide: 0, void: false, shelf: 0, pics: vec![],
            x: f(m * S * D), q: f(m * D / 2), qs: f(m * D / 16), o: f(m * D), big: f(m * YS), qk: f(m * HS * 4 * 128), v: f(m * HS * R * 64), ab: f(m * HS * 4), mid: f(m * FF / 2), mq: f(m * FF / 4), ms: f(m * FF / 32),
            u: f(m * D), ub: f(m * D), u2: f(m * D), lg: f(m * NE), la: f(m * LAT), iq: f(m * IX), hw: f(m * 4), f: f(PICK * cap), sel: f(m * TOP), w: f(m * TOP * 8), m: f(m * 64), po: f(m * 64 * HD), ps: f(m * 64), lo: f(LR * VOCAB / 2),
            hx: P(cu.host(m * S * D)), ha: P(cu.host(m * GA / 32 * 36)), hb: P(cu.host(m * GA / 32 * 36)), fa, fb: P(cu.host(m * (D * 4 + LAT * 8))), hq: P(cu.host(m * LAT)), hs: P(cu.host(m * LAT / 32)), hl: P(cu.host(LR * VOCAB / 2)),
            ev: [cu.event(), cu.event(), cu.event()], far: Far2::new(cu, md), laps: [0.0; LAPS.len()], t: Instant::now(),
        };
        // what is left of the card is for the attention's caches, a position after the other from the start on, and as long as
        // these don't need it for experts, from the end on
        let mut p = p;
        let n = p.l.iter().filter(|l| l.att.is_some()).count() + p.next.is_some() as usize;
        // (A16_STEP: a test, as if each position took that many times the memory)
        let test = |s: &str| std::env::var(s).ok().and_then(|s| s.parse::<usize>().ok());
        let times = test("A16_STEP").unwrap_or(1);
        (p.step, p.thin, p.off) = (n * KEYS * times, n * INDEX * times, n * (KEYS - INDEX));
        let share = ((ro.end - ro.at.get()) as usize).saturating_sub(16 << 20) / 4096 * 4096;
        let v = ints(&mut p.link, &[(share / 4096) as u32], 1)[0] as usize * 4096;
        // Each token looks at the index keys of all positions, but only at TOP keys and values: when a context is too long for the
        // card, the later positions have these in the computer's memory, instead of experts. (The same on both computers.)
        let all = cap + DRAFT;
        let near = |gone: usize| {
            let least = share.min(v).saturating_sub(LEFT * SPOT + gone);
            if all * p.thin > least { eprintln!("ctx={cap} does not fit on the cards: at most {}", (least / p.thin).saturating_sub(DRAFT)); std::process::exit(1) }
            ((least - all * p.thin) / (p.step - p.thin)).min(test("A16_NEAR").unwrap_or(CLOSE)).min(all)
        };
        // (then the card has the shelf too)
        let each = [SHELF * 1024, all * 4, (SHELF * 2 + 1) * 4].map(|n| n.next_multiple_of(4096));
        let gone = if near(0) < all { n * (each.iter().sum::<usize>() + each[2]) + 2 * each[1] } else { 0 };
        let near = near(gone);
        let (share, v) = (share - gone, v - gone);
        p.near = near;
        p.share = if me == 0 { [share, v] } else { [v, share] };
        let beside = (all - near) * p.off;
        for r in &mut room { *r = r.saturating_sub(beside.div_ceil(2 * PIECE)); }
        let (at, far) = (ro.alloc(share), if beside > 0 { cu.host::<u8>(beside) as u64 } else { 0 });
        if beside > 0 { println!("a context past {near} tokens has {:.2} GB in this computer's memory", beside as f64 / 1e9); }
        if gone > 0 { (p.most, p.want, p.list, p.wide) = (n * SHELF, ro.alloc(each[1]), ro.alloc(n * each[2]), ro.alloc(each[1])); }
        if gone > 0 { p.shelf = ro.alloc(n * each[0]); }
        let (step, shelf) = (p.step, p.shelf);
        let next = p.next.as_mut().map(|x| &mut x.l);
        for (i, r) in p.l.iter_mut().chain(next).filter_map(|l| l.att.as_mut()).enumerate() {
            r.k = at + (i * KEYS) as u64; r.v = r.k + HD as u64 * 2; r.ik = r.v + HD as u64 * 2;
            r.k2 = far + (i * (KEYS - INDEX)) as u64; r.v2 = r.k2 + HD as u64 * 2; r.ik2 = at + (near * step + i * INDEX) as u64;
            if gone > 0 { (r.shelf, r.wh, r.own) = (shelf + (i * each[0]) as u64, ro.alloc(each[1]), ro.alloc(each[2])); }
        }
        p.clear();
        p.hot = Hot::new(cu, md, at + share as u64, &ro);
        let card = p.open(0, 0);
        p.dir = Dir::new(room, card);
        // how much each expert was used, as the first computer knows
        let used = P::<f32>::new(XL * NE);
        if me == 0 {
            if let Some(v) = std::fs::read(uses()).ok().filter(|v| v.len() == XL * NE * 4) { raw(used, 0, XL * NE).copy_from_slice(&v); }
            p.link.swap(raw(used, 0, XL * NE), &mut []);
        } else { p.link.swap(&[], raw(used, 0, XL * NE)); }
        let used = unsafe { used.sl(0, XL * NE) };
        let all: Vec<usize> = { let far = md.far.lock().unwrap(); (0..NE).flat_map(|e| (0..XL).map(move |l| l * NE + e)).filter(|x| far.s.at[x / NE][0] > 0).collect() };
        let v = p.dir.fill(&all, used);
        p.perform(&v);
        p.first = v.iter().filter(|t| t.0 == me && t.1 == Do::Card).count() as u64;
        p.used = used.to_vec();
        p.all = all;
        println!("{}: half of the model; experts: room for {} + {} on the card here, {} + {} there", cu.name, room[me], card[me], room[1 - me], card[1 - me]);
        p
    }
    /// Nothing is on the shelf.
    fn clear(&mut self) {
        self.void = false;
        if self.want == 0 { return; }
        self.cu.sync();
        for r in self.l.iter().chain(self.next.iter().map(|x| &x.l)).filter_map(|l| l.att.as_ref()) {
            self.cu.set(r.wh, 255, (self.cap + DRAFT) * 4);
            self.cu.set(r.own, 255, SHELF * 4);
            self.cu.zero(r.own + SHELF as u64 * 4, SHELF * 4 + 4);
        }
    }
    fn product(&self, w: &W, q: u64, s: u64, o: u64, ys: usize, n: usize) { super::card::product(self.cu, w, q, s, o, ys, n); }
    fn read(&self, r: &Rd, o: u64, n: usize) { self.cu.go("nread", n, 1, 96, &[self.x, r.w, r.norm, o, self.q, self.qs]); }
    fn lap(&mut self, i: usize) { let t = Instant::now(); self.laps[i] += (t - self.t).as_secs_f64(); self.t = t; }
    fn wait(&mut self, e: usize, lap: usize) { self.wait_for(self.ev[e], lap) }
    fn wait_for(&mut self, e: Event, lap: usize) { self.lap(0); while !self.cu.done(e) { self.link.idle(); } self.lap(lap); }
    /// What stands for a token at the start: its embedding, or a picture's row (as in model.rs).
    fn row(&self, k: u32, o: &mut [f32]) {
        if k < PIC { return b32::row(&self.md.embd, k as usize, o); }
        let (id, r) = ((k - PIC) / CELLS, ((k - PIC) % CELLS) as usize);
        o.copy_from_slice(&self.pics.iter().find(|p| p.0 == id).expect("a picture that is not there").1[r * D..][..D]);
    }
    /// Has the picture's rows made, for both computers, as number `id`. The part of the card that the context and the experts share
    /// is lent for it: what lies there waits in memory.
    pub fn see(&mut self, eye: &super::eye::Eye, id: u32, p: &crate::image::Pixmap, to: (usize, usize)) {
        let cu = self.cu;
        cu.here();
        while (self.hot.come.load(Acquire) as usize) < self.dir.card[self.me].fly.len() { std::thread::sleep(Duration::from_micros(100)); }
        cu.sync();
        let (at, n) = (self.hot.end - self.share[self.me] as u64, super::eye::Eye::room(to));
        assert!(n <= self.share[self.me], "the picture is too large for the card");
        let mut was = vec![0u8; n];
        cu.down(&mut was, at);
        let v = eye.see(cu, at, p, to);
        cu.sync();
        cu.up(at, &was);
        ints(&mut self.link, &[8, id, (v.len() / D) as u32], 0);
        self.link.swap(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }, &mut []);
        self.pics.push((id, v));
    }
    /// This picture won't be asked for again.
    pub fn forget(&mut self, id: u32) { ints(&mut self.link, &[9, id, 0], 0); self.pics.retain(|p| p.0 != id); }
    /// Keeps the state in place `i` to come `back_to` later. (The attention's keys and values stay where they are.)
    fn hold(&mut self, i: usize) {
        for r in self.l.iter().filter_map(|l| l.rec.as_ref()) { self.cu.fetch(r.kept.at(i * HELD), r.s, STATE); self.cu.fetch(r.kept.at(i * HELD + STATE), r.past, 8 * CS * 4); }
        self.held[i] = self.pos;
    }
    fn back_to(&mut self, i: usize) {
        for r in self.l.iter().filter_map(|l| l.rec.as_ref()) { self.cu.send(r.s, r.kept.at(i * HELD), STATE); self.cu.send(r.past, r.kept.at(i * HELD + STATE), 8 * CS * 4); }
        self.pos = self.held[i];
        self.hist.truncate(self.pos);
        self.fed = self.fed.min(self.pos);
    }
    /// For tests: writes all that the tokens so far left behind to the file A16_STATE names, or reads it back. (How many positions
    /// have their keys and values on the card may differ.)
    fn state(&mut self, save: bool) {
        use std::io::{Read, Write};
        let cu = self.cu;
        cu.sync();
        let p = std::env::var("A16_STATE").expect("A16_STATE");
        let mut f = if save { std::fs::File::create(p) } else { std::fs::File::open(p) }.unwrap();
        let mut io = |at: u64, n: usize| { let mut v = vec![0u8; n]; if save { cu.down(&mut v, at); f.write_all(&v).unwrap(); } else { f.read_exact(&mut v).unwrap(); cu.up(at, &v); } };
        for r in self.l.iter().filter_map(|l| l.rec.as_ref()) { io(r.s, STATE); io(r.past, 8 * CS * 4); }
        io(self.hh, MOST * D * 4);
        let mut b = [0u8; 12];
        if save { for (b, x) in b.chunks_exact_mut(4).zip([self.pos, self.fed, self.h0]) { b.copy_from_slice(&(x as u32).to_le_bytes()); } f.write_all(&b).unwrap(); }
        else { f.read_exact(&mut b).unwrap(); let v: Vec<usize> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect(); (self.pos, self.fed, self.h0) = (v[0], v[1], v[2]); }
        let mut h: Vec<u8> = self.hist.iter().flat_map(|x| x.to_le_bytes()).collect();
        h.resize(self.pos * 4, 0);
        if save { f.write_all(&h).unwrap(); } else { f.read_exact(&mut h).unwrap(); self.hist = h.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect(); }
        let r = self.l.iter().find_map(|l| l.att.as_ref()).unwrap();
        let (step, n) = (self.step, self.step / KEYS);
        // 256 positions at a time, each with all layers' keys, values and index keys
        for a in (0..self.pos).step_by(256) {
            let z = (a + 256).min(self.pos);
            let mut v = vec![0u8; (z - a) * step];
            let c = self.near.clamp(a, z);
            let mut ix = vec![0u8; (z - c) * self.thin];
            let far = |p: usize, i: usize| (r.k2 + ((p - self.near) * self.off + i * (KEYS - INDEX)) as u64) as *mut u8;
            if save {
                if c > a { cu.down(&mut v[..(c - a) * step], r.k + (a * step) as u64); }
                if z > c { cu.down(&mut ix, r.ik2 + ((c - self.near) * self.thin) as u64); }
            } else { f.read_exact(&mut v).unwrap(); }
            for p in c..z { for i in 0..n {
                let (o, x) = ((p - a) * step + i * KEYS, (p - c) * self.thin + i * INDEX);
                let (kv, ik) = v[o..o + KEYS].split_at_mut(KEYS - INDEX);
                unsafe { if save { std::ptr::copy_nonoverlapping(far(p, i), kv.as_mut_ptr(), kv.len()); ik.copy_from_slice(&ix[x..x + INDEX]); }
                else { std::ptr::copy_nonoverlapping(kv.as_ptr(), far(p, i), kv.len()); ix[x..x + INDEX].copy_from_slice(ik); } }
            } }
            if save { f.write_all(&v).unwrap(); } else {
                if c > a { cu.up(r.k + (a * step) as u64, &v[..(c - a) * step]); }
                if z > c { cu.up(r.ik2 + ((c - self.near) * self.thin) as u64, &ix); }
            }
        }
        self.clear();
    }
    pub fn stow(&mut self, save: bool) { ints(&mut self.link, &[10, save as u32, 0], 0); self.state(save); ints(&mut self.link, &[0], 1); }
    pub fn reset(&mut self) {
        self.cu.sync();
        for r in self.l.iter().filter_map(|l| l.rec.as_ref()) { self.cu.zero(r.s, STATE); self.cu.zero(r.past, 8 * CS * 4); }
        (self.pos, self.fed, self.held) = (0, 0, [0; PLACES]);
        self.hist.clear();
    }
    /// The logits of the tokens `rows` go to b.logits on the first computer.
    fn pass(&mut self, toks: &[u32], rows: &[usize]) {
        let (cu, n, base, b, md) = (self.cu, toks.len(), self.pos, self.b, self.md);
        assert!(n > 0 && n <= MOST && base + n <= self.cap);
        self.t = Instant::now();
        if self.void && n < DRAFT { self.clear(); }
        self.settle(n);
        self.feed(Some(toks[0]));
        for (t, &k) in toks.iter().enumerate() { unsafe {
            let o = self.hx.sl(t * S * D, D);
            self.row(k, o);
            for s in 1..S { std::ptr::copy_nonoverlapping(o.as_ptr(), self.hx.at((t * S + s) * D), D); }
        } }
        cu.send(self.x, self.hx.0, n * S * D);
        let layers = std::mem::take(&mut self.l);
        for (li, (c, l)) in layers.iter().zip(&md.l).enumerate() {
            let t = Instant::now();
            self.layer(li, c, l, n, base);
            let d = crate::gpu::heat::ease(t.elapsed());
            if !d.is_zero() { std::thread::sleep(d); self.t = Instant::now(); }
        }
        self.l = layers;
        self.pos += n;
        self.hist.extend(toks);
        self.h0 = base;
        self.dir.age();
        self.read(&self.head, if self.next.is_some() { self.hh } else { 0 }, n);
        let (hv, hp) = (VOCAB / 2, VOCAB / 16);
        let mut i = 0;
        while i < rows.len() {
            // (neighbours together)
            let k = (1..LR.min(rows.len() - i)).take_while(|&k| rows[i + k] == rows[i] + k).count() + 1;
            for (j, w) in self.out.iter().enumerate() { self.product(w, self.q + (rows[i] * D) as u64, self.qs + (rows[i] * D / 8) as u64, self.lo + (j * hp * 4) as u64, hv, k); }
            cu.fetch(self.hl.0, self.lo, k * hv);
            cu.mark(self.ev[0]);
            self.wait(0, 9);
            if self.me == 0 {
                for j in 0..k { unsafe { std::ptr::copy_nonoverlapping(self.hl.at(j * hv), b.logits.at((i + j) * VOCAB), hv); } }
                for j in 0..k { self.link.swap(&[], raw(b.logits, (i + j) * VOCAB + hv, hv)); }
            } else {
                self.link.swap(raw(self.hl, 0, k * hv), &mut []);
            }
            i += k;
        }
        // (long passes: what they made of the tokens is needed now, as `feed` is for few)
        if self.next.is_some() && n > DRAFT { self.feed(None); }
        if rows.is_empty() { cu.sync(); }
        self.lap(9);
        cu.tell();
    }
    /// One layer over the n tokens from position `base` on, whose streams are in x.
    fn layer(&mut self, li: usize, c: &PL, l: &Layer, n: usize, base: usize) {
        let (cu, b) = (self.cu, self.b);
        let moe = c.ffn.as_ref().and_then(|f| f.moe.as_ref());
        if let Some(m) = moe {
            self.read(&m.read, self.o, n);
            cu.go("nrt", NE / 64, n.div_ceil(4), 64, &[m.router, self.o, self.lg, n as u64]);
            self.product(&m.down, self.q, self.qs, self.la, LAT, n);
            cu.fetch(b.lg.0, self.lg, n * NE);
            cu.fetch(b.la.0, self.la, n * LAT);
            cu.mark(self.ev[0]);
        }
        let (out, g) = self.heads(c, n, base);
        cu.fetch(self.ha.0, self.mq, n * g);
        cu.fetch(self.ha.at(n * g), self.ms, n * g / 8);
        cu.mark(self.ev[1]);
        // the experts, as soon as the router has spoken
        if moe.is_some() {
            self.wait(0, 1);
            self.route(li, n, l.ffn.as_ref().unwrap().moe.as_ref().unwrap());
            self.lap(2);
        }
        self.wait(1, 3);
        self.link.swap(raw(self.ha, 0, n * g / 32 * 36), raw(self.hb, 0, n * g / 32 * 36));
        self.lap(4);
        cu.send(self.mid, self.hb.0, n * g / 32 * 36);
        cu.go("njoin", n, 1, 256, &[self.mq, self.ms, self.mid, self.mid + (n * g) as u64, self.q, self.qs, g as u64, self.me as u64]);
        self.product(out, self.q, self.qs, self.u, D, n);
        cu.go("nwrite", n, 1, 256, &[self.x, c.write, self.u, 0, 0]);
        let Some(f) = &c.ffn else { return };
        // the feed-forward
        self.read(&f.read, 0, n);
        self.product(&f.up, self.q, self.qs, self.mid, f.up.rows, n);
        cu.go("nact", n, f.up.rows / 2048, 64, &[self.mid, self.mq, self.ms, f.up.rows as u64]);
        self.product(&f.down, self.mq, self.ms, self.u, D, n);
        cu.fetch(self.fa.0 as *mut f32, self.u, n * D);
        cu.mark(self.ev[2]);
        let (nu, ns) = (n * D * 4, if moe.is_some() { n * LAT * 8 } else { 0 });
        self.wait(2, 6);
        if moe.is_some() {
            let t0 = Instant::now();
            let late = self.team.busy.load(Acquire);
            while self.team.busy.load(Acquire) { self.link.idle(); }
            if n >= MANY {
                let d = if late { -t0.elapsed().as_secs_f64() } else { t0.saturating_duration_since(*self.team.end.lock().unwrap()).as_secs_f64() };
                self.hot.ahead = (self.hot.ahead + 0.25 * d).clamp(-0.2, 0.2);
            }
            if self.carded { for (a, h) in unsafe { b.acc.sl(0, n * LAT).iter_mut().zip(self.hot.sums.sl(0, n * LAT)) } { *a += *h; } }
            unsafe { std::ptr::copy_nonoverlapping(b.acc.0 as *const u8, self.fa.at(nu), ns); }
            self.lap(5);
        }
        self.link.swap(raw(self.fa, 0, nu + ns), raw(self.fb, 0, nu + ns));
        self.lap(7);
        cu.send(self.ub as _, self.fb.0, nu);
        if let Some(m) = moe {
            let cm = l.ffn.as_ref().unwrap().moe.as_ref().unwrap();
            for t in 0..n { unsafe {
                let theirs = P(self.fb.at(nu) as *mut i64);
                let (a, o) = (b.acc.sl(t * LAT, LAT), theirs.sl(t * LAT, LAT));
                for (a, o) in a.iter_mut().zip(o) { *a += *o; }
                finish(cm, a, &b.xl, t);
                let x = b.xl.at(t);
                std::ptr::copy_nonoverlapping(x.q, self.hq.at(t * LAT), LAT);
                std::ptr::copy_nonoverlapping(x.s, self.hs.at(t * LAT / 32), LAT / 32);
            } }
            self.lap(8);
            cu.send(self.q, self.hq.0, n * LAT);
            cu.send(self.qs, self.hs.0, n * LAT / 32);
            self.product(&m.up, self.q, self.qs, self.u2, D, n);
        }
        cu.go("nwrite", n, 1, 256, &[self.x, f.write, self.u, self.ub, if moe.is_some() { self.u2 } else { 0 }]);
    }
    /// This card's half of a layer's heads for the n tokens from position `base` on, into mq and ms: the product that follows, and how many
    /// numbers a token has.
    fn heads<'a>(&mut self, c: &'a PL, n: usize, base: usize) -> (&'a W, usize) {
        let cu = self.cu;
        self.read(&c.read, if c.att.is_some() { self.o } else { 0 }, n);
        if let Some(r) = &c.rec {
            self.product(&r.p, self.q, self.qs, self.big, YS, n);
            cu.go("nconv_12", n, HS, 128, &[self.big, r.past, r.conv, r.dt, r.a, self.qk, self.v, self.ab, base as u64]);
            cu.go("ndelta_12", HS, 1, 128, &[r.s, self.qk, self.v, self.ab, self.mid, n as u64, if n <= DRAFT { r.snap } else { 0 }]);
            cu.go("nout_12", n, HS, 64, &[self.mid, self.big, r.norm, self.mq, self.ms]);
            for t in n.saturating_sub(DRAFT)..n { cu.copy(r.past + ((base + t) % 8 * CS * 4) as u64, self.big + (t * YS * 4) as u64, CS * 4); }
            (&r.out, GS)
        } else {
            let r = c.att.as_ref().unwrap();
            self.product(&r.p, self.q, self.qs, self.big, YA, n);
            cu.go("nkv", n, 1, 256, &[self.big, r.kn[0], r.kn[1], r.k, r.v, r.ik, base as u64, self.step as u64, self.near as u64, r.k2, r.v2, r.ik2, self.off as u64, self.thin as u64, r.wh]);
            let (mut wh, mut shelf) = (r.wh, r.shelf);
            if base + n > TOP {
                let few = n < DRAFT;
                // (each block takes a stretch of the positions)
                let len = if few { 32 } else { (base + n).div_ceil(64).next_multiple_of(128) };
                cu.go("nln", n, 1, 96, &[self.o, r.qn[0], r.qn[1], r.proj, self.q, self.qs, self.hw]);
                self.product(&r.iq, self.q, self.qs, self.iq, IX, n);
                for t in (0..n).step_by(PICK) {
                    let (k, base) = (PICK.min(n - t), base + t);
                    cu.go(if few { "nscore_8" } else { "nscore_16" }, (base + k).div_ceil(len), 1, 256, &[self.iq + (t * IX * 4) as u64, self.hw + (t * 16) as u64, r.ik, self.f, self.cap as u64, base as u64, k as u64, self.step as u64, self.near as u64, r.ik2, self.thin as u64, len as u64]);
                    cu.go(if few { "npick_8" } else { "npick_16" }, k, 1, if few { 1024 } else { 256 }, &[self.f, self.sel + (t * TOP * 4) as u64, self.cap as u64, base as u64]);
                }
                if base + n > self.near && self.want != 0 {
                    self.turn += 1;
                    let (np, turn) = (base + n - self.near, self.turn as u64);
                    cu.go("nwant", n, 1, 256, &[self.sel, self.want, base as u64, self.near as u64, turn]);
                    let most = if few { SHELF } else { self.most };
                    if few {
                        cu.go("nshelf", 1, 1, 256, &[self.want, r.wh, r.own, self.list, np as u64, turn, OLD as u64]);
                    } else {
                        (wh, shelf, self.void) = (self.wide, self.shelf, true);
                        cu.go("nshelves", 1, 1, 256, &[self.want, wh, self.list, np as u64, turn, most as u64]);
                    }
                    cu.go("nbring", np.min(n * TOP).min(most).div_ceil(32), 1, 256, &[self.list, r.k2, shelf, self.off as u64, most as u64]);
                }
            }
            let parts = (base + n).min(TOP).div_ceil(256);
            cu.go("nkeys", n, parts, 256, &[self.big, r.k, self.sel, self.w, self.m, base as u64, self.step as u64, self.near as u64, r.k2, self.off as u64, wh, shelf]);
            cu.go("nvals", n, parts, 256, &[r.v, self.sel, self.w, self.m, self.po, self.ps, base as u64, self.step as u64, self.near as u64, r.v2, self.off as u64, wh, shelf]);
            cu.go("nato", n, NH / 2, 256, &[self.po, self.ps, self.mq, self.ms, base as u64]);
            (&r.out, GA)
        }
    }
    /// How many of the next `left` tokens to read together.
    pub fn lot(&self, left: usize) -> usize {
        let fits = |n: usize| { let held = self.held_by(self.pos + n) + Spots::at(0, n).1 + 4096; self.share.iter().all(|&s| s >= held) };
        let mut n = left.min(wide());
        while n > MOST && !fits(n) { n = (n - 1) / MOST * MOST; }
        n
    }
    /// A pass of more than MOST tokens, none of whose logits are wanted. All go through a layer before any goes on to the next: MOST at a time
    /// through its heads and feed-forward, all together through its experts, so that each of these is sent to the card once.
    /// The bits are those of short passes. What it needs on the card lies between the context and the experts there.
    fn long(&mut self, toks: &[u32]) {
        let (cu, n, base, md) = (self.cu, toks.len(), self.pos, self.md);
        assert!(n <= wide() && base + n <= self.cap);
        self.t = Instant::now();
        self.settle(n);
        self.feed(Some(toks[0]));
        let parts: Vec<(usize, usize)> = (0..n).step_by(MOST).map(|a| (a, MOST.min(n - a))).collect();
        let (g, all) = Spots::at((self.hot.end - self.share[self.me] as u64 + self.held_by(base + n) as u64).next_multiple_of(256), n);
        assert!(g.x + all as u64 <= spot(self.hot.end, 0) + SPOT as u64 - (self.dir.open[self.me] * SPOT) as u64);
        let x0 = self.x;
        let xs = |a: usize| g.x + (a * S * D * 4) as u64;
        for &(a, k) in &parts {
            for t in 0..k { unsafe {
                let o = self.hx.sl(t * S * D, D);
                self.row(toks[a + t], o);
                for s in 1..S { std::ptr::copy_nonoverlapping(o.as_ptr(), self.hx.at((t * S + s) * D), D); }
            } }
            cu.send(xs(a), self.hx.0, k * S * D);
            cu.sync();
        }
        let layers = std::mem::take(&mut self.l);
        for (li, (c, l)) in layers.iter().zip(&md.l).enumerate() {
            let t = Instant::now();
            self.layer_long(li, c, l, n, base, &parts, g);
            let d = crate::gpu::heat::ease(t.elapsed());
            if !d.is_zero() { std::thread::sleep(d); self.t = Instant::now(); }
        }
        self.l = layers;
        // (the draft layer sees each part before the next one's outputs take its place)
        for &(a, k) in &parts {
            self.x = xs(a);
            self.read(&self.head, if self.next.is_some() { self.hh } else { 0 }, k);
            self.x = x0;
            self.pos += k;
            self.hist.extend(&toks[a..a + k]);
            self.h0 = base + a;
            self.dir.age();
            self.feed(toks.get(a + k).copied());
        }
        cu.sync();
        self.lap(9);
        cu.tell();
    }
    fn layer_long(&mut self, li: usize, c: &PL, l: &Layer, n: usize, base: usize, parts: &[(usize, usize)], g: Spots) {
        let (cu, b, x0) = (self.cu, self.b, self.x);
        let xs = |a: usize| g.x + (a * S * D * 4) as u64;
        let us = |a: usize| g.u + (a * D * 4) as u64;
        let moe = c.ffn.as_ref().and_then(|f| f.moe.as_ref());
        if let Some(m) = moe {
            for &(a, k) in parts {
                self.x = xs(a);
                self.read(&m.read, self.o, k);
                cu.go("nrt", NE / 64, k.div_ceil(4), 64, &[m.router, self.o, self.lg, k as u64]);
                self.product(&m.down, self.q, self.qs, self.la, LAT, k);
                cu.fetch(b.lg.at(a * NE), self.lg, k * NE);
                cu.fetch(b.la.at(a * LAT), self.la, k * LAT);
            }
            cu.mark(self.far.asked);
        }
        let mut heads = None;
        for (i, &(a, k)) in parts.iter().enumerate() {
            self.x = xs(a);
            let (out, w) = self.heads(c, k, base + a);
            let h = self.far.ha.at(a * GA / 32 * 36);
            cu.fetch(h, self.mq, k * w);
            cu.fetch(h.wrapping_add(k * w), self.ms, k * w / 8);
            cu.mark(self.far.heads[i]);
            heads = Some((out, w));
        }
        self.x = x0;
        let (out, w) = heads.unwrap();
        let load = moe.map(|_| { self.wait_for(self.far.asked, 1); let o = self.route_long(li, n, l.ffn.as_ref().unwrap().moe.as_ref().unwrap(), g, c.att.is_some()); self.lap(2); o });
        for (i, &(a, k)) in parts.iter().enumerate() {
            self.wait_for(self.far.heads[i], 3);
            let (h, o) = (P(self.far.ha.at(a * GA / 32 * 36)), P(self.far.hb.at(a * GA / 32 * 36)));
            self.link.swap(raw(h, 0, k * w / 32 * 36), raw(o, 0, k * w / 32 * 36));
            self.lap(4);
            cu.send(self.mq, h.0, k * w);
            cu.send(self.ms, h.at(k * w), k * w / 8);
            cu.send(self.mid, o.0, k * w / 32 * 36);
            cu.go("njoin", k, 1, 256, &[self.mq, self.ms, self.mid, self.mid + (k * w) as u64, self.q, self.qs, w as u64, self.me as u64]);
            self.product(out, self.q, self.qs, self.u, D, k);
            cu.go("nwrite", k, 1, 256, &[xs(a), c.write, self.u, 0, 0]);
            let Some(f) = &c.ffn else { continue };
            self.x = xs(a);
            self.read(&f.read, 0, k);
            self.x = x0;
            self.product(&f.up, self.q, self.qs, self.mid, f.up.rows, k);
            cu.go("nact", k, f.up.rows / 2048, 64, &[self.mid, self.mq, self.ms, f.up.rows as u64]);
            self.product(&f.down, self.mq, self.ms, us(a), D, k);
            cu.fetch(self.far.fa.at(a * D), us(a), k * D);
            cu.mark(self.far.ffn[i]);
        }
        let Some(f) = &c.ffn else { return };
        for (i, &(a, k)) in parts.iter().enumerate() {
            self.wait_for(self.far.ffn[i], 6);
            self.link.swap(raw(self.far.fa, a * D, k * D), raw(self.far.fb, a * D, k * D));
            self.lap(7);
            cu.send(self.ub, self.far.fb.at(a * D), k * D);
            cu.go("nplus", k, 1, 256, &[us(a), self.ub]);
            if moe.is_none() { cu.go("nwrite", k, 1, 256, &[xs(a), f.write, us(a), 0, 0]); }
        }
        let (Some(m), Some((load, from))) = (moe, load) else { return };
        let mine = Instant::now();
        while self.team.busy.load(Acquire) || !load.done.load(Acquire) { self.link.idle(); }
        self.lap(5);
        // the processor gets as much as it can do while the card is busy
        let (cpu, card) = (*self.team.end.lock().unwrap() - from, load.end.lock().unwrap().unwrap().max(mine) - from);
        let p = &mut self.far.part[c.att.is_none() as usize];
        *p = (*p * (card.as_secs_f64() / cpu.as_secs_f64().max(1e-6)).clamp(0.5, 2.0).powf(0.7)).clamp(1e-6, 1e-3);
        let cm = l.ffn.as_ref().unwrap().moe.as_ref().unwrap();
        for &(a, k) in parts {
            let (s, h) = unsafe { (b.acc.sl(a * LAT, k * LAT), self.far.sums.sl(a * LAT, k * LAT)) };
            for (s, h) in s.iter_mut().zip(h) { *s += *h; }
            self.lap(8);
            self.link.swap(raw(b.acc, a * LAT, k * LAT), raw(self.far.theirs, 0, k * LAT));
            self.lap(7);
            for t in 0..k { unsafe {
                let (s, o) = (b.acc.sl((a + t) * LAT, LAT), self.far.theirs.sl(t * LAT, LAT));
                for (s, o) in s.iter_mut().zip(o) { *s += *o; }
                finish(cm, s, &b.xl, a + t);
                let x = b.xl.at(a + t);
                std::ptr::copy_nonoverlapping(x.q, self.far.hq.at((a + t) * LAT), LAT);
                std::ptr::copy_nonoverlapping(x.s, self.far.hs.at((a + t) * LAT / 32), LAT / 32);
            } }
            cu.send(self.q, self.far.hq.at(a * LAT), k * LAT);
            cu.send(self.qs, self.far.hs.at(a * LAT / 32), k * LAT / 32);
            self.product(&m.up, self.q, self.qs, self.u2, D, k);
            cu.go("nwrite", k, 1, 256, &[xs(a), f.write, us(a), 0, self.u2]);
            self.lap(8);
        }
    }
    /// `route` for a long reading: those of this computer's experts that the fewest tokens want go to the processor, the others to the card.
    fn route_long(&mut self, li: usize, n: usize, m: &Moe, g: Spots, att: bool) -> (Arc<Load>, Instant) {
        const T: usize = 4;
        let (b, md, cu, from) = (self.b, self.md, self.cu, Instant::now());
        let one = |i: usize| for t in (i..n).step_by(T) { choose(md, m, b, t); unsafe { b.xl.put(t, b.la.at(t * LAT), LAT); } };
        std::thread::scope(|s| { for i in 1..T { let one = &one; s.spawn(move || { crate::sys::aside(); one(i) }); } one(0); });
        note(li, n, b);
        let mut c = [0usize; NE];
        for i in 0..n * K { c[unsafe { *b.ex.at(i) } as usize] += 1; }
        let v: Vec<(usize, usize)> = c.iter().enumerate().filter(|(_, c)| **c > 0).map(|(e, c)| (e, *c)).collect();
        let (mut who, mut todo) = ([9u8; NE], vec![]);
        self.dir.assign(li, n, &v, &mut who, &mut todo);
        self.perform(&todo);
        let me = self.me as u8;
        let here = |e: usize| !md.tab[li * NE + e].load(Acquire).is_null();
        let mut mine: Vec<(usize, usize, bool)> = v.iter().filter(|x| who[x.0] == me).map(|&(e, k)| (e, k, here(e))).collect();
        // (what is still to be read from the file last)
        mine.sort_by_key(|x| (!x.2, std::cmp::Reverse(x.1)));
        let (mut room, mut left) = (self.far.part[!att as usize] * n as f64, MOST * K);
        for x in mine.iter().rev().filter(|x| x.2) {
            room -= ours(x.1);
            if room < 0.0 || x.1 > left { break; }
            left -= x.1;
            who[x.0] = 5;
        }
        self.work.set(li, n, |e| who[e] == 5, b);
        self.team.go(&self.work);
        let mut uses = vec![vec![]; NE];
        for i in 0..n * K { unsafe { let e = *b.ex.at(i) as usize; if who[e] == 2 + me || who[e] == me { uses[e].push(((i / K) as i32, *b.wt.at(i))); } } }
        let (mut u, mut on) = (0, vec![]);
        for &(e, _) in &v { if who[e] == 2 + me {
            let p = self.dir.card[self.me].slots.iter().position(|&y| y == li * NE + e).unwrap();
            jobs(spot(self.hot.end, p), &uses[e], &mut u, &mut on);
        } }
        let todo = mine.iter().filter(|x| who[x.0] == me).map(|x| { let mut o = vec![]; jobs(0, &uses[x.0], &mut 0, &mut o); (x.0, o) }).collect();
        let (h, first, sz) = (self.far.h, n * (LAT + LAT / 8), size_of::<Job<EIGHT>>());
        unsafe {
            for t in 0..n {
                let i = b.xl.at(t);
                std::ptr::copy_nonoverlapping(i.q as *const u8, h.at(t * LAT), LAT);
                std::ptr::copy_nonoverlapping(i.s as *const u8, h.at(n * LAT + t * LAT / 8), LAT / 8);
            }
            for (k, j) in on.iter().enumerate() { (h.at(first + k * sz) as *mut Job<EIGHT>).write_unaligned(*j); }
        }
        cu.send_in(self.far.q, g.j, h.0, first + on.len() * sz);
        cu.go_in(self.far.q, "nzero", (n * LAT).div_ceil(256), 1, 256, &[g.acc, (n * LAT) as u64]);
        cu.mark_in(self.far.q, self.far.begun);
        let w = Arc::new(Load { li, n, here: on, todo: Mutex::new(todo), at: g.at, j: g.j, acc: g.acc, begun: self.far.begun, left: AtomicU64::new(LANES as u64), end: Mutex::new(None), done: AtomicBool::new(false) });
        for g in &self.far.go { g.send(w.clone()).unwrap(); }
        (w, from)
    }
    /// The draft layer's input, into the streams: from the tokens and, in the second stream, what the model made of those before.
    fn mixed(&self, x: &PNext, toks: &[u32]) {
        let (cu, n) = (self.cu, toks.len());
        for (t, &k) in toks.iter().enumerate() { self.row(k, unsafe { self.hx.sl(t * D, D) }); }
        cu.send(self.u, self.hx.0, n * D);
        cu.go("nseed", n, 1, 256, &[self.x, self.u, 0]);
        let at = |r: &Rd, q: u64, s: u64| cu.go("nread", n, 1, 96, &[self.x, r.w, r.norm, 0, q, s]);
        let s = self.mid + (n * D) as u64;
        at(&x.en, self.mid, s);
        at(&x.hn, self.mq, self.ms);
        cu.go("njoin", n, 1, 256, &[self.mid, s, self.mq, self.ms, self.q, self.qs, D as u64, 0]);
        self.product(&x.eh, self.q, self.qs, self.u, D, n);
        cu.go("nseed", n, 1, 256, &[self.x, self.u, 0]);
    }
    /// Shows the draft layer the tokens it hasn't seen, up to the last if the one after that is known.
    fn feed(&mut self, next: Option<u32>) {
        let to = self.pos - next.is_none() as usize;
        if self.next.is_none() || self.fed >= to { return; }
        let (cu, n, base) = (self.cu, to - self.fed, self.fed);
        assert!(base >= self.h0 && n <= MOST);
        let toks: Vec<u32> = (base..to).map(|i| self.hist.get(i + 1).copied().or(next).unwrap()).collect();
        let x = self.next.take().unwrap();
        // (what the pass before copies from here must have gone)
        cu.sync();
        cu.go("nseed", n, 1, 256, &[self.x, self.hh + ((base - self.h0) * D * 4) as u64, 1]);
        self.mixed(&x, &toks);
        self.read(&x.l.read, 0, n);
        let r = x.l.att.as_ref().unwrap();
        self.product(&r.p, self.q, self.qs, self.big, YA, n);
        cu.go("nkv", n, 1, 256, &[self.big, r.kn[0], r.kn[1], r.k, r.v, r.ik, base as u64, self.step as u64, self.near as u64, r.k2, r.v2, r.ik2, self.off as u64, self.thin as u64, r.wh]);
        cu.sync();
        self.next = Some(x);
        self.fed = to;
    }
    /// Guesses at most m tokens after `last`, which follows the tokens read so far.
    fn guess(&mut self, last: u32, m: usize) -> Vec<u32> {
        self.t = Instant::now();
        if self.void { self.clear(); }
        let (cu, md, from) = (self.cu, self.md, self.fed);
        self.feed(Some(last));
        let n = self.pos - from;
        if n > 1 { cu.copy(self.x, self.x + ((n - 1) * S * D * 4) as u64, D * 4); }
        let x = self.next.take().unwrap();
        let (hv, hp) = (VOCAB / 2, VOCAB / 16);
        let (mut o, mut sure) = (vec![], 1.0);
        for j in 0..m {
            self.layer(L, &x.l, &md.next.as_ref().unwrap().l, 1, self.pos - 1 + j);
            self.read(&x.head, self.o, 1);
            // the first computer has the common tokens; it chooses, and stops when it isn't sure
            let mut say = [u32::MAX];
            if self.me == 0 {
                for (i, w) in self.out[..COMMON].iter().enumerate() { self.product(w, self.q, self.qs, self.lo + (i * hp * 4) as u64, hv, 1); }
                cu.fetch(self.hl.0, self.lo, COMMON * hp);
                cu.mark(self.ev[0]);
                self.wait(0, 13);
                let v = unsafe { self.hl.sl(0, COMMON * hp) };
                let (k, p) = top(v);
                sure *= p;
                if sure >= unsure() { say = [k as u32]; }
                self.link.swap(&say[0].to_le_bytes(), &mut []);
            } else {
                let mut a = [0u8; 4];
                self.link.swap(&[], &mut a);
                say = [u32::from_le_bytes(a)];
            }
            self.lap(13);
            if say[0] == u32::MAX { break; }
            o.push(say[0]);
            if j + 1 < m {
                cu.sync();
                cu.go("nseed", 1, 1, 256, &[self.x, self.o, 1]);
                self.mixed(&x, &say);
            }
        }
        cu.sync();
        self.next = Some(x);
        o
    }
    /// Of the last pass's n tokens only the first `a` count.
    fn back(&mut self, n: usize, a: usize) {
        assert!(a > 0 && a <= n && n <= DRAFT);
        if a == n { return; }
        for r in self.l.iter().filter_map(|l| l.rec.as_ref()) { self.cu.copy(r.s, r.snap + ((a - 1) * STATE) as u64, STATE); }
        self.pos -= n - a;
        self.hist.truncate(self.pos);
        self.fed = self.fed.min(self.pos);
    }
    /// Before a pass of n tokens: tells the other computer how it went, and has experts moved.
    fn settle(&mut self, n: usize) {
        let ram = { let far = self.md.far.lock().unwrap(); self.dir.ram[self.me].fly.iter().take_while(|f| !far.s.tab[f.0].load(Acquire).is_null()).count() };
        let (ns, card) = (self.team.ns.swap(0, Relaxed), self.hot.come.swap(0, Acquire));
        let file = self.team.file.swap(0, Relaxed);
        self.laps[10] += ns as f64 / 1e9;
        self.laps[11] += file as f64 / 1e9;
        self.laps[12] += self.team.wake.swap(0, Relaxed) as f64 / 1e9;
        let mine = [ram as u32, card as u32, ((ns - file) / 1000) as u32];
        let v = ints(&mut self.link, &mine, 3);
        let theirs = [v[0], v[1], v[2]];
        let open = self.open(self.pos + n, n);
        let o = self.dir.balance(n, if self.me == 0 { [mine, theirs] } else { [theirs, mine] }, open);
        // (the context may only take a place when nothing is on its way there)
        while (self.hot.come.load(Acquire) as usize) < self.dir.late[self.me] { self.link.idle(); }
        self.perform(&o);
    }
    /// What the context takes of the cards when it has `n` tokens and grows some more.
    fn held_by(&self, n: usize) -> usize {
        let n = (n + DRAFT + 256).min(self.cap + DRAFT);
        n.min(self.near) * self.step + n.saturating_sub(self.near) * self.thin
    }
    /// The cards' places for experts then, before a pass of `k` tokens.
    fn open(&self, n: usize, k: usize) -> [usize; 2] {
        let most = std::env::var("A16_HOT").ok().and_then(|s| s.parse().ok()).unwrap_or(NONE);
        let held = self.held_by(n) + if k > MOST { Spots::at(0, k).1 + 256 } else { 0 };
        self.share.map(|s| (s.saturating_sub(held) / SPOT).min(most))
    }
    fn perform(&self, v: &[Task]) {
        if v.is_empty() { return; }
        let far = self.md.far.lock().unwrap();
        for &(s, what, i, x) in v {
            if s != self.me { continue; }
            match what {
                Do::Now | Do::Later => far.s.place(i, x, what == Do::Now),
                Do::Hurry => { far.s.q.lock().unwrap().push_front(i); far.s.c.notify_one(); }
                Do::Card => self.hot.go.send((i, x)).unwrap(),
            }
        }
    }
    /// The times since the last call, of n tokens.
    fn tell(&mut self, n: usize) { for (k, p) in LAPS.iter().zip(&mut self.laps) { println!("  {k:26} {:8.2} ms a token", std::mem::take(p) * 1e3 / n as f64); } self.by(); }
    pub fn by(&self) { println!("  by experts a layer: {}", std::mem::take(&mut *self.team.by.lock().unwrap()).iter().enumerate().filter(|x| x.1.0 > 0).map(|(i, x)| format!("{i}: {} x {:.0} us", x.0, x.1 as f64 / 1e3 / x.0 as f64)).collect::<Vec<_>>().join(", ")); }
    /// Chooses the experts and has this computer's share run.
    fn route(&mut self, li: usize, n: usize, m: &Moe) {
        let b = self.b;
        for t in 0..n { choose(self.md, m, b, t); unsafe { b.xl.put(t, b.la.at(t * LAT), LAT); } }
        note(li, n, b);
        let mut c = [0usize; NE];
        for i in 0..n * K { c[unsafe { *b.ex.at(i) } as usize] += 1; }
        let v: Vec<(usize, usize)> = c.iter().enumerate().filter(|(_, c)| **c > 0).map(|(e, c)| (e, *c)).collect();
        let (mut who, mut todo) = ([9u8; NE], vec![]);
        self.dir.assign(li, n, &v, &mut who, &mut todo);
        self.perform(&todo);
        let me = self.me as u8;
        // of a long pass, what the most tokens want is sent to the card, as long as that is done before the processor
        let mut sent = vec![];
        if n >= MANY {
            let mut m: Vec<(usize, usize)> = v.iter().copied().filter(|x| who[x.0] == me && !self.md.tab[li * NE + x.0].load(Acquire).is_null()).collect();
            m.sort_by_key(|x| std::cmp::Reverse(x.1));
            let (mut card, mut cpu) = (self.hot.ahead, v.iter().filter(|x| who[x.0] == me).map(|x| ours(x.1)).sum::<f64>());
            for (e, k) in m {
                card += self.hot.each + 0.00008 + k as f64 * 0.00001;
                cpu -= ours(k);
                if card > cpu { break; }
                who[e] = 4;
                sent.push((e, vec![]));
            }
        }
        self.work.set(li, n, |e| who[e] == me, b);
        self.team.go(&self.work);
        self.jobs.clear();
        self.carded = false;
        let mut uses = vec![vec![]; NE];
        for i in 0..n * K { unsafe { let e = *b.ex.at(i) as usize; if who[e] == 2 + me || who[e] == 4 { uses[e].push(((i / K) as i32, *b.wt.at(i))); } } }
        let mut u = 0;
        for &(e, _) in &v { if who[e] == 2 + me {
            let p = self.dir.card[self.me].slots.iter().position(|&y| y == li * NE + e).unwrap();
            jobs(spot(self.hot.end, p), &uses[e], &mut u, &mut self.jobs);
        } }
        for (e, o) in &mut sent { jobs(self.hot.spot, &uses[*e], &mut 0, o); }
        if self.jobs.is_empty() && sent.is_empty() { return; }
        self.carded = true;
        self.hot.run(self.cu, self.md, b, li, &self.jobs, &sent, n);
    }
}
/// About how long the processor takes for an expert that k tokens want, in seconds.
fn ours(k: usize) -> f64 { 0.00007 + 0.00005 * k as f64 }

// ---- the two computers' conversation ----
/// The file beside the model with how much each expert was used: an f32 each.
static KEPT: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
fn uses() -> std::path::PathBuf { std::env::var("A16_USES").map(Into::into).unwrap_or_else(|_| KEPT.get().unwrap().clone()) }
const HELLO: u32 = 0x4e414e35;
fn ints(l: &mut Link, out: &[u32], n: usize) -> Vec<u32> {
    let o: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut i = vec![0u8; n * 4];
    l.swap(&o, &mut i);
    i.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
/// What the first computer tells the other: 0, read these tokens; 1, begin anew; 2, the end; 3, print the times; 4, keep only the first of the
/// last pass's tokens; 5, guess what follows this one; 6, keep the state in this place; 7, go back to it;
/// 8, a picture's rows; 9, forget a picture; 11, read these many tokens (`long`).
impl Pair {
    /// (At most `lot` tokens; of more than MOST no logits.)
    pub fn forward(&mut self, toks: &[u32], rows: &[usize]) {
        if toks.len() > MOST {
            assert!(rows.is_empty());
            ints(&mut self.link, &[11, toks.len() as u32, 0].into_iter().chain(toks.iter().copied()).collect::<Vec<_>>(), 0);
            return self.long(toks);
        }
        let v: Vec<u32> = [0, toks.len() as u32, rows.len() as u32].into_iter().chain(toks.iter().copied()).chain(rows.iter().map(|&r| r as u32)).collect();
        ints(&mut self.link, &v, 0);
        self.pass(toks, rows);
    }
    /// Of the last pass's n tokens only the first `a` count.
    pub fn keep(&mut self, n: usize, a: usize) { if a < n { ints(&mut self.link, &[4, n as u32, a as u32], 0); self.back(n, a); } }
    /// At most m tokens that may come after `last`, by the draft layer.
    pub fn draft(&mut self, last: u32, m: usize) -> Vec<u32> {
        if m == 0 || self.next.is_none() { return vec![]; }
        ints(&mut self.link, &[5, last, m as u32], 0);
        self.guess(last, m)
    }
    pub fn again(&mut self) { ints(&mut self.link, &[1, 0, 0], 0); self.reset(); }
    pub fn mark(&mut self, i: usize) { ints(&mut self.link, &[6, i as u32, 0], 0); self.hold(i); }
    pub fn rewind(&mut self, i: usize) { ints(&mut self.link, &[7, i as u32, 0], 0); self.back_to(i); }
    /// Has the other computer print its times.
    pub fn show(&mut self, n: usize) { ints(&mut self.link, &[3, n as u32, 0], 0); }
    /// Keeps how much the experts were used, for the next start. (Older uses fade: all count as 3,000 passes at most.)
    pub fn save(&self) {
        let v: Vec<f32> = self.used.iter().zip(&self.dir.uses).map(|(a, b)| a + b).collect();
        let k = ((28 * K * 3000) as f32 / v.iter().sum::<f32>()).min(1.0);
        let b: Vec<u8> = v.iter().flat_map(|x| (x * k).to_le_bytes()).collect();
        let to = uses();
        let new = to.with_extension("new");
        if let Err(e) = std::fs::write(&new, b).and_then(|_| std::fs::rename(&new, &to)) { eprintln!("can't keep {}: {e}", to.display()); }
    }
    pub fn end(&mut self) { if std::env::var("A16_KEEP").as_deref() != Ok("0") { self.save(); } ints(&mut self.link, &[2, 0, 0], 0); }
    pub fn logits(&self) -> P<f32> { self.b.logits }
    pub fn missed(&self) -> (u64, u64, u64) { (self.dir.asked, self.dir.missed, self.dir.hot) }
    /// Waits until this computer has read all the experts it holds at the start.
    pub fn ready(&mut self) { while self.hot.come.load(Acquire) < self.first { std::thread::sleep(Duration::from_millis(5)); } self.hot.come.fetch_sub(self.first, Relaxed); self.first = 0; let f = self.md.far.lock().unwrap(); while !f.s.q.lock().unwrap().is_empty() { std::thread::sleep(Duration::from_millis(20)); } }
    fn rest(&mut self) { let v = self.dir.rest(&self.all, &self.used); self.perform(&v); self.ready(); self.hot.time(self.cu, self.md);
        let (mine, m) = ((self.hot.each * 1e9) as u32, self.me);
        let theirs = ints(&mut self.link, &[mine], 1)[0];
        (self.dir.each[m], self.dir.each[1 - m]) = (mine as f64 / 1e9, theirs as f64 / 1e9);
    }
    /// The first computer, over the connections of `reach`.
    pub fn call(md: &'static Model, path: &str, (f, f2): (TcpStream, TcpStream), cap: usize, nt: usize) -> Pair {
        crate::pool::here(0);
        let _ = KEPT.set(Path::new(path).with_extension("uses"));
        let mut link = Link::new(f, f2, nt, false);
        let mine = md.far.lock().unwrap().slots.len();
        let v = ints(&mut link, &[HELLO + md.next.is_some() as u32, cap as u32, mine as u32], 2);
        assert!(v[0] == HELLO + md.next.is_some() as u32, "the other computer runs another version, or only one of them has next=");
        let mut p = Pair::new(md, link, 0, cap, [mine, v[1] as usize], nt);
        p.ready();
        ints(&mut p.link, &[HELLO], 1);
        p.rest();
        p.link.patience = Duration::from_secs(20);
        p
    }
}
/// Connects to the other computer, which then loads its part. (It may take a moment to come back from the last time.)
pub fn reach(to: &str) -> (TcpStream, TcpStream) {
    let t = Instant::now();
    let c = || loop {
        match TcpStream::connect(to) {
            Ok(c) => break c,
            Err(_) if t.elapsed().as_secs() < 10 => std::thread::sleep(Duration::from_millis(200)),
            Err(e) => { eprintln!("can't reach the other computer at {to}: {e}"); std::process::exit(1) }
        }
    };
    (c(), c())
}
/// a16 nano-help <gguf> at=<this computer's address on the link>:<port> [ram=GB] [pt=threads] [next=<gguf of the draft layer>]: the second computer.
pub fn help(path: &str, at: &str, ram: usize, nt: usize, next: Option<&str>) {
    let l = TcpListener::bind(at).unwrap_or_else(|e| panic!("can't listen at {at}: {e}"));
    println!("waiting at {at}");
    let (f, who) = l.accept().unwrap();
    let (s, w2) = l.accept().unwrap();
    assert!(who.ip() == w2.ip());
    // (until it is called this computer's memory stays free)
    let free = crate::sys::spare() as f64 / 1e9;
    if ram == 0 && free < 9.0 { eprintln!("only {free:.1} GB of memory are free here: is another model loaded?"); std::process::exit(1) }
    let md: &'static Model = Box::leak(Box::new(Model::load(Path::new(path), ram, 0, true, next.map(Path::new))));
    crate::pool::here(0);
    let mut link = Link::new(f, s, nt, true);
    let mine = md.far.lock().unwrap().slots.len();
    let v = ints(&mut link, &[HELLO + md.next.is_some() as u32, mine as u32], 3);
    assert!(v[0] == HELLO + md.next.is_some() as u32, "the other computer runs another version, or only one of them has next=");
    let mut p = Pair::new(md, link, 1, v[1] as usize, [v[2] as usize, mine], nt);
    p.ready();
    ints(&mut p.link, &[HELLO], 1);
    p.rest();
    p.link.patience = Duration::from_secs(20);
    loop {
        // (between passes this need not be quick for long)
        let since = Instant::now();
        let mut h = [0u8; 12];
        while !matches!(p.link.f.peek(&mut h), Ok(12)) {
            match p.link.f.peek(&mut h) { Ok(0) => { println!("the first computer has left"); return; } _ => {} }
            if since.elapsed() > Duration::from_millis(200) { std::thread::sleep(Duration::from_micros(100)); } else { p.link.idle(); }
        }
        let h = ints(&mut p.link, &[], 3);
        match h[0] {
            0 => {
                let (n, r) = (h[1] as usize, h[2] as usize);
                let v = ints(&mut p.link, &[], n + r);
                p.pass(&v[..n], &v[n..].iter().map(|&r| r as usize).collect::<Vec<_>>());
            }
            11 => { let v = ints(&mut p.link, &[], h[1] as usize); p.long(&v); }
            1 => p.reset(),
            8 => {
                let mut v = vec![0f32; h[2] as usize * D];
                p.link.swap(&[], unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) });
                p.pics.push((h[1], v));
            }
            9 => p.pics.retain(|p| p.0 != h[1]),
            10 => { p.state(h[1] == 1); ints(&mut p.link, &[0], 1); }
            6 => p.hold(h[1] as usize),
            7 => p.back_to(h[1] as usize),
            5 => { p.guess(h[1], h[2] as usize); }
            4 => p.back(h[1] as usize, h[2] as usize),
            3 => { println!("{} tokens:", h[1]); p.tell(h[1] as usize); }
            _ => { println!("done"); return; }
        }
    }
}
