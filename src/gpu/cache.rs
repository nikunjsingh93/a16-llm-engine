//! The routed experts, where memory has no room for all of them: a file beside the model holds them as the kernels read
//! them, memory those used most, and the others come from the SSD when a token needs them.
//!
//! An expert is one record: gate and up (data, then scales), down (data, then scales), filled up to whole pages.
use super::cuda::Cu;
use crate::kern::Tab;
use crate::load::{Ex, L, NE};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const PAGE: usize = 4096;
const MAGIC: &[u8; 8] = b"a16 ex 2";
const O_DIRECT: i32 = 0x4000;
/// Passes after which a use counts half: for what stays in memory, and for what the card keeps. (Tried on a recorded mix of
/// chats and long documents: with a longer memory than 10 passes, what the last text used keeps out what this one needs.)
const HALF: [f64; 2] = [10.0, 100.0];
/// A long pass counts no more than a short one could.
fn weight(n: usize) -> f64 { n.min(4) as f64 }

/// What a use by every token of a long pass counts (see `want_long`), and from how many tokens on the next layer's are read ahead.
const LONG: f64 = 16.0;
const AHEAD: usize = 256;

#[derive(Clone, Copy)]
struct Ask { l: usize, e: usize, to: usize }
#[derive(Default)]
struct Queue { now: VecDeque<Ask>, later: VecDeque<Ask> }
struct Shared { q: Mutex<Queue>, c: Condvar, f: File, at: Vec<(usize, usize)>, tab: Vec<&'static Tab>, read: AtomicU64 }
struct Slot { p: usize, of: usize }
struct Class { bytes: usize, slots: Vec<Slot> }
pub struct Cache {
    s: Arc<Shared>,
    class: Vec<Class>,
    /// each layer's class; usize::MAX where a layer's experts are all in memory elsewhere
    of: Vec<usize>,
    /// how much each expert was used, older uses counting less, by both measures; what a use counts now
    score: [Vec<f64>; 2],
    unit: [f64; 2],
    /// the last turn each was wanted in
    stamp: Vec<u32>,
    turn: u32,
    /// whether a slot is (or is about to be) an expert's
    has: Vec<bool>,
    /// those that must stay where they are: the card copies them
    held: Vec<bool>,
    /// those the card has: here they are the first to go
    card: Vec<bool>,
    hot: PathBuf,
    saved: Instant,
    pub asked: u64,
    pub missed: u64,
    /// `asked`, `missed` and bytes read when `times` was last asked
    told: [u64; 3],
    /// the card can copy them by itself
    pub pinned: bool,
}
fn name(model: &Path, end: &str) -> PathBuf { let mut s = model.as_os_str().to_owned(); s.push(end); s.into() }
/// What the file was made of: the model's size and time.
fn stamp(model: &Path) -> Vec<u8> {
    let m = std::fs::metadata(model).unwrap();
    let t = m.modified().unwrap().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    [&MAGIC[..], &m.len().to_le_bytes(), &t.to_le_bytes()].concat()
}
/// bytes of a record's four parts in a layer
pub fn parts(l: usize) -> [usize; 4] {
    use crate::kern::sub_bytes;
    let k = |gb: usize, db: usize| [1024 / 16 * 64 * sub_bytes(gb), 1024 * 4 * 4, 2048 / 16 * 16 * sub_bytes(db), 2048 * 4];
    match l { L => [1024 * 2048, 1024 * 4 * 4, 2048 * 512, 2048 * 4], 3..=32 => k(4, 5), _ => k(5, 6) }
}
fn places() -> (Vec<(usize, usize)>, usize) {
    let mut at = PAGE;
    let v = (0..=L).map(|l| { let n = parts(l).iter().sum::<usize>().next_multiple_of(PAGE); let r = (at, n); at += n * NE; r }).collect();
    (v, at)
}
/// bytes of all experts
pub fn whole() -> usize { places().1 - PAGE }
/// Which experts make room in a long pass at layer l: those of the layer `of` whose next turn is furthest away go first (the
/// passes go through the layers in turn, so that is the one just done).
fn turns(l: usize, of: usize) -> usize { (l + L - of) % (L + 1) }
/// Makes the file unless it is there; `layer` gives a layer's experts.
pub fn make(model: &Path, layer: impl Fn(usize) -> Ex) {
    let (p, st) = (name(model, ".experts"), stamp(model));
    let (at, all) = places();
    let mut h = vec![0; st.len()];
    if let Ok(mut f) = File::open(&p) { if f.metadata().unwrap().len() as usize == all && f.read_exact(&mut h).is_ok() && h == st { return; } }
    println!("preparing the experts for this machine, once: {:.1} GB in {}", all as f64 / 1e9, p.display());
    let f = File::create(&p).unwrap_or_else(|e| panic!("can't write {}: {e}", p.display()));
    f.set_len(all as u64).unwrap_or_else(|e| panic!("no room for {}: {e}", p.display()));
    for l in 0..=L {
        let ex = layer(l);
        let (o, n) = at[l];
        let mut b = vec![0u8; n * 32];
        for e0 in (0..NE).step_by(32) {
            for e in e0..e0 + 32 {
                let mut r = &mut b[(e - e0) * n..][..n];
                let mut add = |p: *const u8, k: usize| { r.write_all(unsafe { std::slice::from_raw_parts(p, k) }).unwrap(); };
                let z = parts(l);
                match &ex {
                    Ex::K { gu, down } => for (w, i) in [(gu, 0), (down, 2)] {
                        assert_eq!(w.stride, z[i]);
                        let (p, s) = unsafe { w.ex(e) };
                        add(p, z[i]);
                        add(s as *const u8, z[i + 1]);
                    },
                    Ex::W { gu, down } => for (w, i) in [(&gu[e], 0), (&down[e], 2)] {
                        add(w.p as *const u8, z[i]);
                        add(w.rs.as_ptr() as *const u8, z[i + 1]);
                    },
                    Ex::R(_) => unreachable!(),
                }
            }
            f.write_all_at(&b, (o + e0 * n) as u64).unwrap_or_else(|e| panic!("can't write {}: {e}", p.display()));
        }
        f.sync_data().unwrap();
        crate::sys::forget(f.as_raw_fd());
        ex.free();
    }
    f.write_all_at(&st, 0).unwrap();
    f.sync_all().unwrap();
}
impl Cache {
    /// Takes `room` bytes at the most, and begins to fill them with the experts used most before. A layer without a table
    /// has its experts elsewhere.
    pub fn new(cu: Option<&Cu>, model: &Path, tab: Vec<Option<&'static Tab>>, room: usize) -> Cache {
        let mut pinned = cu.is_some();
        let (at, _) = places();
        let f = File::options().read(true).custom_flags(O_DIRECT).open(name(model, ".experts")).unwrap();
        let mut class: Vec<Class> = vec![];
        let of: Vec<usize> = at.iter().zip(&tab).map(|(x, t)| if t.is_none() { usize::MAX } else { class.iter().position(|c| c.bytes == x.1).unwrap_or_else(|| { class.push(Class { bytes: x.1, slots: vec![] }); class.len() - 1 }) }).collect();
        let all: usize = at.iter().zip(&tab).filter(|x| x.1.is_some()).map(|x| x.0.1 * NE).sum();
        for (i, c) in class.iter_mut().enumerate() {
            let most = of.iter().filter(|&&k| k == i).count() * NE;
            let n = ((most as f64 * (room as f64 / all as f64).min(1.0)) as usize).max(NE + 8).min(most);
            let p = crate::sys::alloc::<u8>(n * c.bytes) as usize;
            pinned = pinned && cu.unwrap().pin(p as *mut u8, n * c.bytes);
            c.slots = (0..n).map(|k| Slot { p: p + k * c.bytes, of: usize::MAX }).collect();
        }
        let hot = name(model, ".hot");
        let mut score = vec![0f64; (L + 1) * NE];
        if let Ok(b) = std::fs::read(&hot) { if b.len() == score.len() * 8 { for (s, b) in score.iter_mut().zip(b.chunks(8)) { *s = f64::from_le_bytes(b.try_into().unwrap()); } } }
        static NONE: Tab = [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; NE];
        let tab = tab.into_iter().map(|t| t.unwrap_or(&NONE)).collect();
        let s = Arc::new(Shared { q: Default::default(), c: Condvar::new(), f, at, tab, read: AtomicU64::new(0) });
        for _ in 0..4 {
            let s = s.clone();
            std::thread::spawn(move || { crate::sys::aside(); s.serve() });
        }
        let mut c = Cache { s, class, of, score: [score.iter().map(|s| s * 1e-6).collect(), score], unit: [1.0; 2], stamp: vec![0; (L + 1) * NE], turn: 1, has: vec![false; (L + 1) * NE], held: vec![false; (L + 1) * NE], card: vec![false; (L + 1) * NE], hot, saved: Instant::now(), asked: 0, missed: 0, told: [0; 3], pinned };
        // the best of each class, the hottest first
        let mut id: Vec<usize> = (0..c.has.len()).collect();
        id.sort_by(|&a, &b| c.score[1][b].total_cmp(&c.score[1][a]).then((a % NE, a).cmp(&(b % NE, b))));
        let mut used = vec![0; c.class.len()];
        let mut q = c.s.q.lock().unwrap();
        for x in id {
            let k = c.of[x / NE];
            if k == usize::MAX { continue; }
            if let Some(s) = c.class[k].slots.get_mut(used[k]) {
                (s.of, c.has[x]) = (x, true);
                used[k] += 1;
                q.later.push_back(Ask { l: x / NE, e: x % NE, to: s.p });
            }
        }
        drop(q);
        c.s.c.notify_all();
        c
    }
    pub fn bytes(&self) -> (usize, usize) { (self.class.iter().map(|c| c.bytes * c.slots.len()).sum(), self.s.at.iter().zip(&self.of).filter(|x| *x.1 != usize::MAX).map(|x| x.0.1 * NE).sum()) }
    /// How often an expert was not in memory, and what came from the SSD, since the last call.
    pub fn times(&mut self) -> String {
        let now = [self.missed, self.asked, self.read()];
        let [m, a, r] = std::array::from_fn(|i| now[i] - self.told[i]);
        self.told = now;
        format!("experts {m} of {a} not there; {:.1} GB read", r as f64 / 1e9)
    }
    /// bytes read from the SSD so far
    pub fn read(&self) -> u64 { self.s.read.load(Relaxed) }
    /// Has these experts of layer l read, unless they are here: each with how many tokens want it. They then stay until
    /// the next call. Their addresses appear in the layer's table.
    pub fn want(&mut self, l: usize, more: bool, v: impl Iterator<Item = (usize, usize)>) {
        // (`more`: of the same layer, beside those of the last call)
        if !more { self.turn += 1; }
        let mut miss = vec![];
        for (e, n) in v {
            let x = l * NE + e;
            self.used(x, n);
            self.stamp[x] = self.turn;
            self.asked += 1;
            if !self.has[x] { miss.push(x); } else { self.hurry(x); }
        }
        self.missed += miss.len() as u64;
        self.take(miss, None);
    }
    /// The same for a long pass of n tokens, each of whose experts is named once. Such a pass uses nearly all experts of every
    /// layer, one layer after the other, so what it needs next must not go (the least used would be just that); and the
    /// next layer's missing ones are read while this one is worked on.
    pub fn want_long(&mut self, l: usize, n: usize, v: impl Iterator<Item = (usize, usize)>) {
        self.turn += 1;
        let mut miss = vec![];
        for (e, k) in v {
            let x = l * NE + e;
            // (how often a token wanted it: unlike a count up to 4, this tells the experts of a long pass apart)
            for s in 0..2 { self.score[s][x] += LONG * k as f64 / n as f64 * self.unit[s]; }
            self.stamp[x] = self.turn;
            self.asked += 1;
            if !self.has[x] { miss.push(x); } else { self.hurry(x); }
        }
        self.missed += miss.len() as u64;
        self.take(miss, Some((l, l)));
        if n < AHEAD { return; }
        let next = (1..=L).map(|d| (l + d) % (L + 1)).find(|&m| self.of[m] != usize::MAX);
        if let Some(m) = next {
            let mut v: Vec<usize> = (m * NE..m * NE + NE).filter(|&x| !self.has[x]).collect();
            v.sort_by(|&a, &b| self.score[0][b].total_cmp(&self.score[0][a]));
            self.take(v, Some((l, m)));
        }
    }
    /// One that is here or on its way: to the front, if it still waits among the first ones.
    fn hurry(&self, x: usize) {
        let (l, e) = (x / NE, x % NE);
        if !self.s.tab[l][e].load(Acquire).is_null() { return; }
        let mut q = self.s.q.lock().unwrap();
        if let Some(i) = q.later.iter().position(|a| a.l == l && a.e == e) { let a = q.later.remove(i).unwrap(); q.now.push_back(a); }
        drop(q);
        self.s.c.notify_one();
    }
    /// Has these experts of one layer read into the slots of others. `long`: a long pass is at the first layer, and these are
    /// the second one's; if that is another, they are read when nothing else is wanted, as many as find room.
    fn take(&mut self, miss: Vec<usize>, long: Option<(usize, usize)>) {
        let Some(&x) = miss.first() else { return };
        let c = &mut self.class[self.of[x / NE]];
        // the slots to take: the least used, but none of this turn's and none being read (one that only waits for that may go)
        let mut q = self.s.q.lock().unwrap();
        let mut waits = vec![false; self.has.len()];
        q.later.iter().for_each(|a| waits[a.l * NE + a.e] = true);
        let free = |s: &Slot| s.of == usize::MAX || !self.held[s.of] && self.stamp[s.of] != self.turn && (waits[s.of] || !self.s.tab[s.of / NE][s.of % NE].load(Acquire).is_null());
        let ahead = long.is_some_and(|(l, m)| l != m);
        // (what is read ahead does not push out its own layer's)
        let free = |s: &Slot| free(s) && !(ahead && s.of != usize::MAX && s.of / NE == x / NE);
        let turn = |s: &Slot| long.map_or(0, |(l, _)| turns(l, s.of / NE));
        let mut sl: Vec<((usize, f64), usize)> = c.slots.iter().enumerate().filter(|s| free(s.1)).map(|(i, s)| (if s.of == usize::MAX { (0, -1.0) } else if self.card[s.of] { (0, 0.0) } else { (turn(s), self.score[0][s.of]) }, i)).collect();
        if sl.len() > miss.len() { sl.select_nth_unstable_by(miss.len() - 1, |a, b| a.0.0.cmp(&b.0.0).then(a.0.1.total_cmp(&b.0.1))); }
        assert!(ahead || sl.len() >= miss.len(), "no room for a layer's experts");
        for (x, (_, i)) in miss.into_iter().zip(sl) {
            let s = &mut c.slots[i];
            if s.of != usize::MAX && waits[s.of] { q.later.retain(|a| a.l * NE + a.e != s.of); }
            if s.of != usize::MAX { self.has[s.of] = false; self.s.tab[s.of / NE][s.of % NE].store(std::ptr::null_mut(), Release); }
            (s.of, self.has[x]) = (x, true);
            let a = Ask { l: x / NE, e: x % NE, to: s.p };
            if ahead { q.later.push_back(a) } else { q.now.push_back(a) }
        }
        drop(q);
        self.s.c.notify_all();
    }
    /// Counts a use of an expert that the card has.
    pub fn used(&mut self, x: usize, n: usize) { for k in 0..2 { self.score[k][x] += weight(n) * self.unit[k]; } }
    /// How much the card would gain by having it.
    pub fn worth(&self, x: usize) -> f64 { self.score[1][x] }
    pub fn on_card(&mut self, x: usize, on: bool) { self.card[x] = on; }
    pub fn here(&self, x: usize) -> *mut u8 { self.s.tab[x / NE][x % NE].load(Acquire) }
    pub fn hold(&mut self, x: usize, on: bool) { self.held[x] = on; }
    /// A pass has gone by.
    pub fn age(&mut self) {
        for k in 0..2 {
            self.unit[k] *= 0.5f64.powf(-1.0 / HALF[k]);
            if self.unit[k] > 1e9 { self.score[k].iter_mut().for_each(|s| *s /= self.unit[k]); self.unit[k] = 1.0; }
        }
    }
    /// Notes now and then which experts are used most, for the next start.
    pub fn note(&mut self) {
        if self.saved.elapsed() < Duration::from_secs(60) { return; }
        self.saved = Instant::now();
        let b: Vec<u8> = self.score[1].iter().flat_map(|s| (s / self.unit[1]).to_le_bytes()).collect();
        // (a file of its own first: the engine may be stopped at any moment)
        let new = self.hot.with_extension("new");
        if std::fs::write(&new, b).is_ok() { let _ = std::fs::rename(new, &self.hot); }
    }
}
impl Shared {
    fn serve(&self) {
        loop {
            let mut q = self.q.lock().unwrap();
            let a = loop { match { let n = q.now.pop_front(); n.or_else(|| q.later.pop_front()) } { Some(a) => break a, None => q = self.c.wait(q).unwrap() } };
            drop(q);
            let (o, n) = self.at[a.l];
            let b = unsafe { std::slice::from_raw_parts_mut(a.to as *mut u8, n) };
            self.f.read_exact_at(b, (o + a.e * n) as u64).unwrap_or_else(|e| { eprintln!("can't read the experts' file: {e}"); std::process::abort() });
            self.read.fetch_add(n as u64, Relaxed);
            self.tab[a.l][a.e].store(a.to as *mut u8, Release);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// In a long pass the layer just done makes room first, the next one last.
    #[test]
    fn makes_room() {
        for l in [0, 5, L] {
            assert_eq!(turns(l, (l + L) % (L + 1)), 0);
            assert_eq!(turns(l, (l + 1) % (L + 1)), L - 1);
            assert_eq!(turns(l, l), L);
        }
    }
}
