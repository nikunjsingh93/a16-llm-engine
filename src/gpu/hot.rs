//! The experts used most, on the card as well: while a reply is written, most of the card's memory for long passes is idle.
//! There they spare the processor, whose memory is what limits writing, a good part of the work.
use super::cache::{Cache, parts};
use super::cuda::{Cu, Event};
use crate::load::{L, NE};

/// `lim`: the rows a pass may have before it needs this memory itself, or (`chat`) the chat; `of`: whose it is.
struct Slot { at: u64, big: bool, chat: bool, lim: usize, of: usize, ready: bool }
pub struct Hot {
    cu: &'static Cu,
    slots: Vec<Slot>,
    /// each expert's slot, + 1
    on: Vec<u32>,
    /// the slots being filled, and what tells that they are
    going: Vec<usize>, ev: Event,
    /// the least `lim` of the chat's slots that are in use
    low: usize,
    /// small passes since the last look, and whether slots are free for which there are experts
    turn: u32, free: bool,
    pub asked: u64, pub had: u64,
}
/// Memory of the card that is free while passes are short: rows of `row` bytes, or (0) all of it unless one has 64 tokens.
/// `chat`: a row for each of the chat's positions instead.
pub struct Part { pub at: u64, pub bytes: usize, pub row: usize, pub chat: bool }
/// the tokens a pass, or a chat, may have without touching any of it
const ROWS: usize = 128;
/// passes between two looks at what is worth keeping, and the most experts changed at a time
const EVERY: u32 = 12;
const MOST: usize = 48;

fn big(l: usize) -> bool { !(3..=32).contains(&l) }
fn size(b: bool) -> usize { parts(if b { 0 } else { 3 }).iter().sum() }
impl Hot {
    pub fn new(cu: &'static Cu, v: &[Part]) -> Hot {
        let mut slots: Vec<Slot> = vec![];
        for p in v {
            let mut o = (p.row * if p.chat { 8 * ROWS } else { ROWS }).next_multiple_of(256);
            loop {
                // (a quarter of the layers have the larger ones)
                let b = slots.len() % 4 == 3;
                if o + size(b) > p.bytes { break; }
                slots.push(Slot { at: p.at + o as u64, big: b, chat: p.chat, lim: if p.row > 0 { o / p.row } else { 63 }, of: usize::MAX, ready: false });
                o += size(b);
            }
        }
        Hot { cu, slots, on: vec![0; L * NE], going: vec![], ev: cu.event(), low: usize::MAX, turn: 0, free: true, asked: 0, had: 0 }
    }
    pub fn len(&self) -> usize { self.slots.len() }
    /// Where expert x (of all layers') is on the card, if it is.
    pub fn at(&mut self, x: usize) -> Option<u64> {
        if x >= L * NE { return None; }
        self.asked += 1;
        let s = self.on[x];
        if s == 0 || !self.slots[s as usize - 1].ready { return None; }
        self.had += 1;
        Some(self.slots[s as usize - 1].at)
    }
    fn landed(&mut self, c: &mut Cache) {
        for i in self.going.drain(..) {
            let s = &mut self.slots[i];
            s.ready = true;
            c.hold(s.of, false);
            c.on_card(s.of, true);
        }
    }
    /// A pass of n tokens is next, after which the chat has `end`: gives back the memory they need.
    pub fn leave(&mut self, c: &mut Cache, n: usize, end: usize) {
        let (n, end) = (if n > 4 { n.next_multiple_of(ROWS) } else { 0 }, end + 64);
        if n == 0 && end <= self.low { return; }
        let gone = |s: &Slot| s.of != usize::MAX && s.lim < if s.chat { end } else { n };
        if !self.slots.iter().any(gone) { return; }
        self.cu.sync_beside();
        self.landed(c);
        for s in &mut self.slots { if gone(s) { self.on[s.of] = 0; c.on_card(s.of, false); (s.of, s.ready) = (usize::MAX, false); } }
        self.lowest();
        self.free = true;
    }
    fn lowest(&mut self) { self.low = self.slots.iter().filter(|s| s.chat && s.of != usize::MAX).map(|s| s.lim).min().unwrap_or(usize::MAX); }
    /// Before a short pass: every now and then has those used most copied here, beside the kernels.
    pub fn look(&mut self, c: &mut Cache, end: usize) {
        if !self.going.is_empty() {
            if !self.cu.done(self.ev) { return; }
            self.landed(c);
        }
        self.turn += 1;
        if !self.free && self.turn < EVERY { return; }
        self.turn = 0;
        self.free = false;
        let mut v = vec![];
        for b in [false, true] {
            // the slots, those worth least first, and the experts, those worth most first
            let mut s: Vec<(f64, usize)> = self.slots.iter().enumerate().filter(|s| s.1.big == b && !(s.1.chat && s.1.lim < end + 512)).map(|(i, s)| (if s.of == usize::MAX { -1.0 } else { c.worth(s.of) }, i)).collect();
            s.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut x: Vec<(f64, usize)> = (0..L * NE).filter(|&x| big(x / NE) == b && self.on[x] == 0 && !c.here(x).is_null()).map(|x| (c.worth(x), x)).collect();
            x.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for (k, ((was, i), (w, x))) in s.into_iter().zip(x).enumerate() {
                if w <= 0.0 || w < 1.25 * was { break; }
                if k == MOST { self.free |= was < 0.0; break; }
                let s = &mut self.slots[i];
                if s.of != usize::MAX { self.on[s.of] = 0; c.on_card(s.of, false); }
                (s.of, s.ready) = (x, false);
                self.on[x] = i as u32 + 1;
                c.hold(x, true);
                v.push((s.at, c.here(x) as *const u8, size(b)));
                self.going.push(i);
            }
        }
        self.lowest();
        if !v.is_empty() { self.cu.bring(None, &v, self.ev); }
    }
}
