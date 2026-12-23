//! Threads that run one function together (SPMD). Inside it they meet at spinning barriers, so a forward pass starts
//! its threads once, not once per matrix.
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::*};

/// Cores in the order threads take them: one owner of each cluster's matrix unit first, then the clusters in turn.
#[cfg(target_arch = "aarch64")]
const CORES: [usize; 18] = [6, 12, 0, 7, 13, 1, 8, 14, 2, 9, 15, 3, 10, 16, 4, 11, 17, 5];
#[cfg(target_arch = "aarch64")]
fn cores() -> &'static [usize] { &CORES }
/// The cores, then each one's second thread, as Linux numbers them.
#[cfg(target_arch = "x86_64")]
fn cores() -> &'static [usize] {
    static C: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        // (the first thread of its core is the first in the list of those that share it)
        let first = |i: usize| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list")).ok()
            .and_then(|s| s.trim().split(['-', ',']).next()?.parse::<usize>().ok()).unwrap_or(i);
        let (a, b): (Vec<usize>, Vec<usize>) = (0..n).partition(|&i| first(i) == i);
        FIRST.store(a.len(), Relaxed);
        [a, b].concat()
    })
}
#[cfg(target_arch = "x86_64")]
static FIRST: AtomicUsize = AtomicUsize::new(0);
/// Keeps this thread on the core at place i.
#[allow(dead_code)]
pub fn here(i: usize) { crate::sys::pin(cores()[i]) }
/// The most threads there are.
pub fn all() -> usize { cores().len() }
/// How many read and how many write unless told otherwise: on x86 one a core.
#[cfg(target_arch = "aarch64")]
pub fn usual() -> (usize, usize) { (all(), 12) }
#[cfg(target_arch = "x86_64")]
pub fn usual() -> (usize, usize) { let n = (cores().len(), FIRST.load(Relaxed)).1; (n, n) }
/// The cores' second threads, as a mask (all threads if there are none).
#[cfg(target_arch = "x86_64")]
pub fn second() -> u64 {
    let c = cores();
    let b = &c[FIRST.load(Relaxed)..];
    (if b.is_empty() { c } else { b }).iter().filter(|&&i| i < 64).fold(0, |m, i| m | 1 << i)
}
#[repr(align(128))]
struct Pad<T>(T);
struct Sh {
    /// a counter for each thread: only those a job needs are woken
    job: Vec<Pad<AtomicUsize>>,
    f: Pad<Cell<Option<(*const (dyn Fn(&Th) + Sync), usize)>>>,
    arrived: Pad<AtomicUsize>,
    epoch: Pad<AtomicUsize>,
    next: Pad<AtomicUsize>,
    done: Pad<AtomicUsize>,
}
unsafe impl Sync for Sh {}
unsafe impl Send for Sh {}
pub struct Pool { s: Arc<Sh>, th: Vec<std::thread::Thread>, pub n: usize }
pub struct Th<'a> { pub id: usize, pub nt: usize, pub sme: bool, s: &'a Sh, ep: Cell<usize> }

impl Th<'_> {
    pub fn barrier(&self) {
        let e = self.ep.get();
        self.ep.set(e.wrapping_add(1));
        if self.nt == 1 { self.s.next.0.store(0, Relaxed); return; }
        if self.s.arrived.0.fetch_add(1, AcqRel) + 1 == self.nt {
            self.s.arrived.0.store(0, Relaxed);
            self.s.next.0.store(0, Relaxed);
            self.s.epoch.0.store(e.wrapping_add(1), Release);
        } else {
            while self.s.epoch.0.load(Acquire) == e { std::hint::spin_loop(); }
        }
    }
    /// Items 0..n, each to whichever thread is free, then a barrier.
    #[inline]
    pub fn each(&self, n: usize, mut f: impl FnMut(usize)) {
        if n > 0 { loop { let i = self.s.next.0.fetch_add(1, Relaxed); if i >= n { break; } f(i); } }
        self.barrier();
    }
    /// One thread runs it, then a barrier.
    pub fn one(&self, f: impl FnOnce()) { if self.id == 0 { f(); } self.barrier(); }
}
impl Pool {
    pub fn new(n: usize) -> Pool { Pool::at(n, 0) }
    /// The same on the cores from place `first` on.
    pub fn at(n: usize, first: usize) -> Pool {
        let s = Arc::new(Sh { job: (0..n).map(|_| Pad(AtomicUsize::new(0))).collect(), f: Pad(Cell::new(None)), arrived: Pad(AtomicUsize::new(0)), epoch: Pad(AtomicUsize::new(0)), next: Pad(AtomicUsize::new(0)), done: Pad(AtomicUsize::new(0)) });
        crate::sys::pin(cores()[first]);
        let th = (1..n).map(|id| {
            let s = s.clone();
            std::thread::Builder::new().stack_size(8 << 20).spawn(move || {
                crate::sys::pin(cores()[first + id]);
                let mut seen = 0;
                loop {
                    let t = std::time::Instant::now();
                    let mut k = 0u32;
                    while s.job[id].0.load(Acquire) == seen {
                        std::hint::spin_loop();
                        k += 1;
                        if k % 1024 == 0 && t.elapsed().as_millis() > 5 { std::thread::park_timeout(std::time::Duration::from_millis(100)); }
                    }
                    seen += 1;
                    let (f, nt) = s.f.0.get().unwrap();
                    let t = Th { id, nt, sme: id < 3, s: &s, ep: Cell::new(s.epoch.0.load(Acquire)) };
                    unsafe { (*f)(&t) };
                    s.done.0.fetch_add(1, Release);
                }
            }).unwrap().thread().clone()
        }).collect();
        Pool { s, th, n }
    }
    pub fn run(&self, nt: usize, f: &(dyn Fn(&Th) + Sync)) {
        let nt = nt.clamp(1, self.n);
        self.s.next.0.store(0, Relaxed);
        self.s.arrived.0.store(0, Relaxed);
        self.s.done.0.store(0, Relaxed);
        let ep = self.s.epoch.0.load(Acquire);
        self.s.f.0.set(Some((unsafe { std::mem::transmute::<*const (dyn Fn(&Th) + Sync + '_), *const (dyn Fn(&Th) + Sync + 'static)>(f) }, nt)));
        for i in 1..nt { self.s.job[i].0.fetch_add(1, Release); self.th[i - 1].unpark(); }
        f(&Th { id: 0, nt, sme: true, s: &self.s, ep: Cell::new(ep) });
        while self.s.done.0.load(Acquire) != nt - 1 { std::hint::spin_loop(); }
    }
}
