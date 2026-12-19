//! Vulkan, opened when the program starts: without such a chip, or without its driver, nothing here is needed.
//!
//! The weights and a pass's vectors lie in memory of the driver's that the processor reads as its own. (Memory of the
//! program's could be shared too, but then the system looks through all its pages for each job: 6 ms for 8 GB.)
use crate::kern::{Kq, W8, segs};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}
/// a handle of Vulkan's (a pointer or a number, 64 bits either way)
type H = *mut c_void;
type N = *const c_void;
macro_rules! api { ($($f:ident = $n:literal ($($t:ty),*) $(-> $r:ty)?;)*) => {
    struct Api { $($f: unsafe extern "C" fn($($t),*) $(-> $r)?),* }
    impl Api { fn open() -> Option<Api> { unsafe {
        let l = dlopen(c"libvulkan.so.1".as_ptr(), 2);
        if l.is_null() { return None; }
        Some(Api { $($f: { let p = dlsym(l, $n.as_ptr()); if p.is_null() { return None; } std::mem::transmute::<H, unsafe extern "C" fn($($t),*) $(-> $r)?>(p) }),* })
    } } }
} }
api! {
    instance = c"vkCreateInstance" (*const Inst, N, *mut H) -> c_int;
    devices = c"vkEnumeratePhysicalDevices" (H, *mut u32, *mut H) -> c_int;
    props = c"vkGetPhysicalDeviceProperties2" (H, *mut Big);
    feats = c"vkGetPhysicalDeviceFeatures2" (H, *mut Big);
    memory = c"vkGetPhysicalDeviceMemoryProperties" (H, *mut [u32; 130]);
    queues = c"vkGetPhysicalDeviceQueueFamilyProperties" (H, *mut u32, *mut [u32; 6]);
    device = c"vkCreateDevice" (H, *const DevInfo, N, *mut H) -> c_int;
    queue = c"vkGetDeviceQueue" (H, u32, u32, *mut H);
    buffer = c"vkCreateBuffer" (H, *const BufInfo, N, *mut H) -> c_int;
    needs = c"vkGetBufferMemoryRequirements" (H, H, *mut [u64; 3]);
    alloc = c"vkAllocateMemory" (H, *const MemInfo, N, *mut H) -> c_int;
    bind = c"vkBindBufferMemory" (H, H, H, u64) -> c_int;
    map = c"vkMapMemory" (H, H, u64, u64, u32, *mut H) -> c_int;
    address = c"vkGetBufferDeviceAddress" (H, *const Link) -> u64;
    layout = c"vkCreatePipelineLayout" (H, *const LayInfo, N, *mut H) -> c_int;
    module = c"vkCreateShaderModule" (H, *const ModInfo, N, *mut H) -> c_int;
    pipeline = c"vkCreateComputePipelines" (H, H, u32, *const PipInfo, N, *mut H) -> c_int;
    pool = c"vkCreateCommandPool" (H, *const PoolInfo, N, *mut H) -> c_int;
    commands = c"vkAllocateCommandBuffers" (H, *const CmdInfo, *mut H) -> c_int;
    fence = c"vkCreateFence" (H, *const Plain, N, *mut H) -> c_int;
    wait = c"vkWaitForFences" (H, u32, *const H, u32, u64) -> c_int;
    reset = c"vkResetFences" (H, u32, *const H) -> c_int;
    begin = c"vkBeginCommandBuffer" (H, *const Begin) -> c_int;
    end = c"vkEndCommandBuffer" (H) -> c_int;
    program = c"vkCmdBindPipeline" (H, u32, H);
    push = c"vkCmdPushConstants" (H, H, u32, u32, u32, N);
    dispatch = c"vkCmdDispatch" (H, u32, u32, u32);
    barrier = c"vkCmdPipelineBarrier" (H, u32, u32, u32, u32, *const Barrier, u32, N, u32, N);
    fill = c"vkCmdFillBuffer" (H, H, u64, u64, u32);
    submit = c"vkQueueSubmit" (H, u32, *const Submit, H) -> c_int;
}
#[repr(C)] struct Plain { s: u32, next: N, flags: u32 }
#[repr(C)] struct Link { s: u32, next: N, h: H }
#[repr(C)] struct App { s: u32, next: N, name: N, v: u32, engine: N, ev: u32, api: u32 }
#[repr(C)] struct Inst { s: u32, next: N, flags: u32, app: *const App, nl: u32, l: N, ne: u32, e: N }
/// a header and room for what the driver tells
#[repr(C)] struct Big { s: u32, next: *mut Big, b: [u32; 300] }
#[repr(C)] struct QInfo { s: u32, next: N, flags: u32, family: u32, n: u32, pri: *const f32 }
#[repr(C)] struct DevInfo { s: u32, next: *mut Big, flags: u32, nq: u32, q: *const QInfo, nl: u32, l: N, ne: u32, e: N, f: N }
#[repr(C)] struct BufInfo { s: u32, next: N, flags: u32, size: u64, usage: u32, sharing: u32, nf: u32, f: N }
#[repr(C)] struct MemFlags { s: u32, next: N, flags: u32, mask: u32 }
#[repr(C)] struct MemInfo { s: u32, next: *const MemFlags, size: u64, ty: u32 }
#[repr(C)] struct Range { stage: u32, at: u32, size: u32 }
#[repr(C)] struct LayInfo { s: u32, next: N, flags: u32, ns: u32, sets: N, nr: u32, r: *const Range }
#[repr(C)] struct ModInfo { s: u32, next: N, flags: u32, size: usize, code: *const u32 }
#[repr(C)] struct Stage { s: u32, next: N, flags: u32, stage: u32, module: H, name: *const c_char, spec: N }
#[repr(C)] struct PipInfo { s: u32, next: N, flags: u32, stage: Stage, layout: H, base: H, bi: i32 }
#[repr(C)] struct PoolInfo { s: u32, next: N, flags: u32, family: u32 }
#[repr(C)] struct CmdInfo { s: u32, next: N, pool: H, level: u32, n: u32 }
#[repr(C)] struct Begin { s: u32, next: N, flags: u32, inherit: N }
#[repr(C)] struct Barrier { s: u32, next: N, src: u32, dst: u32 }
#[repr(C)] struct Submit { s: u32, next: N, nw: u32, w: N, ws: N, nc: u32, c: *const H, ns: u32, sg: N }

#[track_caller]
fn ok(r: c_int) { assert!(r == 0, "the graphics chip failed: Vulkan error {r}"); }

/// What a program needs to know (the push constants of share.comp).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Args { pub w: u64, pub rs: u64, pub x: u64, pub s: u64, pub x2: u64, pub s2: u64, pub y: u64, pub xn: u64, pub cols: u32, pub n: u32, pub ya: u32, pub yb: u32, pub two: u32 }
/// The same for expert.comp and act.comp.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExArgs { pub w: u64, pub rs: u64, pub x: u64, pub s: u64, pub b: u64, pub x2: u64, pub s2: u64, pub b2: u64, pub y: u64, pub list: u64, pub tiles: u64, pub cols: u32, pub rows: u32, pub stride: u32, pub two: u32, pub first: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ActArgs { pub y: u64, pub x: u64, pub s: u64, pub b: u64, pub x2: u64, pub s2: u64, pub b2: u64, pub top: f32, pub nought: u32 }
#[derive(Clone, Copy)]
pub enum Prog { Mul, Up, Act, Gu4, Gu5, Gu6, Dn4, Dn5, Dn6 }
/// The program for experts of so many bits: their gates and ups, or their downs.
pub fn expert(bits: usize, down: bool) -> Prog {
    use Prog::*;
    match (bits, down) { (4, false) => Gu4, (5, false) => Gu5, (_, false) => Gu6, (4, _) => Dn4, (5, _) => Dn5, _ => Dn6 }
}
const PROGS: [&[u8]; 9] = [
    include_bytes!("mul.spv"), include_bytes!("up.spv"), include_bytes!("act.spv"),
    include_bytes!("gu4.spv"), include_bytes!("gu5.spv"), include_bytes!("gu6.spv"),
    include_bytes!("dn4.spv"), include_bytes!("dn5.spv"), include_bytes!("dn6.spv"),
];
/// A job being written.
pub struct Cmd<'a> { v: &'a Vk, c: H }
impl Cmd<'_> {
    pub fn run<T: Copy>(&self, p: Prog, x: usize, y: usize, args: &T) { unsafe {
        const { assert!(size_of::<T>() <= PUSH) };
        let a = &self.v.a;
        (a.program)(self.c, 1, self.v.pip[p as usize]);
        (a.push)(self.c, self.v.lay, 32, 0, size_of::<T>() as u32, args as *const T as N);
        (a.dispatch)(self.c, x as u32, y as u32, 1);
    } }
    /// What follows reads what was written before.
    pub fn then(&self) { unsafe {
        (self.v.a.barrier)(self.c, 0x800, 0x800, 0, 1, &Barrier { s: 46, next: null(), src: 0x40, dst: 0x20 | 0x40 }, 0, null(), 0, null());
    } }
}
/// the most bytes of arguments
const PUSH: usize = 112;
/// jobs that may be under way
const SLOTS: usize = 8;
/// what the dense matrices and a pass's vectors may need, kept free of experts
const DENSE: usize = 3 << 30;
/// memory taken from the driver at once
const SLAB: usize = 256 << 20;
struct Slab { p: usize, at: u64, n: usize, used: usize }
/// One kind of product: the part of its rows the chip gets, learned from how long both take.
struct Site { part: f32, seen: usize }
/// The job under way: when it began, what both got, when it was seen done
#[derive(Clone, Copy)]
pub struct Turn { key: (usize, usize, usize), t: Instant, slot: usize, seq: u32, mine: usize, all: usize, done: Option<f32> }
struct State { next: usize, seq: u32, site: HashMap<(usize, usize, usize), Site>, turn: Option<Turn> }
pub struct Vk {
    a: Api, dev: H, q: H, lay: H, ty: u32, pip: Vec<H>, cmd: [H; SLOTS], fence: [H; SLOTS], marks: H,
    /// a word for each slot, to which the chip writes the job's number when it is done
    mark: *const AtomicU32,
    slabs: Mutex<Vec<Slab>>, st: Mutex<State>,
    /// the chip's part of the present product (its first parts)
    cut: AtomicUsize,
    pub name: String,
    /// the most memory to take from the driver
    most: usize,
}
unsafe impl Send for Vk {}
unsafe impl Sync for Vk {}
static VK: OnceLock<Option<Vk>> = OnceLock::new();
/// The chip, if this machine has one, no NVIDIA card does the work, and nobody turned it off.
pub fn vk() -> Option<&'static Vk> {
    VK.get_or_init(|| if crate::arg("card").is_some_and(|a| a == "off") || crate::gpu::cuda::cu().is_some() { None } else { Vk::open() }).as_ref()
}
impl Vk {
    fn open() -> Option<Vk> { unsafe {
        let a = Api::open()?;
        let app = App { s: 0, next: null(), name: null(), v: 0, engine: null(), ev: 0, api: 1 << 22 | 3 << 12 };
        let mut inst = null_mut();
        if (a.instance)(&Inst { s: 1, next: null(), flags: 0, app: &app, nl: 0, l: null(), ne: 0, e: null() }, null(), &mut inst) != 0 { return None; }
        let (mut n, mut ds) = (8, [null_mut(); 8]);
        (a.devices)(inst, &mut n, ds.as_mut_ptr());
        let big = |s| Big { s, next: null_mut(), b: [0; 300] };
        let mut found = None;
        for &d in &ds[..n as usize] {
            // the chip's data; how well it adds up products of packed int8
            let (mut p, mut dot) = (big(1000059001), big(1000280001));
            p.next = &mut dot;
            (a.props)(d, &mut p);
            // (api, driver, vendor, device, type, name)
            if p.b[0] >= 1 << 22 | 3 << 12 && p.b[2] == 0x1002 && p.b[4] == 1 && dot.b[4] == 1 {
                found = Some((d, CStr::from_ptr(p.b.as_ptr().add(5) as *const c_char).to_string_lossy().into_owned()));
                break;
            }
        }
        let (pd, name) = found?;
        // addresses in programs, and those products
        let (mut f, mut f1, mut f2) = (big(1000059000), big(1000257000), big(1000280000));
        f1.next = &mut f2;
        f.next = &mut f1;
        (a.feats)(pd, &mut f);
        if f1.b[0] == 0 || f2.b[0] == 0 { return None; }
        f1.b = [0; 300];
        f1.b[0] = 1;
        // memory both see, and the processor caches
        let mut m = [0u32; 130];
        (a.memory)(pd, &mut m);
        let ty = (0..m[0] as usize).find(|&i| m[1 + 2 * i] & 14 == 14)? as u32;
        let (mut n, mut qs) = (8, [[0u32; 6]; 8]);
        (a.queues)(pd, &mut n, qs.as_mut_ptr());
        // a queue for computing only, which the screen does not use
        let fam = (0..n as usize).find(|&i| qs[i][0] & 3 == 2).or((0..n as usize).find(|&i| qs[i][0] & 2 == 2))? as u32;
        let pri = 1f32;
        let qi = QInfo { s: 2, next: null(), flags: 0, family: fam, n: 1, pri: &pri };
        let (mut dev, mut q) = (null_mut(), null_mut());
        if (a.device)(pd, &DevInfo { s: 3, next: &mut f1, flags: 0, nq: 1, q: &qi, nl: 0, l: null(), ne: 0, e: null(), f: null() }, null(), &mut dev) != 0 { return None; }
        (a.queue)(dev, fam, 0, &mut q);
        let mut lay = null_mut();
        let r = Range { stage: 32, at: 0, size: PUSH as u32 };
        ok((a.layout)(dev, &LayInfo { s: 30, next: null(), flags: 0, ns: 0, sets: null(), nr: 1, r: &r }, null(), &mut lay));
        let pip = PROGS.iter().map(|b| {
            let code: Vec<u32> = b.as_chunks().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
            let (mut module, mut p) = (null_mut(), null_mut());
            ok((a.module)(dev, &ModInfo { s: 16, next: null(), flags: 0, size: b.len(), code: code.as_ptr() }, null(), &mut module));
            let stage = Stage { s: 18, next: null(), flags: 0, stage: 32, module, name: c"main".as_ptr(), spec: null() };
            ok((a.pipeline)(dev, null_mut(), 1, &PipInfo { s: 29, next: null(), flags: 0, stage, layout: lay, base: null_mut(), bi: -1 }, null(), &mut p));
            p
        }).collect();
        let mut pool = null_mut();
        ok((a.pool)(dev, &PoolInfo { s: 39, next: null(), flags: 2, family: fam }, null(), &mut pool));
        let mut cmd = [null_mut(); SLOTS];
        ok((a.commands)(dev, &CmdInfo { s: 40, next: null(), pool, level: 0, n: SLOTS as u32 }, cmd.as_mut_ptr()));
        // (made as if their jobs were done)
        let fence = std::array::from_fn(|_| { let mut f = null_mut(); ok((a.fence)(dev, &Plain { s: 8, next: null(), flags: 1 }, null(), &mut f)); f });
        let st = Mutex::new(State { next: 0, seq: 0, site: HashMap::new(), turn: None });
        let mut v = Vk { a, dev, q, lay, ty, pip, cmd, fence, marks: null_mut(), mark: null(), slabs: Mutex::default(), st, cut: AtomicUsize::new(0), name, most: most() };
        // (without room for the dense part it is of no use)
        if v.most < DENSE { return None; }
        let (b, p, _) = v.take(65536)?;
        (v.marks, v.mark) = (b, p as *const AtomicU32);
        Some(v)
    } }
    /// A buffer of the driver's memory, where it is here, and its address for the chip.
    fn take(&self, n: usize) -> Option<(H, *mut u8, u64)> { unsafe {
        let (mut b, mut m, mut p, mut r) = (null_mut(), null_mut(), null_mut(), [0u64; 3]);
        ok((self.a.buffer)(self.dev, &BufInfo { s: 12, next: null(), flags: 0, size: n as u64, usage: 0x20022, sharing: 0, nf: 0, f: null() }, null(), &mut b));
        (self.a.needs)(self.dev, b, &mut r);
        let f = MemFlags { s: 1000060000, next: null(), flags: 2, mask: 0 };
        if (self.a.alloc)(self.dev, &MemInfo { s: 5, next: &f, size: r[0], ty: self.ty }, null(), &mut m) != 0 { return None; }
        ok((self.a.bind)(self.dev, b, m, 0));
        ok((self.a.map)(self.dev, m, 0, u64::MAX, 0, &mut p));
        std::ptr::write_bytes(p as *mut u8, 0, n);
        Some((b, p as *mut u8, (self.a.address)(self.dev, &Link { s: 1000244001, next: null(), h: b })))
    } }
    /// Zeroed, 64 KiB aligned memory for both, which lives as long as the program.
    pub fn alloc<T>(&self, n: usize) -> *mut T {
        let n = (n * size_of::<T>()).next_multiple_of(65536).max(65536);
        let mut s = self.slabs.lock().unwrap();
        let i = s.iter().position(|s| s.n - s.used >= n).unwrap_or_else(|| {
            let z = n.max(SLAB);
            assert!(s.iter().map(|s| s.n).sum::<usize>() + z <= self.most, "the graphics chip may not have more memory");
            let (_, p, at) = self.take(z).expect("no memory for the graphics chip");
            s.push(Slab { p: p as usize, at, n: z, used: 0 });
            s.len() - 1
        });
        let s = &mut s[i];
        s.used += n;
        (s.p + s.used - n) as *mut T
    }
    /// Where the chip finds `alloc`'s memory.
    #[track_caller]
    pub fn at<T>(&self, p: *const T) -> u64 {
        if p.is_null() { return 0; }
        let (p, s) = (p as usize, self.slabs.lock().unwrap());
        let s = s.iter().find(|s| p >= s.p && p < s.p + s.n).expect("not the graphics chip's memory");
        s.at + (p - s.p) as u64
    }
    /// Whether the chip sees this.
    pub fn has<T>(&self, p: *const T) -> bool { self.slabs.lock().unwrap().iter().any(|s| (s.p..s.p + s.n).contains(&(p as usize))) }
    /// The thread that hands jobs over asks first: how many of a product's `all` parts does the chip do, a multiple of `step`? `key` tells products apart. The others read it with `cut`, after a barrier.
    pub fn split(&self, key: (usize, usize, usize), all: usize, step: usize) -> usize {
        let mut st = self.st.lock().unwrap();
        let p = st.site.entry(key).or_insert(Site { part: 0.6, seen: 0 }).part;
        let mine = ((all as f32 * p / step as f32).round() as usize * step).min(all);
        self.cut.store(mine, Relaxed);
        st.turn = Some(Turn { key, t: Instant::now(), slot: 0, seq: 0, mine, all, done: None });
        mine
    }
    pub fn cut(&self) -> usize { self.cut.load(Relaxed) }
    /// After `split`: what the chip gets after all, and how many pieces of work that is.
    pub fn take_up(&self, mine: usize, pieces: usize) {
        if let Some(t) = &mut self.st.lock().unwrap().turn { t.mine = mine; }
        self.cut.store(pieces, Relaxed);
    }
    /// Hands over a job: groups 0..x by 0..y of one program.
    pub fn go(&self, p: Prog, x: usize, y: usize, args: &Args) { if x > 0 { self.job(|c| c.run(p, x, y, args)); } }
    /// Hands over a job of several programs.
    pub fn job(&self, f: impl FnOnce(&Cmd)) { unsafe {
        let (a, mut st) = (&self.a, self.st.lock().unwrap());
        let i = st.next;
        st.next = (i + 1) % SLOTS;
        st.seq = st.seq.wrapping_add(1).max(1);
        let (c, fe) = (self.cmd[i], &self.fence[i]);
        ok((a.wait)(self.dev, 1, fe, 1, u64::MAX));
        ok((a.reset)(self.dev, 1, fe));
        ok((a.begin)(c, &Begin { s: 42, next: null(), flags: 1, inherit: null() }));
        f(&Cmd { v: self, c });
        // its results go to memory, then the mark
        (a.barrier)(c, 0x800, 0x1000 | 0x4000, 0, 1, &Barrier { s: 46, next: null(), src: 0x40, dst: 0x1000 | 0x2000 }, 0, null(), 0, null());
        (a.fill)(c, self.marks, i as u64 * 64, 64, st.seq);
        (a.barrier)(c, 0x1000, 0x4000, 0, 1, &Barrier { s: 46, next: null(), src: 0x1000, dst: 0x2000 }, 0, null(), 0, null());
        ok((a.end)(c));
        ok((a.submit)(self.q, 1, &Submit { s: 4, next: null(), nw: 0, w: null(), ws: null(), nc: 1, c: &c, ns: 0, sg: null() }, *fe));
        let seq = st.seq;
        if let Some(t) = &mut st.turn { (t.slot, t.seq) = (i, seq); }
    } }
    fn done(&self, t: &Turn) -> bool { t.seq == 0 || unsafe { (*self.mark.add(t.slot * 16)).load(Acquire) == t.seq } }
    /// While the thread that handed it over works on: notes when the job is done.
    #[inline]
    pub fn look(&self) {
        let mut st = self.st.lock().unwrap();
        if let Some(t) = &mut st.turn && t.done.is_none() && self.done(t) { t.done = Some(t.t.elapsed().as_secs_f32()); }
    }
    /// After the processor's part: waits for the chip's, and learns from how long both took.
    pub fn join(&self) {
        let mut st = self.st.lock().unwrap();
        let Some(mut t) = st.turn.take() else { return };
        let cpu = t.t.elapsed().as_secs_f32();
        while !self.done(&t) { std::hint::spin_loop(); }
        let gpu = *t.done.get_or_insert_with(|| t.t.elapsed().as_secs_f32());
        let s = st.site.get_mut(&t.key).unwrap();
        s.seen += 1;
        // the speeds say where both would end together; a first job includes what is done only once
        if s.seen > 1 && t.mine > 0 && t.mine < t.all {
            let (g, c) = (t.mine as f32 / gpu, (t.all - t.mine) as f32 / cpu);
            let k = if s.seen < 8 { 0.5 } else { 0.1 };
            s.part = (s.part + k * (g / (g + c) - s.part)).clamp(0.05, 0.95);
        }
    }
    /// The parts of each kind of product the chip has come to do.
    pub fn tell(&self) {
        let st = self.st.lock().unwrap();
        let mut v: Vec<_> = st.site.iter().map(|(k, s)| format!("{}x{}x{} {:.2}", k.0, k.1, k.2, s.part)).collect();
        v.sort();
        let has: usize = self.slabs.lock().unwrap().iter().map(|s| s.n).sum();
        println!("  the graphics chip: {:.1} of {:.1} GB; its parts: {}", has as f64 / 1e9, self.most as f64 / 1e9, v.join(", "));
    }
}
/// Where a matrix's scales lie for the chip: behind its weights.
pub fn scales(w: &W8) -> *mut f32 { w.p.wrapping_add(w.padded() * w.cols) as *mut f32 }
/// While this is set, weights go to memory of the program's: the experts' file is being made of them, and they are freed.
static ASIDE: AtomicBool = AtomicBool::new(false);
pub fn aside(on: bool) { ASIDE.store(on, Relaxed); }
/// Memory for a matrix, with room for its scales too.
pub fn weights(rows: usize, cols: usize) -> Option<*mut i8> { if ASIDE.load(Relaxed) { return None; } Some(vk()?.alloc(rows * cols + rows * segs(cols) * 4)) }
/// Memory for a layer's experts, with room for their scales, while the system lets the chip have so much. The others stay
/// in memory of the program's.
pub fn experts(bytes: usize, scales: usize) -> Option<*mut u8> {
    let n = bytes + scales * 4;
    if ASIDE.load(Relaxed) || !fits(&[n]) { None } else { Some(vk()?.alloc(n)) }
}
/// Whether there is memory for pieces of a layer's experts of these sizes.
pub fn fits(n: &[usize]) -> bool {
    let Some(v) = vk() else { return false };
    let has: usize = v.slabs.lock().unwrap().iter().map(|s| s.n).sum();
    has + n.iter().map(|&n| n.max(SLAB)).sum::<usize>() + DENSE <= v.most
}
/// How much driver's memory the engine may take. Past the kernel's limit (often half of all memory, whatever size the chip
/// claims) it moves that memory to the disk and back, and the whole machine stands still.
fn most() -> usize {
    let num = |p: &str| std::fs::read_to_string(p).ok()?.trim().parse::<usize>().ok();
    let limit = num("/sys/module/ttm/parameters/pages_limit").map_or(0, |p| p * 4096);
    let cards = std::fs::read_dir("/sys/class/drm").into_iter().flatten().flatten().map(|e| e.path().join("device"));
    let size = cards.filter_map(|p| num(p.join("mem_info_gtt_total").to_str()?)).max().unwrap_or(0);
    (limit.min(size) as f64 * 0.8) as usize
}
/// Lays a layer's finished experts' scales where the chip reads them.
pub fn finish_experts(w: &Kq) {
    let n = w.rs.len() / (w.rows * segs(w.cols)) * w.stride;
    if vk().is_some_and(|v| v.has(w.p)) { unsafe { std::ptr::copy_nonoverlapping(w.rs.as_ptr(), w.p.add(n) as *mut f32, w.rs.len()) } }
}
/// Lays a finished matrix's scales where the chip reads them.
pub fn finish(w: &W8) { if vk().is_some() { unsafe { std::ptr::copy_nonoverlapping(w.rs.as_ptr(), scales(w), w.rs.len()) } } }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kern::*;
    /// Numbers like a model's: most are small, a few large.
    fn some(n: usize, seed: &mut u32) -> Vec<f32> {
        (0..n).map(|_| { *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); let x = (*seed >> 8) as f32 / 8388608.0 - 1.0; x * x * x }).collect()
    }
    fn compare(what: &str, a: &[f32], b: &[f32]) {
        let mut bad = a.iter().zip(b).enumerate().filter(|(_, (a, b))| a.to_bits() != b.to_bits());
        if let Some((i, (x, y))) = bad.next() { panic!("{what}: {} of {} differ, number {i} first: {x:e} for {y:e}", 1 + bad.count(), a.len()); }
    }
    /// n int8 vectors where the chip sees them
    struct Xs { q: *mut i8, s: *mut f32, b: *mut i32, q2: *mut i8, s2: *mut f32, cols: usize }
    impl Xs {
        fn new(v: &Vk, x: &[f32], n: usize, cols: usize) -> Xs {
            let (q, s, b, q2, s2): (*mut i8, *mut f32, *mut i32, *mut i8, *mut f32) = (v.alloc(n * cols), v.alloc(n * segs(cols)), v.alloc(n * cols / 16), v.alloc(n * cols), v.alloc(n * segs(cols)));
            for t in 0..n { unsafe {
                let (c, g, x) = (t * cols, t * segs(cols), x[t * cols..].as_ptr());
                quant(x, cols, q.add(c), s.add(g), Some(b.add(c / 16)));
                quant2(x, cols, q.add(c), s.add(g), q2.add(c), s2.add(g), None);
            } }
            Xs { q, s, b, q2, s2, cols }
        }
        fn pk(&self, t: usize, n: usize, two: bool) -> Pk { unsafe {
            let (c, g) = (t * self.cols, t * segs(self.cols));
            let mut v = Vx { q: self.q.add(c), s: self.s.add(g), b: self.b.add(c / 16), q2: null(), s2: null(), b2: null() };
            if two { (v.q2, v.s2, v.b2) = (self.q2.add(c), self.s2.add(g), self.b.add(c / 16)); }
            Pk { v, cols: self.cols, n }
        } }
    }
    /// The chip's results have the processor's bits.
    #[test]
    fn same_bits() {
        let Some(v) = vk() else { return eprintln!("no graphics chip to test") };
        let (n, mut seed) = (1000usize, 1u32);
        for (rows, cols) in [(256, 256), (192, 2048), (128, 4096), (64, 8192)] { for two in [false, true] {
            let w = W8::new(rows, cols);
            for r in 0..rows { unsafe { w.set_row(r, &some(cols, &mut seed)) } }
            finish(&w);
            let x = Xs::new(v, &some(n * cols, &mut seed), n, cols);
            let y: *mut f32 = v.alloc(n * rows);
            let a = Args { w: v.at(w.p), rs: v.at(scales(&w)), x: v.at(x.q), s: v.at(x.s), x2: v.at(x.q2), s2: v.at(x.s2), y: v.at(y), xn: 0, cols: cols as u32, n: n as u32, ya: 64, yb: rows as u32, two: two as u32 };
            v.split((rows, cols, n), 1, 1);
            v.go(Prog::Mul, rows / 64, n.div_ceil(64), &a);
            v.join();
            let mut z = vec![0f32; n * rows];
            for t in (0..n).step_by(32) { unsafe { mul(false, Pan { p: w.p, cols, rs: w.rs.as_ptr() }, 0, rows, x.pk(t, (n - t).min(32), two), z.as_mut_ptr().add(t * rows), rows) } }
            compare(&format!("{rows} x {cols}, two planes: {two}"), unsafe { std::slice::from_raw_parts(y, n * rows) }, &z);
        } }
        // experts: their first half, what is between, their second half
        const E: usize = 3;
        for bits in 4..7 {
            let mut kq = |rows: usize, cols: usize| {
                let w = Kq::new(bits, rows, cols, E);
                for e in 0..E { for p in 0..rows / 16 {
                    let q: Vec<u8> = some(16 * cols, &mut seed).iter().map(|x| (x.abs().sqrt() * (1 << bits) as f32) as u8).collect();
                    let (st, of) = (some(cols, &mut seed), some(cols, &mut seed));
                    let of = if bits == 6 { st.iter().map(|x| x * 32.0).collect() } else { of.iter().map(|x| x.abs() * 12.0).collect::<Vec<_>>() };
                    let st = if bits == 6 { st } else { st.iter().map(|x| x.abs()).collect() };
                    unsafe { w.set_panel(e, p * 16, &q, &st, &of) };
                } }
                finish_experts(&w);
                w
            };
            let (gu, dn) = (kq(1024, 2048), kq(2048, 512));
            let (nt, ns) = (40usize, 23usize);
            let x = Xs::new(v, &some(nt * 2048, &mut seed), nt, 2048);
            // slots: 8 of expert 2, 15 of expert 1
            let (list, tiles): (*mut u32, *mut [u32; 4]) = (v.alloc(ns), v.alloc(100));
            let pairs: Vec<usize> = (0..ns).map(|i| (i * 7 % nt) * 8 + i % 8).collect();
            let mut at = 0;
            for down in [2u32, 4] { for (e, a, k) in [(2, 0, 8), (1, 8, 8), (1, 16, 7)] { for r in 0..down { unsafe { *tiles.add(at) = [e, r, a, k]; } at += 1; } } }
            for (i, p) in pairs.iter().enumerate() { unsafe { *list.add(i) = *p as u32 } }
            let (g, y): (*mut f32, *mut f32) = (v.alloc(ns * 1024), v.alloc(nt * 8 * 2048));
            let q = Xs::new(v, &vec![0.0; ns * 512], ns, 512);
            let q2b: *mut i32 = v.alloc(ns * 32);
            let common = |w: &Kq| ExArgs { w: v.at(w.p), rs: v.at(w.p) + (w.stride * E) as u64, x: 0, s: 0, b: 0, x2: 0, s2: 0, b2: 0, y: 0, list: v.at(list), tiles: v.at(tiles), cols: w.cols as u32, rows: w.rows as u32, stride: (w.stride / 16) as u32, two: 0, first: 0 };
            v.split((bits, 0, 0), 1, 1);
            v.job(|c| {
                c.run(expert(bits, false), 6, 1, &ExArgs { x: v.at(x.q), s: v.at(x.s), b: v.at(x.b), y: v.at(g), ..common(&gu) });
                c.then();
                c.run(Prog::Act, ns, 1, &ActArgs { y: v.at(g), x: v.at(q.q), s: v.at(q.s), b: v.at(q.b), x2: v.at(q.q2), s2: v.at(q.s2), b2: v.at(q2b), top: 127.0, nought: 0 });
                c.then();
                c.run(expert(bits, true), 12, 1, &ExArgs { x: v.at(q.q), s: v.at(q.s), b: v.at(q.b), x2: v.at(q.q2), s2: v.at(q.s2), b2: v.at(q2b), y: v.at(y), two: 1, first: 6, ..common(&dn) });
            });
            v.join();
            for i in 0..ns { unsafe {
                let e = if i < 8 { 2 } else { 1 };
                let (mut h, mut z) = (vec![0f32; 1024], vec![0f32; 2048]);
                kq_vec(&gu, e, 0, 64, &[x.pk(pairs[i] / 8, 1, false).v], &[h.as_mut_ptr()]);
                compare(&format!("{bits} bits, first half, slot {i}"), std::slice::from_raw_parts(g.add(i * 1024), 1024), &h);
                silu_mul(h.as_mut_ptr(), h.as_ptr().add(512), 512);
                let (mut a, mut b, mut s) = ([[0i8; 512]; 2], [[0i32; 32]; 2], [0f32; 2]);
                quant(h.as_ptr(), 512, a[0].as_mut_ptr(), &mut s[0], Some(b[0].as_mut_ptr()));
                quant2(h.as_ptr(), 512, a[0].as_ptr(), &s[0], a[1].as_mut_ptr(), &mut s[1], Some(b[1].as_mut_ptr()));
                for (k, (q, qs, qb)) in [(q.q, q.s, q.b), (q.q2, q.s2, q2b)].into_iter().enumerate() {
                    assert_eq!(s[k].to_bits(), (*qs.add(i)).to_bits(), "{bits} bits, scale {k} of slot {i}");
                    assert!(a[k][..] == *std::slice::from_raw_parts(q.add(i * 512), 512), "{bits} bits, plane {k} of slot {i}");
                    assert!(b[k][..] == *std::slice::from_raw_parts(qb.add(i * 32), 32), "{bits} bits, sums {k} of slot {i}");
                }
                let vx = Vx { q: a[0].as_ptr(), s: &s[0], b: b[0].as_ptr(), q2: a[1].as_ptr(), s2: &s[1], b2: b[1].as_ptr() };
                kq_vec(&dn, e, 0, 128, &[vx], &[z.as_mut_ptr()]);
                compare(&format!("{bits} bits, second half, slot {i}"), std::slice::from_raw_parts(y.add(pairs[i] * 2048), 2048), &z);
            } }
        }
        // what is between the halves alone, for many vectors: a step of a scale too far shows in one of tens of thousands
        let ns = 20000usize;
        let g: *mut f32 = v.alloc(ns * 1024);
        unsafe { std::slice::from_raw_parts_mut(g, ns * 1024) }.copy_from_slice(&some(ns * 1024, &mut seed));
        let (q, qs, qb): (*mut i8, *mut f32, *mut i32) = (v.alloc(ns * 1024), v.alloc(ns * 2), v.alloc(ns * 64));
        v.split((0, 0, 0), 1, 1);
        unsafe { v.job(|c| c.run(Prog::Act, ns, 1, &ActArgs { y: v.at(g), x: v.at(q), s: v.at(qs), b: v.at(qb), x2: v.at(q.add(ns * 512)), s2: v.at(qs.add(ns)), b2: v.at(qb.add(ns * 32)), top: 127.0, nought: 0 })) };
        v.join();
        for i in 0..ns { unsafe {
            let (h, mut a, mut s) = (g.add(i * 1024), [[0i8; 512]; 2], [0f32; 2]);
            silu_mul(h, h.add(512), 512);
            quant(h, 512, a[0].as_mut_ptr(), &mut s[0], None);
            quant2(h, 512, a[0].as_ptr(), &s[0], a[1].as_mut_ptr(), &mut s[1], None);
            for k in 0..2 {
                assert_eq!(s[k].to_bits(), (*qs.add(k * ns + i)).to_bits(), "scale {k} of vector {i}");
                assert!(a[k][..] == *std::slice::from_raw_parts(q.add((k * ns + i) * 512), 512), "plane {k} of vector {i}");
            }
        } }
        // the mixers' gates and the mean of the streams
        let w = W8::new(8192, 256);
        for r in 0..8192 { unsafe { w.set_row(r, &some(256, &mut seed)) } }
        finish(&w);
        let x = Xs::new(v, &some(n * 256, &mut seed), n, 256);
        let (y, xn): (*mut f32, *mut f32) = (v.alloc(n * 2048), v.alloc(n * 8192));
        unsafe { std::slice::from_raw_parts_mut(xn, n * 8192) }.copy_from_slice(&some(n * 8192, &mut seed));
        let a = Args { w: v.at(w.p), rs: v.at(scales(&w)), x: v.at(x.q), s: v.at(x.s), x2: v.at(x.q2), s2: v.at(x.s2), y: v.at(y), xn: v.at(xn), cols: 256, n: n as u32, ya: 0, yb: 0, two: 1 };
        v.split((8192, 256, n), 1, 1);
        v.go(Prog::Up, 128, n.div_ceil(64), &a);
        v.join();
        let (mut g, mut z) = (vec![0f32; 8192], vec![0f32; n * 2048]);
        for t in 0..n { unsafe {
            mul(false, Pan { p: w.p, cols: 256, rs: w.rs.as_ptr() }, 0, 8192, x.pk(t, 1, true), g.as_mut_ptr(), 8192);
            gate4(xn.add(t * 8192), 2048, g.as_ptr(), 2048, z.as_mut_ptr().add(t * 2048), 2048);
        } }
        compare("gates", unsafe { std::slice::from_raw_parts(y, n * 2048) }, &z);
    }
}
