//! NVIDIA's driver library, opened when the program starts: without a card, or without its driver, nothing here is needed.
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}
type H = *mut c_void;
macro_rules! api { ($($f:ident = $n:literal ($($t:ty),*);)*) => {
    #[allow(non_snake_case)]
    struct Api { $($f: unsafe extern "C" fn($($t),*) -> c_int),* }
    impl Api { fn open() -> Option<Api> { unsafe {
        let l = dlopen(c"libcuda.so.1".as_ptr(), 2);
        if l.is_null() { return None; }
        Some(Api { $($f: { let p = dlsym(l, $n.as_ptr()); if p.is_null() { return None; } std::mem::transmute::<H, unsafe extern "C" fn($($t),*) -> c_int>(p) }),* })
    } } }
} }
api! {
    init = c"cuInit" (c_uint);
    device = c"cuDeviceGet" (*mut c_int, c_int);
    name = c"cuDeviceGetName" (*mut c_char, c_int, c_int);
    context = c"cuCtxCreate_v2" (*mut H, c_uint, c_int);
    current = c"cuCtxSetCurrent" (H);
    module = c"cuModuleLoadData" (*mut H, *const c_char);
    function = c"cuModuleGetFunction" (*mut H, H, *const c_char);
    room = c"cuMemGetInfo_v2" (*mut usize, *mut usize);
    alloc = c"cuMemAlloc_v2" (*mut u64, usize);
    host = c"cuMemHostAlloc" (*mut H, usize, c_uint);
    set = c"cuMemsetD8_v2" (u64, u8, usize);
    up = c"cuMemcpyHtoD_v2" (u64, *const c_void, usize);
    down = c"cuMemcpyDtoH_v2" (*mut c_void, u64, usize);
    up_a = c"cuMemcpyHtoDAsync_v2" (u64, *const c_void, usize, H);
    down_a = c"cuMemcpyDtoHAsync_v2" (*mut c_void, u64, usize, H);
    copy_a = c"cuMemcpyDtoDAsync_v2" (u64, u64, usize, H);
    stream = c"cuStreamCreate" (*mut H, c_uint);
    sync = c"cuStreamSynchronize" (H);
    event = c"cuEventCreate" (*mut H, c_uint);
    record = c"cuEventRecord" (H, H);
    query = c"cuEventQuery" (H);
    attend = c"cuStreamWaitEvent" (H, H, c_uint);
    pin = c"cuMemHostRegister_v2" (*mut c_void, usize, c_uint);
    launch = c"cuLaunchKernel" (H, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, H, *const *const c_void, *const H);
}
#[track_caller]
fn ok(r: c_int) { assert!(r == 0, "the graphics card failed: CUDA error {r}"); }

pub struct Cu { a: Api, ctx: H, q: H, /// for copies beside the kernels
    q2: H, f: HashMap<&'static str, H>, times: Option<std::sync::Mutex<HashMap<String, (f64, usize)>>>, pub name: String }
unsafe impl Send for Cu {}
unsafe impl Sync for Cu {}
#[derive(Clone, Copy)]
pub struct Event(H);
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
/// Work in a row of its own, beside the kernels' and the copies'.
#[derive(Clone, Copy)]
pub struct Lane(H);
unsafe impl Send for Lane {}
unsafe impl Sync for Lane {}
static CU: OnceLock<Option<Cu>> = OnceLock::new();
/// The card, if this machine has one that can hold the model's dense part and nobody turned it off.
pub fn cu() -> Option<&'static Cu> { CU.get_or_init(|| match crate::arg("card").is_some_and(|a| a == "off") { true => None, false => Cu::open(false, PTX) }).as_ref() }

/// `a16 card`: ends well if there is a card to use.
pub fn look() -> ! {
    if crate::arg("card").is_none_or(|a| a != "off") { Cu::open(true, PTX); }
    std::process::exit(1)
}
const PTX: &str = include_str!("kernels.ptx");
/// (bytes of free memory on the card below which the engine does without it)
const LEAST: usize = 3500 << 20;
impl Cu {
    /// The card with these kernels. `look`: ends the program well as soon as it is clear that the card will do.
    pub fn open(look: bool, code: &'static str) -> Option<Cu> { unsafe {
        let a = Api::open()?;
        let (mut d, mut ctx, mut q, mut q2, mut m) = (0, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        if (a.init)(0) != 0 || (a.device)(&mut d, 0) != 0 { return None; }
        let mut name = [0 as c_char; 128];
        ok((a.name)(name.as_mut_ptr(), 128, d));
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        // 1: wait by spinning; 16: keep the size of local memory
        if (a.context)(&mut ctx, 1 | 16, d) != 0 { return None; }
        let (mut free, mut all) = (0, 0);
        ok((a.room)(&mut free, &mut all));
        if free < LEAST { eprintln!("{name}: {} MB of its memory are free, {} are needed (another program uses it?)", free >> 20, LEAST >> 20); return None; }
        if look { std::process::exit(0); }
        let ptx = CString::new(code).unwrap();
        let r = (a.module)(&mut m, ptx.as_ptr());
        if r != 0 { eprintln!("{name} can't run this engine's code (CUDA error {r}), so the processor does it all"); return None; }
        ok((a.stream)(&mut q, 0));
        ok((a.stream)(&mut q2, 0));
        let mut f = HashMap::new();
        for l in code.lines().filter(|l| l.starts_with(".visible .entry ")) {
            let n = l[16..].split('(').next().unwrap();
            let (mut h, c) = (std::ptr::null_mut(), CString::new(n).unwrap());
            ok((a.function)(&mut h, m, c.as_ptr()));
            f.insert(n, h);
        }
        Some(Cu { a, ctx, q, q2, f, name, times: (std::env::var("A16_LAPS").as_deref() == Ok("2")).then(Default::default) })
    } }
    /// Says that this thread will use the card.
    pub fn here(&self) { unsafe { ok((self.a.current)(self.ctx)) } }
    pub fn free(&self) -> usize { let (mut f, mut t) = (0, 0); unsafe { ok((self.a.room)(&mut f, &mut t)) }; f }
    /// zeroed memory on the card
    #[track_caller]
    pub fn alloc(&self, bytes: usize) -> u64 { let mut p = 0; unsafe { ok((self.a.alloc)(&mut p, bytes)); ok((self.a.set)(p, 0, bytes)); } p }
    /// memory of this machine that the card reads and writes directly
    pub fn host<T>(&self, n: usize) -> *mut T { let mut p = std::ptr::null_mut(); unsafe { ok((self.a.host)(&mut p, n * size_of::<T>(), 0)); std::ptr::write_bytes(p as *mut u8, 0, n * size_of::<T>()); } p as *mut T }
    /// the same, at the address it has for the card
    pub fn put<T>(&self, v: &[T]) -> u64 { let p = self.alloc(size_of_val(v)); self.up(p, v); p }
    pub fn up<T>(&self, d: u64, v: &[T]) { unsafe { ok((self.a.up)(d, v.as_ptr() as *const c_void, size_of_val(v))) } }
    pub fn down<T>(&self, v: &mut [T], s: u64) { unsafe { ok((self.a.down)(v.as_mut_ptr() as *mut c_void, s, size_of_val(v))) } }
    pub fn set(&self, d: u64, byte: u8, bytes: usize) { unsafe { ok((self.a.set)(d, byte, bytes)) } }
    pub fn zero(&self, d: u64, bytes: usize) { unsafe { ok((self.a.set)(d, 0, bytes)) } }
    /// In turn with the kernels, without waiting; n numbers. The memory here must be `host`'s.
    pub fn send<T>(&self, d: u64, s: *const T, n: usize) { unsafe { ok((self.a.up_a)(d, s as *const c_void, n * size_of::<T>(), self.q)) } }
    pub fn fetch<T>(&self, d: *mut T, s: u64, n: usize) { unsafe { ok((self.a.down_a)(d as *mut c_void, s, n * size_of::<T>(), self.q)) } }
    pub fn copy(&self, d: u64, s: u64, bytes: usize) { unsafe { ok((self.a.copy_a)(d, s, bytes, self.q)) } }
    pub fn sync(&self) { unsafe { ok((self.a.sync)(self.q)) } }
    pub fn event(&self) -> Event { let mut e = std::ptr::null_mut(); unsafe { ok((self.a.event)(&mut e, 2)) }; Event(e) }
    pub fn mark(&self, e: Event) { unsafe { ok((self.a.record)(e.0, self.q)) } }
    pub fn wait(&self, e: Event) { loop { match unsafe { (self.a.query)(e.0) } { 0 => return, 600 => std::hint::spin_loop(), r => ok(r) } } }
    /// Copies beside the kernels: after event `from`, then event `to`. The kernels go on when they `attend` that.
    pub fn bring(&self, from: Option<Event>, v: &[(u64, *const u8, usize)], to: Event) { unsafe {
        if let Some(e) = from { ok((self.a.attend)(self.q2, e.0, 0)); }
        for &(d, s, n) in v { ok((self.a.up_a)(d, s as *const c_void, n, self.q2)); }
        ok((self.a.record)(to.0, self.q2));
    } }
    pub fn sync_beside(&self) { unsafe { ok((self.a.sync)(self.q2)) } }
    pub fn done(&self, e: Event) -> bool { unsafe { (self.a.query)(e.0) == 0 } }
    pub fn attend(&self, e: Event) { unsafe { ok((self.a.attend)(self.q, e.0, 0)) } }
    /// Keeps this memory in place, so that the card can copy it by itself. False if the system won't.
    pub fn pin(&self, p: *mut u8, n: usize) -> bool { unsafe { (self.a.pin)(p as *mut c_void, n, 0) == 0 } }
    /// Starts a kernel: blocks in x and y, threads a block, its arguments (addresses and integers).
    #[track_caller]
    pub fn go(&self, f: &str, x: usize, y: usize, b: usize, args: &[u64]) { self.go_in(Lane(self.q), f, x, y, b, args) }
    /// The same in a lane, and what else can be done there.
    #[track_caller]
    pub fn go_in(&self, l: Lane, f: &str, x: usize, y: usize, b: usize, args: &[u64]) { unsafe {
        let p: [*const c_void; 20] = std::array::from_fn(|i| args.get(i).map_or(std::ptr::null(), |a| a as *const u64 as *const c_void));
        let run = || ok((self.a.launch)(self.f[f], x as c_uint, y as c_uint, 1, b as c_uint, 1, 1, 0, l.0, p.as_ptr(), std::ptr::null()));
        let Some(t) = &self.times else { return run() };
        let sync = || ok((self.a.sync)(l.0));
        sync();
        let i = std::time::Instant::now();
        run();
        sync();
        // (products by their size)
        let k = if f == "mm" || f.starts_with("mv_") { format!("{f} {} x {}", args[if f == "mm" { 5 } else { 7 }], args[if f == "mm" { 6 } else { 8 }] * 4) } else { f.into() };
        let mut t = t.lock().unwrap();
        let e = t.entry(k).or_default();
        *e = (e.0 + i.elapsed().as_secs_f64(), e.1 + 1);
    } }
    pub fn lane(&self) -> Lane { let mut q = std::ptr::null_mut(); unsafe { ok((self.a.stream)(&mut q, 0)) }; Lane(q) }
    pub fn send_in(&self, l: Lane, d: u64, s: *const u8, n: usize) { unsafe { ok((self.a.up_a)(d, s as *const c_void, n, l.0)) } }
    pub fn fetch_in(&self, l: Lane, d: *mut u8, s: u64, n: usize) { unsafe { ok((self.a.down_a)(d as *mut c_void, s, n, l.0)) } }
    pub fn mark_in(&self, l: Lane, e: Event) { unsafe { ok((self.a.record)(e.0, l.0)) } }
    pub fn attend_in(&self, l: Lane, e: Event) { unsafe { ok((self.a.attend)(l.0, e.0, 0)) } }
    /// With A16_LAPS=2: each kernel's time and runs since the last call.
    pub fn tell(&self) {
        let Some(t) = &self.times else { return };
        let mut v: Vec<_> = t.lock().unwrap().drain().collect();
        v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        let all: f64 = v.iter().map(|x| x.1.0).sum();
        println!("  the card, {:.1} ms: {}", all * 1e3, v.iter().map(|(k, (s, n))| format!("{k}: {:.1} ms / {n}", s * 1e3)).collect::<Vec<_>>().join(", "));
    }
}
