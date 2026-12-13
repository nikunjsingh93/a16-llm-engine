//! The Snapdragon's NPU as a helper for reading (npu=1; off by default). It computes a chunk's big input product of the
//! recurrent and attention layers while the CPU works on the chunk before.
//!
//! The NPU is reached through ggml's Hexagon backend (MIT, ggml-org), loaded at run time from where the GenieX CLI
//! installs it; nothing of it is linked or shipped. Without it the engine says so and uses the CPU alone.
use crate::gguf::Gguf;
use crate::load::D;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering::*};

type V = *mut c_void;
const F32: i32 = 0;
const Q8_0: i32 = 8;
/// The token counts a product is prepared for: a chunk takes the smallest that holds it.
const SIZES: [usize; 3] = [512, 256, 128];
/// The same for the shared expert, which takes a whole pass.
const PASS: [usize; 5] = [2048, 1024, 512, 256, 128];
#[repr(C)]
struct Init { size: usize, buf: V, no_alloc: bool }

macro_rules! ggml {
    ($($n:ident($($a:ty),*) $(-> $r:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Fns { $($n: unsafe extern "C" fn($($a),*) $(-> $r)?,)* }
        impl Fns {
            unsafe fn load(get: impl Fn(&CStr) -> V) -> Result<Fns, String> { unsafe {
                Ok(Fns { $($n: {
                    let p = get(&CString::new(stringify!($n)).unwrap());
                    if p.is_null() { return Err(format!("{} is missing from ggml", stringify!($n))); }
                    std::mem::transmute::<V, unsafe extern "C" fn($($a),*) $(-> $r)?>(p)
                },)* })
            } }
        }
    };
}
ggml! {
    ggml_init(Init) -> V;
    ggml_tensor_overhead() -> usize;
    ggml_graph_overhead_custom(usize, bool) -> usize;
    ggml_new_graph_custom(V, usize, bool) -> V;
    ggml_build_forward_expand(V, V);
    ggml_new_tensor_2d(V, i32, i64, i64) -> V;
    ggml_mul_mat(V, V, V) -> V;
    ggml_swiglu_split(V, V, V) -> V;
    ggml_set_input(V);
    ggml_set_output(V);
    ggml_get_data(V) -> V;
    ggml_log_set(Option<unsafe extern "C" fn(i32, *const c_char, V)>, V);
    ggml_backend_dev_count() -> usize;
    ggml_backend_dev_get(usize) -> V;
    ggml_backend_dev_name(V) -> *const c_char;
    ggml_backend_dev_init(V, *const c_char) -> V;
    ggml_backend_dev_buffer_type(V) -> V;
    ggml_backend_alloc_ctx_tensors_from_buft(V, V) -> V;
    ggml_backend_buffer_set_usage(V, i32);
    ggml_backend_tensor_set(V, *const c_void, usize, usize);
    ggml_backend_graph_compute_async(V, V) -> i32;
    ggml_backend_synchronize(V);
    ggml_backend_supports_op(V, V) -> bool;
    ggml_gallocr_new(V) -> V;
    ggml_gallocr_alloc_graph(V, V) -> bool;
}
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(n: *const u16, f: V, flags: u32) -> V;
    fn GetProcAddress(m: V, n: *const c_char) -> V;
    fn GetModuleHandleW(n: *const u16) -> V;
}
unsafe extern "C" {
    fn _putenv_s(n: *const c_char, v: *const c_char) -> i32;
}
unsafe extern "C" fn log(level: i32, s: *const c_char, _: V) {
    if level >= 4 || std::env::var_os("A16_NPU_LOG").is_some() { eprint!("{}", unsafe { CStr::from_ptr(s) }.to_string_lossy()); }
}

/// One product for one token count: its graph, and where its input and output lie (memory the CPU shares).
#[derive(Clone, Copy)]
struct Job { graph: V, x: *mut f32, y: *mut f32 }
pub struct Npu {
    /// for each layer, two places and the token counts
    mats: Vec<[Vec<Job>; 2]>,
    sh: Vec<Vec<Job>>,
    pub waited: AtomicU64,
    pub on: AtomicBool,
    /// products asked for, and done: the backend sends a graph only when someone waits for it, so a helper thread does
    asked: &'static AtomicU64,
    done: &'static AtomicU64,
    next: &'static AtomicPtr<c_void>,
    th: std::thread::Thread,
}
struct Helper { f: Fns, be: V, asked: &'static AtomicU64, done: &'static AtomicU64, next: &'static AtomicPtr<c_void> }
unsafe impl Send for Helper {}
impl Helper {
    fn run(self) {
        let (mut n, mut t) = (0, std::time::Instant::now());
        loop {
            let mut k = 0u32;
            while self.asked.load(Acquire) == n {
                std::hint::spin_loop();
                k += 1;
                if k % 1024 == 0 && t.elapsed().as_millis() > 20 { std::thread::park_timeout(std::time::Duration::from_millis(100)); }
            }
            n += 1;
            let r = unsafe { (self.f.ggml_backend_graph_compute_async)(self.be, self.next.load(Relaxed)) };
            unsafe { (self.f.ggml_backend_synchronize)(self.be) };
            if r != 0 { eprintln!("the NPU failed (code {r}); start without npu=1"); std::process::exit(1); }
            self.done.store(n, Release);
            t = std::time::Instant::now();
        }
    }
}
unsafe impl Send for Npu {}
unsafe impl Sync for Npu {}

impl Npu {
    /// Opens the NPU and gives it each layer's matrices: the named tensors, one under the other, and the shared expert.
    pub fn open(g: &Gguf, layers: &[Vec<String>]) -> Result<Npu, String> { unsafe {
        let dir = match std::env::var("A16_NPU_DIR") {
            Ok(d) => d,
            Err(_) => format!("{}\\GenieX CLI\\llama_cpp", std::env::var("LOCALAPPDATA").map_err(|e| e.to_string())?),
        };
        // the NPU's side of the backend is found through this variable
        let d = CString::new(dir.as_str()).map_err(|e| e.to_string())?;
        _putenv_s(c"ADSP_LIBRARY_PATH".as_ptr(), d.as_ptr());
        let w = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let m = LoadLibraryExW(w(&format!("{dir}\\ggml.dll")).as_ptr(), std::ptr::null_mut(), 0x1100);
        if m.is_null() { return Err(format!("{dir}\\ggml.dll: {}", std::io::Error::last_os_error())); }
        let base = GetModuleHandleW(w("ggml-base.dll").as_ptr());
        let f = Fns::load(|n| { let p = GetProcAddress(m, n.as_ptr()); if p.is_null() { GetProcAddress(base, n.as_ptr()) } else { p } })?;
        (f.ggml_log_set)(Some(log), std::ptr::null_mut());
        let dev = (0..(f.ggml_backend_dev_count)()).map(|i| (f.ggml_backend_dev_get)(i))
            .find(|&d| CStr::from_ptr((f.ggml_backend_dev_name)(d)).to_bytes() == b"HTP0").ok_or("no NPU found")?;
        let be = (f.ggml_backend_dev_init)(dev, std::ptr::null());
        if be.is_null() { return Err("the NPU did not open".into()); }
        let buft = (f.ggml_backend_dev_buffer_type)(dev);
        let ctx = |n: usize, graph: bool| (f.ggml_init)(Init {
            size: (f.ggml_tensor_overhead)() * n + if graph { (f.ggml_graph_overhead_custom)(8, false) } else { 0 }, buf: std::ptr::null_mut(), no_alloc: true });
        // The weights, all in one buffer: the NPU's side takes at most 64 buffers, and dies at the next.
        let sh = |l: usize| ["gate", "up", "down"].map(|p| vec![format!("blk.{l}.ffn_{p}_shexp.weight")]);
        let all: Vec<Vec<String>> = layers.iter().enumerate().flat_map(|(l, n)| [n.clone()].into_iter().chain(sh(l))).collect();
        let size = |names: &[String]| (g.tensor(&names[0]).cols, names.iter().map(|n| g.tensor(n).rows).sum::<usize>());
        let wc = ctx(all.len() + 1, false);
        let wt: Vec<V> = all.iter().map(|n| { let (c, r) = size(n); (f.ggml_new_tensor_2d)(wc, Q8_0, c as i64, r as i64) }).collect();
        let b = (f.ggml_backend_alloc_ctx_tensors_from_buft)(wc, buft);
        if b.is_null() { return Err("no memory for the NPU's weights".into()); }
        (f.ggml_backend_buffer_set_usage)(b, 1);
        // a matrix: tensors one under the other, as Q8_0
        for (names, &t) in all.iter().zip(&wt) {
            let (cols, rows) = size(names);
            let ts: Vec<_> = names.iter().map(|n| g.tensor(n)).collect();
            let mut data = Vec::with_capacity(rows * cols / 32 * 34);
            for t in ts {
                let d = g.data(t);
                if t.ty == Q8_0 as u32 { data.extend_from_slice(&d[..t.rows * cols / 32 * 34]); continue; }
                if t.ty != 30 { return Err(format!("type {} of a matrix", t.ty)); }
                for b in d[..t.rows * cols * 2].chunks_exact(64) {
                    let v: [f32; 32] = std::array::from_fn(|i| f32::from_bits((u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]) as u32) << 16));
                    let mut h = 0u16;
                    crate::model::to_f16_1(&mut h, v.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0);
                    let s = crate::gguf::f16(h);
                    data.extend_from_slice(&h.to_le_bytes());
                    data.extend(v.iter().map(|x| if s > 0.0 { (x / s).round().clamp(-127.0, 127.0) as i8 as u8 } else { 0 }));
                }
            }
            (f.ggml_backend_tensor_set)(t, data.as_ptr() as _, 0, data.len());
        }
        // Every layer's input and output use the same places, in turn. The allocator keeps its buffer while graphs fit in
        // it, so the largest must come first.
        let make = |w: &[V], n: usize, a: V| -> Result<Job, String> {
            let c = ctx(16, true);
            let gr = (f.ggml_new_graph_custom)(c, 8, false);
            let x = (f.ggml_new_tensor_2d)(c, F32, D as i64, n as i64);
            (f.ggml_set_input)(x);
            let mut y = (f.ggml_mul_mat)(c, w[0], x);
            if let [_, up, down] = *w {
                let u = (f.ggml_mul_mat)(c, up, x);
                let h = (f.ggml_swiglu_split)(c, y, u);
                let ok = |t| (f.ggml_backend_supports_op)(be, t);
                if !(ok(y) && ok(u) && ok(h)) { return Err(format!("the NPU refuses the shared expert: {} {} {}", ok(y), ok(u), ok(h))); }
                y = (f.ggml_mul_mat)(c, down, h);
            }
            (f.ggml_set_output)(y);
            (f.ggml_build_forward_expand)(gr, y);
            if !(f.ggml_backend_supports_op)(be, y) { return Err("the NPU refuses the product".into()); }
            if !(f.ggml_gallocr_alloc_graph)(a, gr) { return Err("no memory for the NPU".into()); }
            Ok(Job { graph: gr, x: (f.ggml_get_data)(x) as _, y: (f.ggml_get_data)(y) as _ })
        };
        let al: [V; 3] = std::array::from_fn(|_| (f.ggml_gallocr_new)(buft));
        let big = (0..layers.len()).max_by_key(|&l| size(&layers[l]).1).unwrap();
        for a in &al[..2] { make(&[wt[big * 4]], SIZES[0], *a)?; }
        let (mut mats, mut sh) = (vec![], vec![]);
        for w in wt.chunks(4) {
            let of = |a: V| SIZES.iter().map(|&n| make(&w[..1], n, a)).collect::<Result<Vec<_>, _>>();
            mats.push([of(al[0])?, of(al[1])?]);
            sh.push(PASS.iter().map(|&n| make(&w[1..], n, al[2])).collect::<Result<Vec<_>, _>>()?);
        }
        let (asked, done, next): (&'static _, &'static _, &'static _) =
            (Box::leak(Box::default()), Box::leak(Box::default()), Box::leak(Box::default()));
        let h = Helper { f, be, asked, done, next };
        let th = std::thread::spawn(move || { crate::sys::pin(crate::pool::CORES[17]); h.run() }).thread().clone();
        Ok(Npu { mats, sh, waited: AtomicU64::new(0), on: AtomicBool::new(true), asked, done, next, th })
    } }
    /// The product for a chunk of n tokens in place s (0 or 1), if the chunk is worth it: which, its input, its output.
    pub fn job(&self, l: usize, s: usize, n: usize) -> Option<(usize, *mut f32, *mut f32)> { pick(&self.mats[l][s], &SIZES, n) }
    /// The shared expert for n tokens.
    pub fn shared(&self, l: usize, n: usize) -> Option<(usize, *mut f32, *mut f32)> { pick(&self.sh[l], &PASS, n) }
    /// Starts a product whose input is in place. One thread calls these, and waits before the next.
    pub fn start(&self, l: usize, s: usize, i: usize) { self.go(&self.mats[l][s][i]) }
    pub fn start_shared(&self, l: usize, i: usize) { self.go(&self.sh[l][i]) }
    fn go(&self, j: &Job) {
        self.next.store(j.graph, Relaxed);
        self.asked.fetch_add(1, Release);
        self.th.unpark();
    }
    pub fn wait(&self) {
        let t = std::time::Instant::now();
        while self.done.load(Acquire) != self.asked.load(Relaxed) { std::hint::spin_loop(); }
        self.waited.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}
fn pick(j: &[Job], sizes: &[usize], n: usize) -> Option<(usize, *mut f32, *mut f32)> {
    if n <= sizes[sizes.len() - 1] / 2 { return None; }
    let i = sizes.iter().rposition(|&z| z >= n)?;
    Some((i, j[i].x, j[i].y))
}
