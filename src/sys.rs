//! The few Windows calls the engine needs: big allocations, file mappings, prefetch and thread pinning.
use std::ffi::c_void;
type H = isize;
#[repr(C)]
struct Range { p: *const c_void, n: usize }
#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(a: *mut c_void, n: usize, t: u32, p: u32) -> *mut c_void;
    #[allow(dead_code)]
    fn VirtualFree(a: *mut c_void, n: usize, t: u32) -> i32;
    fn SetThreadAffinityMask(h: H, m: usize) -> usize;
    fn SetThreadPriority(h: H, p: i32) -> i32;
    fn GetCurrentThread() -> H;
    fn GetCurrentProcess() -> H;
    fn CreateFileMappingW(f: H, s: *const c_void, p: u32, hi: u32, lo: u32, n: *const u16) -> H;
    fn MapViewOfFile(m: H, a: u32, hi: u32, lo: u32, n: usize) -> *mut c_void;
    fn UnmapViewOfFile(p: *const c_void) -> i32;
    fn PrefetchVirtualMemory(h: H, n: usize, r: *const Range, f: u32) -> i32;
    fn OpenProcess(access: u32, inherit: i32, id: u32) -> H;
    fn WaitForSingleObject(h: H, ms: u32) -> u32;
}
#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQueryInformationProcess(h: H, class: u32, p: *mut c_void, n: u32, got: *mut u32) -> i32;
}

/// Ends this process when the one that started it ends, however that happens. Closing a window ends the programs in it
/// anyway; this is for a window whose cmd is killed, which would leave the server running unseen.
pub fn follow_parent() {
    unsafe {
        // PROCESS_BASIC_INFORMATION: the last of its six words is the parent's id
        let mut info = [0usize; 6];
        let ok = NtQueryInformationProcess(GetCurrentProcess(), 0, info.as_mut_ptr() as *mut c_void, 48, std::ptr::null_mut());
        let h = if ok >= 0 { OpenProcess(0x10_0000, 0, info[5] as u32) } else { 0 };
        if h == 0 {
            eprintln!("warning: can't watch the window that started this");
            return;
        }
        std::thread::spawn(move || {
            if WaitForSingleObject(h, u32::MAX) == 0 {
                std::process::exit(0);
            }
        });
    }
}

/// Zeroed, 64 KiB aligned memory that lives as long as the process.
pub fn alloc<T>(n: usize) -> *mut T {
    let p = unsafe { VirtualAlloc(std::ptr::null_mut(), (n * size_of::<T>()).max(1), 0x3000, 4) };
    assert!(!p.is_null(), "out of memory: {} MB", (n * size_of::<T>()) >> 20);
    p as *mut T
}
/// Gives back n numbers of `alloc`'s.
#[allow(dead_code)]
pub fn free<T>(p: *mut T, _: usize) {
    unsafe { VirtualFree(p as *mut c_void, 0, 0x8000) };
}
pub fn pin(core: usize) {
    unsafe {
        SetThreadAffinityMask(GetCurrentThread(), 1 << core);
        SetThreadPriority(GetCurrentThread(), 1);
    }
}
/// For the threads that only help (Windows places them well by itself).
pub fn aside() {}
pub struct Map { pub p: *const u8, pub n: usize }
unsafe impl Send for Map {}
unsafe impl Sync for Map {}
impl Map {
    pub fn open(path: &std::path::Path) -> std::io::Result<Map> {
        use std::os::windows::io::AsRawHandle;
        let f = std::fs::File::open(path)?;
        let n = f.metadata()?.len() as usize;
        unsafe {
            let m = CreateFileMappingW(f.as_raw_handle() as H, std::ptr::null(), 2, 0, 0, std::ptr::null());
            if m == 0 { return Err(std::io::Error::last_os_error()); }
            let p = MapViewOfFile(m, 4, 0, 0, 0);
            if p.is_null() { return Err(std::io::Error::last_os_error()); }
            Ok(Map { p: p as *const u8, n })
        }
    }
    pub fn all(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.p, self.n) } }
    /// Asks the OS to read these byte ranges in one go, many requests deep.
    pub fn prefetch(&self, r: &[(usize, usize)]) {
        let v: Vec<Range> = r.iter().map(|&(o, n)| Range { p: unsafe { self.p.add(o) } as *const c_void, n }).collect();
        if !v.is_empty() { unsafe { PrefetchVirtualMemory(GetCurrentProcess(), v.len(), v.as_ptr(), 0); } }
    }
}
impl Drop for Map { fn drop(&mut self) { unsafe { UnmapViewOfFile(self.p as *const c_void); } } }

/// Reads part of a file once at low priority, so that it is in the OS's file cache (memory any program can still have).
pub fn warm(path: &std::path::Path, off: usize, len: usize) {
    use std::os::windows::fs::FileExt;
    unsafe { SetThreadPriority(GetCurrentThread(), -2); }
    let Ok(f) = std::fs::File::open(path) else { return };
    let mut b = vec![0u8; 4 << 20];
    let mut o = off;
    while o < off + len {
        match f.seek_read(&mut b, o as u64) { Ok(n) if n > 0 => o += n, _ => return }
    }
}
