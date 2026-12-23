//! `sys` for Linux: big allocations, file mappings, prefetch and thread pinning, through the C library Rust links to.
use std::ffi::{c_int, c_long, c_void};
unsafe extern "C" {
    fn mmap(a: *mut c_void, n: usize, prot: c_int, flags: c_int, fd: c_int, off: c_long) -> *mut c_void;
    fn munmap(a: *mut c_void, n: usize) -> c_int;
    fn madvise(a: *mut c_void, n: usize, advice: c_int) -> c_int;
    fn sched_setaffinity(pid: c_int, n: usize, mask: *const u64) -> c_int;
    fn setpriority(which: c_int, who: u32, nice: c_int) -> c_int;
    fn prctl(op: c_int, a: usize, b: usize, c: usize, d: usize) -> c_int;
    fn getppid() -> c_int;
    fn setsockopt(s: c_int, level: c_int, name: c_int, v: *const c_int, n: u32) -> c_int;
    fn posix_fadvise(fd: c_int, off: c_long, n: c_long, advice: c_int) -> c_int;
}
/// A connection for short messages: look for them without waiting for an interrupt, and confirm them at once.
#[allow(dead_code)]
pub fn quick(s: &std::net::TcpStream) {
    use std::os::fd::AsRawFd;
    // SO_BUSY_POLL (us), TCP_QUICKACK
    for (level, name, v) in [(1, 46, 50), (6, 12, 1)] { unsafe { setsockopt(s.as_raw_fd(), level, name, &v, 4); } }
}
const FAILED: *mut c_void = usize::MAX as *mut c_void;

/// Ends this process when the one that started it ends, however that happens.
pub fn follow_parent() {
    unsafe {
        // PR_SET_PDEATHSIG, SIGTERM; a parent already gone is seen by its place being taken by process 1
        if prctl(1, 15, 0, 0, 0) != 0 {
            eprintln!("warning: can't watch the shell that started this");
        } else if getppid() == 1 {
            std::process::exit(0);
        }
    }
}

/// The same for the engine that the launcher `pid` started. (The call above would end it with the thread that started it.)
pub fn follow(pid: i32) {
    std::thread::spawn(move || loop {
        if unsafe { getppid() } != pid { std::process::exit(0); }
        std::thread::sleep(std::time::Duration::from_millis(500));
    });
}

/// Zeroed, 64 KiB aligned memory that lives as long as the process (in large pages where it is large).
pub fn alloc<T>(n: usize) -> *mut T {
    let n = (n * size_of::<T>()).max(1);
    let huge = 2 << 20;
    let align = if n >= huge { huge } else { 65536 };
    unsafe {
        // private, anonymous, and no swap space set aside: much of it is never touched
        let p = mmap(std::ptr::null_mut(), n + align, 3, 0x4022, -1, 0);
        assert!(p != FAILED, "out of memory: {} MB", n >> 20);
        let p = (p as usize).next_multiple_of(align) as *mut c_void;
        if n >= huge { madvise(p, n, 14); }
        p as *mut T
    }
}
/// Gives back n bytes of `alloc`'s.
pub fn free<T>(p: *mut T, n: usize) {
    if !p.is_null() { unsafe { munmap(p as *mut c_void, (n * size_of::<T>()).next_multiple_of(4096)); } }
}
/// Has mapped memory read from its file soon.
#[cfg(gpu)]
pub fn ahead<T>(v: &[T]) {
    let a = v.as_ptr() as usize / 4096 * 4096;
    unsafe { madvise(a as *mut c_void, v.as_ptr() as usize + size_of_val(v) - a, 3); }
}
/// Has the pages of a file leave the cache.
#[cfg(gpu)]
pub fn forget(fd: c_int) { unsafe { posix_fadvise(fd, 0, 0, 4); } }
/// The memory other programs leave free, in bytes.
#[cfg(gpu)]
pub fn spare() -> usize {
    let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let l = s.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok());
    l.unwrap_or(0) * 1024
}
/// (a higher priority would need the administrator)
pub fn pin(core: usize) {
    let mask = [1u64 << core];
    unsafe { sched_setaffinity(0, 8, mask.as_ptr()); }
}
/// For the threads that only help: the cores' second hardware threads, after everything else. (A thread starts with its
/// parent's affinity here, so those begun by a pinned one would all share its core.)
pub fn aside() {
    let mask = [crate::pool::second()];
    unsafe {
        sched_setaffinity(0, 8, mask.as_ptr());
        setpriority(0, 0, 10);
    }
}
pub struct Map { pub p: *const u8, pub n: usize, f: std::fs::File }
unsafe impl Send for Map {}
unsafe impl Sync for Map {}
impl Map {
    pub fn open(path: &std::path::Path) -> std::io::Result<Map> {
        use std::os::fd::AsRawFd;
        let f = std::fs::File::open(path)?;
        let n = f.metadata()?.len() as usize;
        let p = unsafe { mmap(std::ptr::null_mut(), n, 1, 1, f.as_raw_fd(), 0) };
        if p == FAILED { return Err(std::io::Error::last_os_error()); }
        Ok(Map { p: p as *const u8, n, f })
    }
    pub fn all(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.p, self.n) } }
    /// Gives back the memory that holds n bytes from o on: they have been read for good. Without this, Linux keeps the
    /// file's pages and swaps out the weights made of them.
    pub fn release(&self, o: usize, n: usize) {
        use std::os::fd::AsRawFd;
        let (a, b) = (o.next_multiple_of(4096), (o + n) / 4096 * 4096);
        if a < b {
            unsafe {
                madvise(self.p.add(a) as *mut c_void, b - a, 4);
                posix_fadvise(self.f.as_raw_fd(), a as c_long, (b - a) as c_long, 4);
            }
        }
    }
    /// Says that reads will be scattered: a page not there yet is then read alone, not with the 128 KB around it.
    pub fn scattered(&self) { unsafe { madvise(self.p as *mut c_void, self.n, 1); } }
    /// Asks the OS to read these byte ranges, without waiting for them.
    pub fn prefetch(&self, r: &[(usize, usize)]) {
        for &(o, n) in r {
            let a = o / 4096 * 4096;
            unsafe { madvise(self.p.add(a) as *mut c_void, o + n - a, 3); }
        }
    }
}
impl Drop for Map {
    /// (the file's pages leave the cache too: see `release`)
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        unsafe {
            munmap(self.p as *mut c_void, self.n);
            posix_fadvise(self.f.as_raw_fd(), 0, 0, 4);
        }
    }
}
