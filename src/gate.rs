//! The launcher: a small process that is always there and starts the engine when a request comes. After a while without
//! one it ends the engine, whose memory (about 25 GB) is free again at once.
//!
//! It may listen to other machines, and then every request needs a key. The engine behind it listens to this one only.
use crate::json::{obj, s};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub struct Conf {
    pub host: String,
    pub port: u16,
    /// any of these opens it; none: no key is asked for
    pub keys: Vec<String>,
    /// whether / shows the chat page (off: only the API and /health answer)
    pub page: bool,
    /// unload after this long without a request; zero: never
    pub idle: Duration,
    /// what /v1/models says
    pub models: String,
    /// the engine's own command line, but for its port
    pub args: Vec<String>,
}
struct Kid {
    c: Child,
    port: u16,
}
struct Gate {
    c: Conf,
    /// (held while the engine loads, so that everyone else waits for the same one)
    kid: Mutex<Option<Kid>>,
    busy: AtomicUsize,
    last: Mutex<Instant>,
}
/// A request under way: while there is one, the engine stays.
struct Busy<'a>(&'a Gate);
impl Drop for Busy<'_> {
    fn drop(&mut self) {
        *self.0.last.lock().unwrap() = Instant::now();
        self.0.busy.fetch_sub(1, AcqRel);
    }
}
/// What the engine needs free to load and run a long chat: without a graphics card, and with one.
const NEED_GB: [f64; 2] = [26.0, 9.0];
/// What of the first one is not needed if `ram` keeps some experts on the SSD.
#[cfg(gpu)]
fn spared() -> f64 {
    // (GB in their sense; some layers' experts and some room for the others' stay in memory whatever it says)
    if crate::some_far() { (crate::gpu::cache::whole() - crate::room().max(12_000_000_000)) as f64 / (1 << 30) as f64 } else { 0.0 }
}
#[cfg(not(gpu))]
fn spared() -> f64 { 0.0 }
fn free_gb() -> Option<f64> {
    let t = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = t.lines().find(|l| l.starts_with("MemAvailable"))?;
    Some(l.split_whitespace().nth(1)?.parse::<f64>().ok()? / (1 << 20) as f64)
}
impl Gate {
    /// Whether the engine will use a graphics card, or why not. (Asked in a program of its own: having a card open takes
    /// some of its memory.)
    fn card(&self) -> Result<(), String> {
        let o = Command::new(std::env::current_exe().unwrap()).arg("card").args(&self.c.args[2..]).output().map_err(|e| e.to_string())?;
        if o.status.success() { Ok(()) } else { Err(String::from_utf8_lossy(&o.stderr).trim().to_string()) }
    }
    /// The engine's port, once it answers there.
    fn up(&self) -> Result<(u16, Busy<'_>), String> {
        let mut k = self.kid.lock().unwrap();
        if let Some(x) = k.as_mut() {
            match x.c.try_wait() {
                Ok(None) => {}
                e => {
                    println!("the engine ended by itself: {e:?}");
                    *k = None;
                }
            }
        }
        if k.is_none() {
            let card = self.card();
            let need = NEED_GB[card.is_ok() as usize] - if card.is_ok() { 0.0 } else { spared() };
            if let Some(g) = free_gb().filter(|&g| g < need) {
                let why = card.err().filter(|e| !e.is_empty()).map_or(String::new(), |e| format!("{e}; without the card, "));
                return Err(format!("{why}the model needs {need:.0} GB of free memory to load, and {g:.1} GB are free: close another program that holds a lot (another model?) and try again"));
            }
            let t = Instant::now();
            // a port the system says is free
            let port = TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map_err(|e| e.to_string())?.port();
            let exe = std::env::current_exe().map_err(|e| e.to_string())?;
            let c = Command::new(exe).args(&self.c.args).arg(format!("port={port}")).arg(format!("launcher={}", std::process::id())).spawn();
            let mut c = c.map_err(|e| format!("the engine did not start: {e}"))?;
            println!("loading the model");
            while TcpStream::connect(("127.0.0.1", port)).is_err() {
                if !matches!(c.try_wait(), Ok(None)) {
                    return Err("the engine ended while loading: see the launcher's log".into());
                }
                if t.elapsed().as_secs() > 300 {
                    let _ = c.kill();
                    let _ = c.wait();
                    return Err("the engine took over five minutes to load and was stopped".into());
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            println!("loaded in {:.1} s", t.elapsed().as_secs_f64());
            *k = Some(Kid { c, port });
        }
        self.busy.fetch_add(1, AcqRel);
        Ok((k.as_ref().unwrap().port, Busy(self)))
    }
    /// Ends the engine if no request is under way and `when` says so; whether it is gone.
    fn down(&self, why: &str, when: impl Fn() -> bool) -> bool {
        let Ok(mut k) = self.kid.try_lock() else { return false };
        // (a request is counted before the lock is given back, so none can slip in here)
        if k.is_some() && (self.busy.load(Acquire) > 0 || !when()) {
            return false;
        }
        if let Some(mut x) = k.take() {
            let _ = x.c.kill();
            let _ = x.c.wait();
            println!("unloaded the model: {why}");
        }
        true
    }
    fn loaded(&self) -> bool {
        self.kid.try_lock().is_ok_and(|k| k.is_some())
    }
}
pub fn run(c: Conf) {
    let local = matches!(c.host.as_str(), "127.0.0.1" | "localhost");
    if !local && c.keys.is_empty() {
        eprintln!("host={} lets other machines in: name a file with a key for them (key=<file>)", c.host);
        std::process::exit(1);
    }
    let l = TcpListener::bind((c.host.as_str(), c.port)).unwrap_or_else(|e| {
        eprintln!("port {}: {e}", c.port);
        std::process::exit(1)
    });
    let mins = c.idle.as_secs_f64() / 60.0;
    let after = if mins > 0.0 { format!("unloads after {mins:.1} minutes without a request") } else { "stays loaded".into() };
    let page = if c.page { "chat page; " } else { "no chat page; " };
    println!("ready: http://{}:{} ({page}API under /v1); the model loads with the first request and {after}", c.host, c.port);
    let g = Arc::new(Gate { c, kid: Mutex::new(None), busy: AtomicUsize::new(0), last: Mutex::new(Instant::now()) });
    let h = g.clone();
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            let g = h.clone();
            std::thread::spawn(move || {
                let _ = conn(&g, s);
            });
        }
    });
    loop {
        std::thread::sleep(Duration::from_secs(1));
        if !g.c.idle.is_zero() && g.loaded() {
            g.down("no requests", || g.last.lock().unwrap().elapsed() >= g.c.idle);
        }
    }
}

/// The bytes up to the empty line, and what came after it.
fn head(s: &mut TcpStream) -> std::io::Result<Option<(String, Vec<u8>)>> {
    let (mut b, mut t) = (vec![], [0u8; 4096]);
    loop {
        let n = s.read(&mut t)?;
        if n == 0 || b.len() > 65536 {
            return Ok(None);
        }
        let from = b.len().saturating_sub(3);
        b.extend_from_slice(&t[..n]);
        if let Some(i) = b[from..].windows(4).position(|w| w == b"\r\n\r\n") {
            let rest = b.split_off(from + i + 4);
            b.truncate(from + i + 2);
            return Ok(Some((String::from_utf8_lossy(&b).into_owned(), rest)));
        }
    }
}
/// (any page may ask: it has to know the key, and browsers add none by themselves)
const CORS: &str = "Access-Control-Allow-Origin: *\r\n";
fn send(w: &mut TcpStream, code: &str, ty: &str, b: &[u8]) -> std::io::Result<()> {
    write!(w, "HTTP/1.1 {code}\r\nContent-Type: {ty}\r\nContent-Length: {}\r\n{CORS}Connection: close\r\n\r\n", b.len())?;
    w.write_all(b)?;
    // what the client is still sending is read and dropped, or it might never see the answer
    w.shutdown(Shutdown::Write)?;
    w.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut t = [0u8; 16384];
    for _ in 0..4096 {
        if w.read(&mut t)? == 0 {
            break;
        }
    }
    Ok(())
}
fn fail(w: &mut TcpStream, code: &str, m: &str) -> std::io::Result<()> {
    let ty = if code.starts_with("401") { "authentication_error" } else { "server_error" };
    let e = obj([("error", obj([("message", s(m)), ("type", s(ty))]))]);
    send(w, code, "application/json", e.text(false).as_bytes())
}
/// Whether two texts are the same, in a time that does not tell where they differ.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}
fn conn(g: &Gate, mut w: TcpStream) -> std::io::Result<()> {
    w.set_nodelay(true)?;
    w.set_read_timeout(Some(Duration::from_secs(30)))?;
    let Some((h, rest)) = head(&mut w)? else { return Ok(()) };
    let mut lines = h.lines();
    let mut it = lines.next().unwrap_or("").split_whitespace();
    let (method, path) = (it.next().unwrap_or(""), it.next().unwrap_or("").split('?').next().unwrap_or(""));
    let fields: Vec<(String, &str)> =
        lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim())).collect();
    let get = |k: &str| fields.iter().find(|f| f.0 == k).map(|f| f.1);
    // no key is needed to see that the server is there and to open its page (which asks for one)
    match (method, path) {
        ("OPTIONS", _) => {
            return write!(w, "HTTP/1.1 204 No Content\r\n{CORS}Access-Control-Allow-Methods: GET, POST\r\nAccess-Control-Allow-Headers: {}\r\nAccess-Control-Max-Age: 86400\r\nConnection: close\r\n\r\n", get("access-control-request-headers").unwrap_or("*"));
        }
        ("GET", "/" | "/index.html") if g.c.page => return send(&mut w, "200 OK", "text/html; charset=utf-8", include_bytes!("page.html")),
        ("GET", "/" | "/index.html") => return fail(&mut w, "404 Not Found", "not found"),
        ("GET", "/health" | "/v1/health") => return send(&mut w, "200 OK", "application/json", b"{\"status\":\"ok\"}"),
        _ => {}
    }
    if g.c.keys.is_empty() {
        // without a key, only this machine's own pages and programs
        let local = |h: &str| matches!(h.rsplit_once(':').map_or(h, |x| x.0), "127.0.0.1" | "localhost");
        if !local(get("host").unwrap_or("")) || !get("origin").is_none_or(|o| o.split_once("://").is_some_and(|x| local(x.1))) {
            return fail(&mut w, "403 Forbidden", "this server answers this machine only");
        }
    } else {
        let k = get("authorization").and_then(|a| a.split_once(' ')).filter(|a| a.0.eq_ignore_ascii_case("bearer")).map(|a| a.1.trim());
        let k = k.or(get("x-api-key")).unwrap_or("");
        if g.c.keys.iter().filter(|x| same(x, k)).count() == 0 {
            return fail(&mut w, "401 Unauthorized", "a wrong API key, or none");
        }
    }
    match (method, path) {
        ("GET", "/v1/models" | "/models") => {
            let state = if g.loaded() { "loaded" } else { "unloaded" };
            let m = g.c.models.replace("\"object\":\"model\"", &format!("\"object\":\"model\",\"status\":{{\"value\":\"{state}\"}}"));
            send(&mut w, "200 OK", "application/json", m.as_bytes())
        }
        ("POST", "/models/load") => match g.up() {
            Ok(_) => send(&mut w, "200 OK", "application/json", b"{\"success\":true}"),
            Err(e) => fail(&mut w, "503 Service Unavailable", &e),
        },
        ("POST", "/models/unload") => {
            if g.down("asked to", || true) {
                return send(&mut w, "200 OK", "application/json", b"{\"success\":true}");
            }
            fail(&mut w, "409 Conflict", "the model is loading or answering")
        }
        ("POST", "/v1/chat/completions" | "/chat/completions") => {
            if get("expect").is_some() {
                w.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
            }
            let (port, _busy) = match g.up() {
                Ok(x) => x,
                Err(e) => {
                    println!("{e}");
                    return fail(&mut w, "503 Service Unavailable", &e);
                }
            };
            let mut k = TcpStream::connect(("127.0.0.1", port))?;
            k.set_nodelay(true)?;
            let (ty, len) = (get("content-type").unwrap_or(""), get("content-length").unwrap_or("0"));
            write!(k, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: {ty}\r\nContent-Length: {len}\r\n\r\n")?;
            k.write_all(&rest)?;
            w.set_read_timeout(None)?;
            let (mut from, mut to) = (w.try_clone()?, k.try_clone()?);
            std::thread::spawn(move || {
                let _ = std::io::copy(&mut from, &mut to);
                // the client is gone: the engine sees it too, and stops
                let _ = to.shutdown(Shutdown::Both);
            });
            let r = relay(&mut k, &mut w);
            let _ = (k.shutdown(Shutdown::Both), w.shutdown(Shutdown::Both));
            r
        }
        _ => fail(&mut w, "404 Not Found", "no such address: this server has /v1/chat/completions and /v1/models"),
    }
}
/// The engine's answer to the client, as it comes.
fn relay(k: &mut TcpStream, w: &mut TcpStream) -> std::io::Result<()> {
    let Some((h, rest)) = head(k)? else {
        return fail(w, "502 Bad Gateway", "the engine ended before it answered: see the launcher's log");
    };
    write!(w, "{h}{CORS}\r\n")?;
    w.write_all(&rest)?;
    std::io::copy(k, w).map(|_| ())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn ask(port: u16, t: &str) -> String {
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.write_all(t.as_bytes()).unwrap();
        let mut o = String::new();
        let _ = c.read_to_string(&mut o);
        o
    }
    /// What needs the key, and what does not; nothing here starts an engine.
    #[test]
    fn doors() {
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = l.local_addr().unwrap().port();
        let c = Conf { host: "127.0.0.1".into(), port, keys: vec!["abc".into()], page: true, idle: Duration::ZERO, models: "{\"object\":\"model\"}".into(), args: vec![] };
        let g = Arc::new(Gate { c, kid: Mutex::new(None), busy: AtomicUsize::new(0), last: Mutex::new(Instant::now()) });
        std::thread::spawn(move || for s in l.incoming().flatten() { let _ = conn(&g, s); });
        let is = |t: &str, code: &str| {
            let o = ask(port, t);
            assert!(o.starts_with(&format!("HTTP/1.1 {code}")), "{t}: {o}");
            o
        };
        is("GET /health HTTP/1.1\r\n\r\n", "200");
        is("GET / HTTP/1.1\r\n\r\n", "200");
        is("OPTIONS /v1/chat/completions HTTP/1.1\r\n\r\n", "204");
        for k in ["", "Authorization: Bearer abd\r\n", "Authorization: Bearer \r\n", "Authorization: Bearer ab\r\n", "Authorization: abc\r\n", "X-Api-Key: ABC\r\n"] {
            is(&format!("GET /v1/models HTTP/1.1\r\n{k}\r\n"), "401");
            is(&format!("POST /v1/chat/completions HTTP/1.1\r\n{k}Content-Length: 2\r\n\r\n{{}}"), "401");
            is(&format!("POST /models/unload HTTP/1.1\r\n{k}\r\n"), "401");
        }
        for k in ["authorization: bearer abc\r\n", "x-api-key: abc\r\n"] {
            assert!(is(&format!("GET /v1/models HTTP/1.1\r\n{k}\r\n"), "200").contains("unloaded"));
            is(&format!("POST /models/unload HTTP/1.1\r\n{k}\r\n"), "200");
            is(&format!("GET /etc/passwd HTTP/1.1\r\n{k}\r\n"), "404");
        }
    }
    /// page=off: / is not there, for anyone; the rest is as before.
    #[test]
    fn no_page() {
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = l.local_addr().unwrap().port();
        let c = Conf { host: "127.0.0.1".into(), port, keys: vec!["abc".into()], page: false, idle: Duration::ZERO, models: "{\"object\":\"model\"}".into(), args: vec![] };
        let g = Arc::new(Gate { c, kid: Mutex::new(None), busy: AtomicUsize::new(0), last: Mutex::new(Instant::now()) });
        std::thread::spawn(move || for s in l.incoming().flatten() { let _ = conn(&g, s); });
        let code = |t: &str| ask(port, t)[9..12].to_string();
        for k in ["", "Authorization: Bearer abc\r\n"] {
            assert_eq!(code(&format!("GET / HTTP/1.1\r\n{k}\r\n")), "404");
            assert_eq!(code(&format!("GET /index.html HTTP/1.1\r\n{k}\r\n")), "404");
        }
        assert_eq!(code("GET /health HTTP/1.1\r\n\r\n"), "200");
        assert_eq!(code("GET /v1/models HTTP/1.1\r\n\r\n"), "401");
        assert_eq!(code("GET /v1/models HTTP/1.1\r\nAuthorization: Bearer abc\r\n\r\n"), "200");
    }
}
