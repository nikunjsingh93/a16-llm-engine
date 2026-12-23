//! The launcher: a small process that is always there and starts the engine when a request comes. After a while without
//! one it ends the engine, whose memory (about 25 GB) is free again at once.
//!
//! It may listen to other machines, and then every request needs a key. The engine behind it listens to this one only.
//!
//! Where image models are set up, it answers messages that ask for a picture itself (paint.rs), with the engine unloaded meanwhile.
use crate::json::{J, obj, s};
use crate::{paint, serve};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub struct Conf {
    pub host: String,
    pub port: u16,
    /// any of these opens it; none: no key is asked for
    pub keys: Vec<String>,
    /// whether / shows the chat page (off: only the API and /health answer)
    pub page: bool,
    /// unload after this long without a request; zero: never
    pub idle: Duration,
    /// what /v1/models says of the model, and of the one on two computers if that is set up
    pub models: Vec<String>,
    /// the engine's own command line for each, but for its port
    pub args: Vec<Vec<String>>,
    /// the second model's name: requests that name it go to it, all others to the first
    pub second: &'static str,
    /// the image models, if any are set up
    pub paint: Option<paint::Conf>,
}
struct Kid {
    c: Child,
    port: u16,
    which: usize,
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
/// The same for the model on two computers, here.
const NEED_TWO: f64 = 20.0;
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
        let o = Command::new(std::env::current_exe().unwrap()).arg("card").args(&self.c.args[0][2..]).output().map_err(|e| e.to_string())?;
        if o.status.success() { Ok(()) } else { Err(String::from_utf8_lossy(&o.stderr).trim().to_string()) }
    }
    /// The engine's port, once it answers there with this model. The other one leaves memory first, when its requests are done.
    fn up(&self, which: usize, w: &TcpStream) -> Result<(u16, Busy<'_>), String> {
        let mut k = loop {
            let mut k = self.kid.lock().unwrap();
            if k.as_ref().is_none_or(|x| x.which == which) {
                break k;
            }
            if self.busy.load(Acquire) == 0 {
                let mut x = k.take().unwrap();
                let _ = x.c.kill();
                let _ = x.c.wait();
                println!("unloaded the model: the other one was asked for");
                break k;
            }
            drop(k);
            if serve::gone(w) {
                return Err("the client left".into());
            }
            std::thread::sleep(Duration::from_millis(200));
        };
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
            if let (1, Err(e)) = (which, &card) {
                return Err(format!("this model needs the graphics card: {e}"));
            }
            let need = if which == 1 { NEED_TWO } else { NEED_GB[card.is_ok() as usize] - if card.is_ok() { 0.0 } else { spared() } };
            if let Some(g) = free_gb().filter(|&g| g < need) {
                let why = card.err().filter(|e| !e.is_empty()).map_or(String::new(), |e| format!("{e}; without the card, "));
                return Err(format!("{why}the model needs {need:.0} GB of free memory to load, and {g:.1} GB are free: close another program that holds a lot (another model?) and try again"));
            }
            let t = Instant::now();
            // a port the system says is free
            let port = TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map_err(|e| e.to_string())?.port();
            let exe = std::env::current_exe().map_err(|e| e.to_string())?;
            let c = Command::new(exe).args(&self.c.args[which]).arg(format!("port={port}")).arg(format!("launcher={}", std::process::id())).spawn();
            let mut c = c.map_err(|e| format!("the engine did not start: {e}"))?;
            println!("loading {}", if which == 1 { self.c.second } else { "the model" });
            while TcpStream::connect(("127.0.0.1", port)).is_err() {
                if !matches!(c.try_wait(), Ok(None)) {
                    let two = if which == 1 { ". This model needs the second computer: is it on, connected, and without another model in memory?" } else { "" };
                    return Err(format!("the engine ended while loading: see the launcher's log{two}"));
                }
                if t.elapsed().as_secs() > 300 {
                    let _ = c.kill();
                    let _ = c.wait();
                    return Err("the engine took over five minutes to load and was stopped".into());
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            println!("loaded in {:.1} s", t.elapsed().as_secs_f64());
            *k = Some(Kid { c, port, which });
        }
        self.busy.fetch_add(1, AcqRel);
        Ok((k.as_ref().unwrap().port, Busy(self)))
    }
    /// Which model a request names.
    fn which(&self, q: &J) -> usize {
        (self.c.args.len() > 1 && q.get("model").str().is_some_and(|m| m.eq_ignore_ascii_case(self.c.second))) as usize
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
    /// Ends the engine once nobody uses it, and keeps it from loading while the guard is held; None: the client left meanwhile.
    fn alone(&self, w: &TcpStream) -> Option<MutexGuard<'_, Option<Kid>>> {
        loop {
            if let Ok(mut k) = self.kid.try_lock() {
                if self.busy.load(Acquire) == 0 {
                    if let Some(mut x) = k.take() {
                        let _ = x.c.kill();
                        let _ = x.c.wait();
                        println!("unloaded the model: a picture was asked for");
                    }
                    return Some(k);
                }
            }
            if serve::gone(w) {
                return None;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    fn loaded(&self) -> Option<usize> {
        self.kid.try_lock().ok()?.as_ref().map(|k| k.which)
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
        if !g.c.idle.is_zero() && g.loaded().is_some() {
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
/// The rest of a request of `n` bytes, as JSON (null if it is none); None: the client left before its end.
fn body(w: &mut TcpStream, rest: &mut Vec<u8>, n: usize) -> std::io::Result<Option<J>> {
    let more = n.min(256 << 20).saturating_sub(rest.len());
    if w.take(more as u64).read_to_end(rest)? < more {
        return Ok(None);
    }
    Ok(Some(std::str::from_utf8(rest).ok().and_then(J::parse).unwrap_or(J::Null)))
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
        // a picture's name is its key: nobody can guess it, and a page's <img> sends no other
        ("GET", p) if p.starts_with("/images/") && g.c.paint.is_some() => {
            let id = p[8..].strip_suffix(".png").filter(|x| paint::is_id(x));
            return match id.and_then(|x| std::fs::read(g.c.paint.as_ref().unwrap().out.join(format!("{x}.png"))).ok()) {
                Some(b) => send(&mut w, "200 OK", "image/png", &b),
                None => fail(&mut w, "404 Not Found", "no such picture"),
            };
        }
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
    let long = get("content-length").and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
    match (method, path) {
        ("GET", "/v1/models" | "/models") => {
            let on = g.loaded();
            let m = g.c.models.iter().enumerate().map(|(i, m)| {
                let state = if on == Some(i) { "loaded" } else { "unloaded" };
                m.replace("\"object\":\"model\"", &format!("\"object\":\"model\",\"status\":{{\"value\":\"{state}\"}}"))
            });
            let m = format!("{{\"object\":\"list\",\"data\":[{}]}}", m.collect::<Vec<_>>().join(","));
            send(&mut w, "200 OK", "application/json", m.as_bytes())
        }
        ("POST", "/models/load") => {
            let mut rest = rest;
            let q = if g.c.args.len() > 1 { body(&mut w, &mut rest, long)? } else { Some(J::Null) };
            match g.up(g.which(&q.unwrap_or(J::Null)), &w) {
                Ok(_) => send(&mut w, "200 OK", "application/json", b"{\"success\":true}"),
                Err(e) => fail(&mut w, "503 Service Unavailable", &e),
            }
        }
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
            let (mut rest, mut which) = (rest, 0);
            if g.c.paint.is_some() || g.c.args.len() > 1 {
                // (read whole, to see what it asks for)
                if long > 256 << 20 {
                    return fail(&mut w, "413 Payload Too Large", "a request may take 256 MB");
                }
                let Some(q) = body(&mut w, &mut rest, long)? else { return Ok(()) };
                which = g.which(&q);
                if let Some((p, x)) = g.c.paint.as_ref().and_then(|p| Some((p, paint::want(q.get("messages").arr())?))) {
                    let proto = get("x-forwarded-proto").filter(|x| *x == "https").unwrap_or("http");
                    let at = format!("{proto}://{}", get("host").unwrap_or("127.0.0.1"));
                    return picture(g, w, p, &x, &at, q.get("stream").bool() == Some(true));
                }
            }
            let (port, _busy) = match g.up(which, &w) {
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
/// Makes a picture and answers as the engine would: a chat reply with a link to it; its steps come as thinking.
fn picture(g: &Gate, mut w: TcpStream, c: &paint::Conf, q: &paint::Want, at: &str, stream: bool) -> std::io::Result<()> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let whole = |kind: &str, part: &str, d: J, why: J| {
        let c = obj([("index", J::Num(0.0)), (part, d), ("finish_reason", why)]);
        let n = J::Num(0.0);
        let mut o = vec![("id", s(&format!("chatcmpl-{:x}", now.as_nanos()))), ("object", s(kind)), ("created", J::Num(now.as_secs() as f64))];
        o.extend([("model", s(serve::NAME)), ("choices", J::Arr(vec![c.clone()]))]);
        if *c.get("finish_reason") != J::Null {
            o.push(("usage", obj([("prompt_tokens", n.clone()), ("completion_tokens", n.clone()), ("total_tokens", n)])));
        }
        J::Obj(o.into_iter().map(|(k, v)| (k.to_string(), v)).collect()).text(false)
    };
    let chunk = |k: &str, t: &str| format!("data: {}\n\n", whole("chat.completion.chunk", "delta", obj([(k, s(t))]), J::Null));
    if stream {
        write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{CORS}Connection: close\r\n\r\n")?;
        w.write_all(chunk("role", "assistant").as_bytes())?;
        w.write_all(chunk("reasoning_content", if q.edit { "Editing the picture.\n" } else { "Making the picture.\n" }).as_bytes())?;
    }
    let r = {
        let Some(_k) = g.alone(&w) else { return Ok(()) };
        let (mut beat, mut stepped) = (Instant::now(), None::<Instant>);
        paint::make(c, q, &mut |step| {
            let t = match step {
                Some((a, b)) => {
                    // (the first step's time has the loading in it; turning the result into a picture takes about as long as a step)
                    let left = stepped.replace(Instant::now()).map(|t| t.elapsed().as_secs_f64() * (b - a.min(b) + 1) as f64);
                    let left = left.map_or(String::new(), |s| format!(", about {:.0} s left", (s / 5.0).ceil() * 5.0));
                    chunk("reasoning_content", &format!("Step {a} of {b}{left}\n"))
                }
                // (a comment line, so that nothing on the way takes the connection for dead)
                None if beat.elapsed().as_secs() >= 5 => ":\n\n".to_string(),
                None => return !serve::gone(&w),
            };
            beat = Instant::now();
            if stream { (&w).write_all(t.as_bytes()).is_ok() } else { !serve::gone(&w) }
        })
    };
    let m = match r {
        Ok(Some(m)) => format!("![picture]({at}/images/{}.png)\n\n{}", m.id, m.about),
        Ok(None) => return Ok(()),
        Err(e) if stream => {
            println!("no picture: {e}");
            let e = obj([("error", obj([("message", s(&e)), ("type", s("server_error"))]))]);
            return write!(w, "data: {}\n\n", e.text(false));
        }
        Err(e) => {
            println!("no picture: {e}");
            return fail(&mut w, "500 Internal Server Error", &e);
        }
    };
    if stream {
        let end = whole("chat.completion.chunk", "delta", obj([]), s("stop"));
        return write!(w, "{}data: {end}\n\ndata: [DONE]\n\n", chunk("content", &m));
    }
    let m = obj([("role", s("assistant")), ("content", s(&m))]);
    send(&mut w, "200 OK", "application/json", whole("chat.completion", "message", m, s("stop")).as_bytes())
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
        let c = Conf { host: "127.0.0.1".into(), port, keys: vec!["abc".into()], page: true, idle: Duration::ZERO, models: vec!["{\"object\":\"model\"}".into()], args: vec![vec![]], second: "", paint: None };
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
    /// Two models: both are listed, and a request goes to the second only by its name.
    #[test]
    fn two_models() {
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = l.local_addr().unwrap().port();
        let m = |n: &str| format!("{{\"id\":\"{n}\",\"object\":\"model\"}}");
        let c = Conf { host: "127.0.0.1".into(), port, keys: vec!["abc".into()], page: true, idle: Duration::ZERO, models: vec![m("a"), m("b-1")], args: vec![vec![], vec![]], second: "b-1", paint: None };
        let g = Arc::new(Gate { c, kid: Mutex::new(None), busy: AtomicUsize::new(0), last: Mutex::new(Instant::now()) });
        let is = |t: &str| g.which(&J::parse(t).unwrap());
        assert_eq!([is("{}"), is(r#"{"model":"a"}"#), is(r#"{"model":"B-1"}"#), is(r#"{"model":"b"}"#)], [0, 0, 1, 0]);
        let h = g.clone();
        std::thread::spawn(move || for s in l.incoming().flatten() { let _ = conn(&h, s); });
        let o = ask(port, "GET /v1/models HTTP/1.1\r\nX-Api-Key: abc\r\n\r\n");
        let q = J::parse(o.split_once("\r\n\r\n").unwrap().1).unwrap();
        let v: Vec<_> = q.get("data").arr().iter().map(|m| (m.get("id").str().unwrap(), m.get("status").get("value").str().unwrap())).collect();
        assert_eq!(v, [("a", "unloaded"), ("b-1", "unloaded")]);
    }
    /// page=off: / is not there, for anyone; the rest is as before.
    #[test]
    fn no_page() {
        let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = l.local_addr().unwrap().port();
        let c = Conf { host: "127.0.0.1".into(), port, keys: vec!["abc".into()], page: false, idle: Duration::ZERO, models: vec!["{\"object\":\"model\"}".into()], args: vec![vec![]], second: "", paint: None };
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
