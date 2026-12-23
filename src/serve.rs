//! An OpenAI-style HTTP server on this machine only, and its chat page. One reply is written at a time; others wait.
use crate::chat::{self, Bit, Live, Marks};
use crate::image::{self, Pixmap};
use crate::json::{J, obj, s};
use crate::load::Model;
use crate::run::{Conf, Runner, Stats};
use crate::tok::Tok;
use crate::vision::{self, CELL, Tower};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// What the server says of its model, and takes when a request names nothing.
pub struct About {
    pub name: &'static str,
    /// on the chat page
    pub title: &'static str,
    pub efforts: &'static [&'static str],
    pub top_k: f64,
    /// the size a picture is read at
    pub fit: fn(usize, usize, usize) -> (usize, usize),
    /// and what brings it to that size here, if that isn't the tower's own work
    pub size: Option<fn(&Pixmap, usize, usize) -> Pixmap>,
}
pub const NAME: &str = "qwen4-35b-a3b";
pub const QWEN: About = About { name: NAME, title: "Qwen4 35B", efforts: &["low", "high", "xhigh"], top_k: 20.0, fit: vision::fit, size: Some(Pixmap::resize) };
pub const NANO: About = About { name: "mistral-5-nano", title: "Mistral 5 Nano", efforts: &["low", "high", "xhigh"], top_k: 0.0, fit: nano_fit, size: None };
#[cfg(gpu)]
use crate::nano::eye::fit as nano_fit;
#[cfg(not(gpu))]
use vision::fit as nano_fit;
pub static ABOUT: std::sync::OnceLock<About> = std::sync::OnceLock::new();
fn about() -> &'static About {
    ABOUT.get_or_init(|| QWEN)
}
#[derive(Clone, Copy)]
pub struct Samp {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
}
pub struct Req {
    pub msgs: Vec<J>,
    pub pics: Vec<Pixmap>,
    pub tools: Vec<J>,
    pub effort: String,
    pub sp: Samp,
    pub seed: u64,
    pub max: usize,
    pub stop: Vec<String>,
    pub out: Sender<Ev>,
}
pub enum Ev {
    Think(String),
    Text(String),
    /// a call's name, then its arguments' JSON text in pieces
    Call(String),
    Args(String),
    /// the prompt's tokens, those kept from before, those read, and the seconds since the request
    Read(usize, usize, usize, f64),
    Done { why: &'static str, read: usize, kept: usize, wrote: usize, tr: f64, tw: f64, st: Stats },
    Fail(String),
}
/// A small random generator (splitmix64).
pub struct Rng(pub u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}
pub fn pick(l: &[f32], sp: &Samp, r: &mut Rng) -> u32 {
    let k = if sp.temp <= 0.0 { 1 } else if sp.top_k == 0 { 1000 } else { sp.top_k.min(1000) };
    // the k largest, by a threshold that rises as better ones come
    let mut c: Vec<(f32, u32)> = Vec::with_capacity(2 * k + 64);
    let mut th = f32::MIN;
    for (b, x) in l.chunks(64).enumerate() {
        if x.iter().fold(f32::MIN, |m, &v| m.max(v)) <= th {
            continue;
        }
        c.extend(x.iter().enumerate().filter(|(_, v)| **v > th).map(|(i, v)| (*v, (b * 64 + i) as u32)));
        if c.len() >= 2 * k {
            c.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            c.truncate(k);
            th = c[k - 1].0;
        }
    }
    c.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    c.truncate(k);
    if k == 1 {
        return c[0].1;
    }
    let m = c[0].0;
    let mut p: Vec<f32> = c.iter().map(|x| ((x.0 - m) / sp.temp).exp()).collect();
    let sum: f32 = p.iter().sum();
    let (mut n, mut acc) = (0, 0.0);
    while n < p.len() && (n == 0 || (acc < sp.top_p && p[n] >= sp.min_p)) {
        p[n] /= sum;
        acc += p[n];
        // min_p is relative to the best token, whose weight was 1
        n += 1;
    }
    let mut x = r.unit() * acc;
    for i in 0..n {
        x -= p[i];
        if x < 0.0 {
            return c[i].1;
        }
    }
    c[0].1
}

/// Takes requests, each connection in a thread of its own.
pub fn listen(ctx: usize, port: u16, most: usize) -> Receiver<Req> {
    let (tx, rx) = channel::<Req>();
    let l = TcpListener::bind(("127.0.0.1", port)).unwrap_or_else(|e| {
        eprintln!("port {port}: {e}");
        std::process::exit(1)
    });
    std::thread::spawn(move || {
        crate::sys::aside();
        for s in l.incoming().flatten() {
            let tx = tx.clone();
            std::thread::spawn(move || {
                let _ = conn(s, tx, ctx, most);
            });
        }
    });
    rx
}
/// `most`: the tokens a picture may have.
pub fn serve(md: &'static Model, tk: &Tok, c: Conf, ctx: usize, port: u16, tower: Option<Tower>, most: usize) {
    let most = if tower.is_some() { most } else { 0 };
    let mut r = Runner::new(md, ctx, c);
    r.tower = tower;
    let k = Marks::new(tk);
    let rx = listen(ctx, port, most);
    // the kernels' first use pages everything in
    r.prompt(&[k.start, k.end], &[], |_| true);
    println!("ready: http://127.0.0.1:{port} (chat page; API under /v1), context {ctx}, pictures {}", if most > 0 { "on" } else { "off" });
    while let Ok(q) = rx.recv() {
        reply(&mut r, tk, &k, q);
    }
}
fn reply(r: &mut Runner, tk: &Tok, k: &Marks, q: Req) {
    let t = Instant::now();
    let (np, size) = (q.pics.len(), q.pics.iter().map(|p| p.w * p.h / CELL / CELL).sum::<usize>());
    if size + 8 > r.st.cap {
        let _ = q.out.send(Ev::Fail(format!("the pictures have {size} tokens; the context holds {}", r.st.cap)));
        return;
    }
    let pics = r.see(q.pics);
    if np > 0 {
        println!("{np} pictures of {size} tokens in {:.2} s", t.elapsed().as_secs_f64());
    }
    let (mut p, keep) = chat::prompt(tk, k, &q.msgs, &pics, &q.tools, &q.effort);
    let mut thinking = q.effort != "off";
    p.push(k.think);
    if !thinking {
        p.push(k.unthink);
    }
    if p.len() + 8 > r.st.cap {
        let _ = q.out.send(Ev::Fail(format!("the prompt has {} tokens; the context holds {}", p.len(), r.st.cap)));
        return;
    }
    let (n, mut had) = (p.len(), None);
    let go = |at| q.out.send(Ev::Read(n, *had.get_or_insert(at), at, t.elapsed().as_secs_f64())).is_ok();
    let Some(kept) = r.prompt(&p, &keep, go) else { return };
    let tr = t.elapsed().as_secs_f64();
    let _ = q.out.send(Ev::Read(n, kept, n, tr));
    let t = Instant::now();
    r.stats = Stats::default();
    let mut rng = Rng(q.seed);
    let mut next = vec![pick(r.logits(0), &q.sp, &mut rng)];
    let (mut wrote, mut why) = (0, "stop");
    // bytes of a character not whole yet; text that may be the start of a stop string; a call being written
    let (mut part, mut held, mut call): (Vec<u8>, String, Option<Live>) = (vec![], String::new(), None);
    let mut called = false;
    let mut bits = vec![];
    let tell = |bits: &mut Vec<Bit>| {
        bits.drain(..).all(|b| q.out.send(match b { Bit::Name(n) => Ev::Call(n), Bit::Args(a) => Ev::Args(a) }).is_ok())
    };
    let longest = q.stop.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut v = vec![];
    'all: loop {
        for &id in &next {
            wrote += 1;
            if id == k.end || id == k.eot {
                break 'all;
            }
            let mut ok = true;
            if id == k.unthink {
                thinking = false;
            } else if id == k.call && call.is_none() {
                if !held.is_empty() {
                    let _ = q.out.send(Ev::Text(std::mem::take(&mut held)));
                }
                call = Some(Live::new(&q.tools));
            } else if let (true, Some(c)) = (id == k.uncall, &mut call) {
                if !c.name.is_empty() {
                    c.end(&mut bits);
                    called = true;
                    ok = tell(&mut bits);
                }
                call = None;
            } else {
                part.extend_from_slice(tk.bytes(id));
                // whole characters only
                let whole = match std::str::from_utf8(&part) {
                    Ok(_) => part.len(),
                    Err(e) if e.error_len().is_none() => e.valid_up_to(),
                    Err(_) => part.len(),
                };
                let x = String::from_utf8_lossy(&part[..whole]).into_owned();
                part.drain(..whole);
                if let Some(c) = &mut call {
                    if !c.feed(&x, &mut bits) || (thinking && !c.name.is_empty() && !c.known()) {
                        // no call after all: it is shown as it was written
                        let x = if c.name.is_empty() { std::mem::take(&mut c.buf) } else { format!("<function={}>", c.name) };
                        bits.clear();
                        call = None;
                        ok = q.out.send(if thinking { Ev::Think(x) } else { Ev::Text(x) }).is_ok();
                    } else {
                        // (a call ends the thinking; an empty event asks whether anyone is still listening)
                        thinking &= c.name.is_empty();
                        ok = if bits.is_empty() { q.out.send(Ev::Text(String::new())).is_ok() } else { tell(&mut bits) };
                    }
                } else if thinking {
                    ok = q.out.send(Ev::Think(x)).is_ok();
                } else if longest == 0 {
                    ok = q.out.send(Ev::Text(x)).is_ok();
                } else {
                    held += &x;
                    if let Some(i) = q.stop.iter().filter_map(|s| held.find(s.as_str())).min() {
                        held.truncate(i);
                        break 'all;
                    }
                    let mut n = held.len().saturating_sub(longest - 1);
                    while !held.is_char_boundary(n) {
                        n -= 1;
                    }
                    if n > 0 {
                        ok = q.out.send(Ev::Text(held.drain(..n).collect())).is_ok();
                    }
                }
            }
            if !ok {
                return;
            }
            if wrote >= q.max {
                why = "length";
                break 'all;
            }
        }
        if r.st.pos + 2 >= r.st.cap {
            why = "length";
            break;
        }
        r.write(*next.last().unwrap(), |l| pick(l, &q.sp, &mut rng), &mut v);
        std::mem::swap(&mut next, &mut v);
    }
    if !held.is_empty() {
        let _ = q.out.send(Ev::Text(held));
    }
    if let Some(c) = call.as_mut().filter(|c| !c.name.is_empty()) {
        // the reply ended inside a call: whole but for its marker, or cut off
        if c.whole() && why == "stop" {
            c.end(&mut bits);
            called = true;
            tell(&mut bits);
        } else {
            why = "length";
        }
    }
    let tw = t.elapsed().as_secs_f64();
    if called && why == "stop" {
        why = "tool_calls";
    }
    let n = p.len();
    println!(
        "read {} tokens ({kept} kept) in {tr:.2} s = {:.0} tok/s; wrote {wrote} in {tw:.2} s = {:.1} tok/s; {} of {} drafts right in {} passes; ms a pass: chain {:.1}, pass {:.1}, pick {:.1}, commit {:.1}, draft {:.1}",
        n, (n - kept) as f64 / tr, wrote as f64 / tw, r.stats.accepted, r.stats.drafted, r.stats.passes,
        r.stats.t[0] * 1e3 / r.stats.passes.max(1) as f64, r.stats.t[1] * 1e3 / r.stats.passes.max(1) as f64,
        r.stats.t[2] * 1e3 / r.stats.passes.max(1) as f64, r.stats.t[3] * 1e3 / r.stats.passes.max(1) as f64,
        r.stats.t[4] * 1e3 / r.stats.passes.max(1) as f64
    );
    let _ = q.out.send(Ev::Done { why, read: n, kept, wrote, tr, tw, st: r.stats });
}

fn send(w: &mut TcpStream, code: &str, ty: &str, b: &[u8]) -> std::io::Result<()> {
    write!(w, "HTTP/1.1 {code}\r\nContent-Type: {ty}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len())?;
    w.write_all(b)
}
fn page() -> String {
    let (a, p) = (about(), include_str!("page.html").replace(QWEN.title, about().title));
    if a.efforts.contains(&"medium") { p.replace("<option>low", "<option>low<option>medium") } else { p }
}
fn fail(w: &mut TcpStream, m: &str) -> std::io::Result<()> {
    let e = obj([("error", obj([("message", s(m)), ("type", s("invalid_request_error"))]))]);
    send(w, "400 Bad Request", "application/json", e.text(false).as_bytes())
}
/// What /v1/models says.
pub fn models(ctx: usize, most: usize) -> String {
    obj([("object", s("list")), ("data", J::Arr(vec![entry(about(), ctx, most)]))]).text(false)
}
/// One model of it.
pub fn entry(a: &About, ctx: usize, most: usize) -> J {
    // the same facts under the names different clients look for
    let (n, list) = (J::Num(ctx as f64), |x: &[&str]| J::Arr(x.iter().map(|x| s(x)).collect()));
    obj([
        ("id", s(a.name)),
        ("object", s("model")),
        ("owned_by", s("a16")),
        ("context_length", n.clone()),
        ("context_window", n.clone()),
        ("meta", obj([("n_ctx", n)])),
        ("input_modalities", list(if most > 0 { &["text", "image"] } else { &["text"] })),
        ("supports_reasoning", J::Bool(true)),
        ("reasoning_effort_levels", list(a.efforts)),
    ])
}
/// Whether the client hung up. (A reply that is not streamed writes nothing until its end, so nothing else would tell.)
pub fn gone(w: &TcpStream) -> bool {
    let _ = w.set_nonblocking(true);
    let g = matches!(w.peek(&mut [0]), Ok(0)) || w.take_error().is_ok_and(|e| e.is_some());
    let _ = w.set_nonblocking(false);
    g
}
/// The next event; None after the last, or once the client is gone: the model thread then stops at its next one.
fn next(rx: &Receiver<Ev>, w: &TcpStream) -> Option<Ev> {
    use std::sync::mpsc::RecvTimeoutError::Timeout;
    loop {
        match rx.recv_timeout(std::time::Duration::from_millis(250)) {
            Err(Timeout) if !gone(w) => {}
            e => return e.ok(),
        }
    }
}
fn conn(mut w: TcpStream, tx: Sender<Req>, ctx: usize, most: usize) -> std::io::Result<()> {
    w.set_nodelay(true)?;
    let mut r = BufReader::new(w.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut it = line.split_whitespace();
    let (method, path) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string());
    let (mut len, mut host, mut origin, mut json) = (0usize, String::new(), None, false);
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 || line.trim().is_empty() {
            break;
        }
        let Some((k, v)) = line.split_once(':') else { continue };
        match k.to_ascii_lowercase().as_str() {
            "content-length" => len = v.trim().parse().unwrap_or(0),
            "host" => host = v.trim().to_string(),
            "origin" => origin = Some(v.trim().to_string()),
            "content-type" => json = v.contains("json"),
            _ => {}
        }
    }
    // pages of other sites can't use the model: neither by name tricks (Host) nor directly (Origin)
    let local = |h: &str| matches!(h.rsplit_once(':').map_or(h, |x| x.0), "127.0.0.1" | "localhost");
    let from = origin.as_deref().is_none_or(|o| o.split_once("://").is_some_and(|x| local(x.1)));
    if !local(&host) || !from {
        return send(&mut w, "403 Forbidden", "text/plain", b"this server answers this machine only");
    }
    let path = path.split('?').next().unwrap_or("");
    match (method.as_str(), path) {
        ("GET", "/") => send(&mut w, "200 OK", "text/html; charset=utf-8", page().as_bytes()),
        ("GET", "/health") => send(&mut w, "200 OK", "application/json", b"{\"status\":\"ok\"}"),
        ("GET", "/v1/models") => {
            send(&mut w, "200 OK", "application/json", models(ctx, most).as_bytes())
        }
        ("POST", "/v1/chat/completions") => {
            if len > 64 << 20 || !json {
                return fail(&mut w, "send JSON (Content-Type: application/json), at most 64 MB");
            }
            let mut b = vec![0; len];
            r.read_exact(&mut b)?;
            let Some(q) = std::str::from_utf8(&b).ok().and_then(J::parse) else { return fail(&mut w, "not JSON") };
            chat_api(w, q, tx, most)
        }
        _ => send(&mut w, "404 Not Found", "text/plain", b"no such page"),
    }
}
/// A picture's bytes from its address (the data itself: this server opens no files and fetches nothing), as the tower
/// takes it.
fn picture(u: &str, most: usize) -> Result<Pixmap, String> {
    if most == 0 {
        return Err("this server was started without its vision file (mmproj=)".into());
    }
    let d = u.strip_prefix("data:").and_then(|u| u.split_once(";base64,"));
    let d = d.ok_or("a picture is sent as a data URL: data:image/png;base64,...")?.1;
    let p = image::decode(&image::base64(d).ok_or("a picture's base64 is broken")?)?;
    let (w, h) = (about().fit)(p.w, p.h, most);
    Ok(match about().size { Some(f) => f(&p, w, h), None => p })
}
fn chat_api(mut w: TcpStream, q: J, tx: Sender<Req>, most: usize) -> std::io::Result<()> {
    let msgs = q.get("messages").arr().to_vec();
    if msgs.is_empty() {
        return fail(&mut w, "messages is missing");
    }
    let known = ["text", "image_url", "image", "input_image"];
    let odd = |m: &J| m.get("content").arr().iter().any(|p| p.get("type").str().is_some_and(|t| !known.contains(&t)));
    if msgs.iter().any(odd) {
        return fail(&mut w, "this engine reads text and pictures only");
    }
    let pics = match chat::pictures(&msgs).iter().map(|u| picture(u, most)).collect::<Result<Vec<_>, _>>() {
        Ok(v) => v,
        Err(e) => return fail(&mut w, &e),
    };
    let f = |k: &str, d: f64| q.get(k).num().unwrap_or(d);
    let think = q.get("chat_template_kwargs").get("enable_thinking").bool();
    let effort = match (think, q.get("reasoning_effort").str()) {
        (Some(false), _) | (_, Some("off" | "none" | "minimal")) => "off",
        (_, Some("low")) => "low",
        (_, Some("medium")) if about().efforts.contains(&"medium") => "medium",
        (_, Some("xhigh" | "max")) => "xhigh",
        _ => "high",
    };
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let (out, rx) = channel();
    let max = q.get("max_completion_tokens").num().or(q.get("max_tokens").num()).filter(|&x| x >= 1.0);
    let stop = match q.get("stop") {
        J::Str(x) => vec![x.clone()],
        a => a.arr().iter().filter_map(|x| x.str().map(|x| x.to_string())).collect(),
    };
    let none = q.get("tool_choice").str() == Some("none");
    let req = Req {
        msgs,
        pics,
        tools: if none { vec![] } else { q.get("tools").arr().to_vec() },
        effort: effort.to_string(),
        sp: Samp {
            temp: f("temperature", 1.0) as f32,
            top_k: f("top_k", about().top_k).max(0.0) as usize,
            top_p: f("top_p", 0.95) as f32,
            min_p: f("min_p", 0.0) as f32,
        },
        seed: q.get("seed").num().map_or(now.as_nanos() as u64, |x| x as i64 as u64),
        max: max.map_or(usize::MAX, |x| x as usize),
        stop: stop.into_iter().filter(|x| !x.is_empty()).collect(),
        out,
    };
    if tx.send(req).is_err() {
        return send(&mut w, "503 Service Unavailable", "text/plain", b"stopping");
    }
    let id = format!("chatcmpl-{:x}", now.as_nanos());
    let head = |kind: &str| {
        vec![
            ("id".to_string(), s(&id)),
            ("object".to_string(), s(kind)),
            ("created".to_string(), J::Num(now.as_secs() as f64)),
            ("model".to_string(), s(about().name)),
        ]
    };
    let progress = q.get("return_progress").bool() == Some(true);
    if q.get("stream").bool() == Some(true) { stream(w, rx, &head, progress) } else { whole(w, rx, &head) }
}
fn call_json(i: usize, n: String, a: String) -> J {
    let f = obj([("name", J::Str(n)), ("arguments", J::Str(a))]);
    // an id of its own in the whole chat, not only in this reply
    let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    obj([("index", J::Num(i as f64)), ("id", s(&format!("call_{t:x}_{i}"))), ("type", s("function")), ("function", f)])
}
fn usage(read: usize, kept: usize, wrote: usize, tr: f64, tw: f64, st: Stats) -> [(String, J); 2] {
    let n = |x: usize| J::Num(x as f64);
    let r = |x: f64| J::Num((x * 10.0).round() / 10.0);
    let u = obj([
        ("prompt_tokens", n(read)),
        ("completion_tokens", n(wrote)),
        ("total_tokens", n(read + wrote)),
        ("prompt_tokens_details", obj([("cached_tokens", n(kept))])),
    ]);
    let t = obj([
        ("cache_n", n(kept)),
        ("prompt_n", n(read - kept)),
        ("predicted_n", n(wrote)),
        ("prompt_ms", r(tr * 1e3)),
        ("prompt_per_second", r((read - kept) as f64 / tr)),
        ("predicted_ms", r(tw * 1e3)),
        ("predicted_per_second", r(wrote as f64 / tw)),
        ("draft_n", n(st.drafted)),
        ("draft_n_accepted", n(st.accepted)),
    ]);
    [("usage".to_string(), u), ("timings".to_string(), t)]
}
fn stream(mut w: TcpStream, rx: Receiver<Ev>, head: &dyn Fn(&str) -> Vec<(String, J)>, progress: bool) -> std::io::Result<()> {
    write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
    let chunk = |d: J, why: J, more: Vec<(String, J)>| {
        let mut o = head("chat.completion.chunk");
        o.push(("choices".into(), J::Arr(vec![obj([("index", J::Num(0.0)), ("delta", d), ("finish_reason", why)])])));
        o.extend(more);
        format!("data: {}\n\n", J::Obj(o).text(false))
    };
    w.write_all(chunk(obj([("role", s("assistant"))]), J::Null, vec![]).as_bytes())?;
    let mut calls = 0;
    while let Some(e) = next(&rx, &w) {
        let x = match e {
            // (a comment line: fails once the client is gone)
            Ev::Text(x) | Ev::Think(x) if x.is_empty() => ":\n\n".to_string(),
            Ev::Text(x) => chunk(obj([("content", J::Str(x))]), J::Null, vec![]),
            Ev::Think(x) => chunk(obj([("reasoning_content", J::Str(x))]), J::Null, vec![]),
            Ev::Call(n) => {
                calls += 1;
                chunk(obj([("tool_calls", J::Arr(vec![call_json(calls - 1, n, String::new())]))]), J::Null, vec![])
            }
            Ev::Args(a) => {
                let c = obj([("index", J::Num(calls as f64 - 1.0)), ("function", obj([("arguments", J::Str(a))]))]);
                chunk(obj([("tool_calls", J::Arr(vec![c]))]), J::Null, vec![])
            }
            Ev::Read(..) if !progress => ":\n\n".to_string(),
            Ev::Read(total, cache, done, t) => {
                let n = |x: usize| J::Num(x as f64);
                let p = [("total", n(total)), ("cache", n(cache)), ("processed", n(done)), ("time_ms", J::Num((t * 1e3).round()))];
                let mut o = head("chat.completion.chunk");
                o.push(("choices".into(), J::Arr(vec![])));
                o.push(("prompt_progress".into(), obj(p)));
                format!("data: {}\n\n", J::Obj(o).text(false))
            }
            Ev::Done { why, read, kept, wrote, tr, tw, st } => {
                chunk(obj([]), s(why), usage(read, kept, wrote, tr, tw, st).into()) + "data: [DONE]\n\n"
            }
            Ev::Fail(m) => format!("data: {}\n\n", obj([("error", obj([("message", J::Str(m))]))]).text(false)),
        };
        w.write_all(x.as_bytes())?;
    }
    Ok(())
}
fn whole(mut w: TcpStream, rx: Receiver<Ev>, head: &dyn Fn(&str) -> Vec<(String, J)>) -> std::io::Result<()> {
    let (mut text, mut think, mut calls) = (String::new(), String::new(), Vec::<(String, String)>::new());
    while let Some(e) = next(&rx, &w) {
        if gone(&w) {
            return Ok(());
        }
        match e {
            Ev::Text(x) => text += &x,
            Ev::Think(x) => think += &x,
            Ev::Call(n) => calls.push((n, String::new())),
            Ev::Args(a) => calls.last_mut().unwrap().1 += &a,
            Ev::Read(..) => {}
            Ev::Fail(m) => return fail(&mut w, &m),
            Ev::Done { why, read, kept, wrote, tr, tw, st } => {
                let mut m = vec![("role".to_string(), s("assistant")), ("content".to_string(), s(text.trim_start()))];
                if !think.is_empty() {
                    m.push(("reasoning_content".into(), s(&think)));
                }
                if !calls.is_empty() {
                    m.push(("tool_calls".into(), J::Arr(std::mem::take(&mut calls).into_iter().enumerate().map(|(i, (n, a))| call_json(i, n, a)).collect())));
                }
                let mut o = head("chat.completion");
                let c = obj([("index", J::Num(0.0)), ("message", J::Obj(m)), ("finish_reason", s(why))]);
                o.push(("choices".into(), J::Arr(vec![c])));
                o.extend(usage(read, kept, wrote, tr, tw, st));
                return send(&mut w, "200 OK", "application/json", J::Obj(o).text(false).as_bytes());
            }
        }
    }
    send(&mut w, "500 Internal Server Error", "text/plain", b"the reply was cut off")
}
