//! Mistral 5 Nano's chat format, and its side of the server: a16 serve <gguf> peer=<address>:<port of `a16 nano-help`>.
use crate::chat::{self, W};
use crate::json::{J, obj, s};
use crate::image::Pixmap;
use crate::model::{CELLS, PIC};
use crate::nano::{Look, Model, eye::{self, Eye}, pair::{self, DRAFT, Pair}};
use crate::run::Stats;
use crate::serve::{self, Ev, Req, Rng, Samp, pick};
use crate::tok::Tok;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

const VOCAB: usize = crate::nano::VOCAB;

struct Marks {
    bos: u32, eos: u32, inst: u32, uninst: u32, system: u32, unsystem: u32, tools: u32, untools: u32, set: u32, unset: u32,
    call: u32, args: u32, id: u32, result: u32, unresult: u32, think: u32, unthink: u32, seen: u32,
}
impl Marks {
    fn new(t: &Tok) -> Marks {
        let m = |x: &str| t.marker(x);
        Marks {
            bos: m("<s>"), eos: m("</s>"), inst: m("[INST]"), uninst: m("[/INST]"), system: m("[SYSTEM_PROMPT]"), unsystem: m("[/SYSTEM_PROMPT]"),
            tools: m("[AVAILABLE_TOOLS]"), untools: m("[/AVAILABLE_TOOLS]"), set: m("[MODEL_SETTINGS]"), unset: m("[/MODEL_SETTINGS]"),
            call: m("[TOOL_CALLS]"), args: m("[ARGS]"), id: m("[CALL_ID]"), result: m("[TOOL_RESULTS]"), unresult: m("[/TOOL_RESULTS]"),
            think: m("[THINK]"), unthink: m("[/THINK]"), seen: m("[IMG_END]"),
        }
    }
}
/// The threads for experts: all cores but the one that drives the card, at most six.
pub fn threads() -> usize { (crate::pool::usual().0 - 1).clamp(1, 6) }
/// The file of the draft layer: next=, or one beside the model.
pub fn drafter(path: &str) -> Option<String> {
    if let Some(n) = crate::arg("next") { return Some(n).filter(|n| n != "off"); }
    let p = Path::new(path);
    let f: PathBuf = p.with_file_name(format!("mtp-{}", p.file_name()?.to_str()?));
    f.exists().then(|| f.to_str().unwrap().to_string())
}
/// The prompt, up to where the reply begins, and the places worth keeping the model's state at: before the first user turn, before the last one, and before
/// what JoltDesk adds to the last message only (`chat::NOTE`).
/// `pics`: each picture's first token id, and its count.
fn prompt(t: &Tok, k: &Marks, q: &Req, pics: &[(u32, usize)]) -> (Vec<u32>, Vec<usize>) {
    let (mut keep, mut turn) = (vec![], 0);
    let mut pics = pics.iter();
    let role = |m: &J| match m.get("role").str().unwrap_or("user") { "developer" => "system", "tool" => "tool", "system" => "system", "assistant" => "assistant", _ => "user" };
    let mut w = W { t, out: vec![k.bos], text: String::new() };
    let mut add = |w: &mut W, x: &str| {
        let Some(i) = x.rfind(chat::NOTE) else { w.s(x); return };
        let (a, b) = x.split_at(x[..i].trim_end_matches(['\n', '\r']).len());
        w.s(a).flush();
        // (a few tokens early, as in `chat::prompt`)
        let n = w.out.len();
        keep.push(if w.out[n.saturating_sub(4)..].iter().all(|&t| t < PIC) { n.saturating_sub(4) } else { n });
        w.s(b);
    };
    // a message's texts; `some`: whether text stands before them in the same turn
    let mut say = |w: &mut W, m: &J, some: &mut bool| {
        let mut sep = if *some { "\n\n" } else { "" };
        match m.get("content") {
            J::Arr(a) => for p in a {
                if chat::picture(m, p).is_some() {
                    let &(id, n) = pics.next().unwrap();
                    w.flush();
                    w.out.extend(id..id + n as u32);
                    w.m(k.seen);
                    (sep, *some) = ("", false);
                } else if let Some(x) = p.get("text").str().filter(|x| !x.is_empty()) { w.s(sep); add(w, x); sep = ""; *some = true; }
            },
            c => if let Some(x) = c.str().filter(|x| !x.is_empty()) { w.s(sep); add(w, x); *some = true; },
        }
    };
    let (mut told, mut some, mut start) = (false, false, 0);
    let mut calls: Vec<&J> = vec![];
    let mut results: Vec<&J> = vec![];
    for (i, m) in q.msgs.iter().enumerate() {
        let r = role(m);
        let first = i == 0 || role(&q.msgs[i - 1]) != r;
        let last = i + 1 == q.msgs.len() || role(&q.msgs[i + 1]) != r;
        if first || r == "system" { some = false; }
        match r {
            "system" => { w.m(k.system); say(&mut w, m, &mut some); w.m(k.unsystem); }
            "user" => {
                if !told {
                    told = true;
                    if !q.tools.is_empty() {
                        let v = q.tools.iter().map(|t| {
                            let f = if *t.get("function") != J::Null { t.get("function") } else { t };
                            let p = if *f.get("parameters") == J::Null { J::Obj(vec![]) } else { f.get("parameters").clone() };
                            obj([("type", s("function")), ("function", obj([("name", f.get("name").clone()), ("description", s(f.get("description").str().unwrap_or(""))), ("parameters", p)]))])
                        });
                        w.m(k.tools).s(&J::Arr(v.collect()).text(true)).m(k.untools);
                    }
                    let e = match &q.effort[..] { "off" | "low" => "low", "xhigh" => "max", _ => "high" };
                    w.m(k.set).s(&obj([("reasoning_effort", s(e))]).text(true)).m(k.unset);
                    start = w.out.len();
                }
                if first { w.flush(); turn = w.out.len(); w.m(k.inst); }
                say(&mut w, m, &mut some);
                if last { w.m(k.uninst); }
            }
            "assistant" => {
                let r = m.get("reasoning_content").str().or(m.get("reasoning").str()).unwrap_or("");
                if !r.is_empty() { w.m(k.think).s(r).m(k.unthink); some = false; }
                say(&mut w, m, &mut some);
                if first { calls.clear(); }
                calls.extend(m.get("tool_calls").arr());
                if last {
                    for c in &calls {
                        let f = c.get("function");
                        w.m(k.call).s(f.get("name").str().unwrap_or("")).m(k.args);
                        match f.get("arguments") { J::Str(a) if !a.is_empty() => { w.s(a); } J::Obj(o) if !o.is_empty() => { w.s(&f.get("arguments").text(true)); } _ => { w.s("{}"); } }
                    }
                    w.m(k.eos);
                }
            }
            _ => {
                results.push(m);
                if last {
                    // in the order of the calls, then any others
                    let id = |m: &J, x: &str| m.get(x).str().filter(|x| !x.is_empty()).map(String::from);
                    let ids: Vec<String> = calls.iter().filter_map(|c| id(c, "id")).collect();
                    let mut o: Vec<&J> = ids.iter().flat_map(|i| results.iter().copied().filter(|r| id(r, "tool_call_id").as_ref() == Some(i)).collect::<Vec<_>>()).collect();
                    o.extend(results.iter().copied().filter(|r| id(r, "tool_call_id").is_none_or(|i| !ids.contains(&i))));
                    for r in o { w.m(k.result); say(&mut w, r, &mut false); w.m(k.unresult); }
                    results.clear();
                    calls.clear();
                }
            }
        }
    }
    w.flush();
    keep.extend([start, turn]);
    keep.sort();
    keep.dedup();
    (w.out, keep)
}
/// `kept`: where the kept states stand, and their places; `same`: how much of the last prompt was as before;
/// `pics`: the numbers of the last pictures' rows, and what tells these apart; `cells`: how many a picture may have
struct Runner { p: Pair, look: Look, most: usize, st: Stats, draft: bool, eye: Option<Eye>, cells: usize, pics: Vec<(u32, u64)>, seen: u32, kept: Vec<(usize, usize)>, same: usize }
/// pictures kept from earlier requests
const PICS: usize = 8;
impl Runner {
    /// The token ids of these pictures' rows, the first of each and how many; reads those it does not know.
    fn see(&mut self, v: Vec<Pixmap>) -> Vec<(u32, usize)> {
        let now = v.len();
        let ids: Vec<(u32, usize)> = v.into_iter().map(|p| {
            let (to, mut h) = (eye::fit(p.w, p.h, self.cells), std::hash::DefaultHasher::new());
            (p.w, p.h, &p.rgb).hash(&mut h);
            let (n, of) = (eye::rows(to), h.finish());
            let id = self.pics.iter().find(|x| x.1 == of).map(|x| x.0).unwrap_or_else(|| {
                self.seen = (self.seen + 1) % ((u32::MAX - PIC) / CELLS);
                self.p.see(self.eye.as_ref().unwrap(), self.seen, &p, to);
                self.pics.push((self.seen, of));
                self.seen
            });
            (PIC + id * CELLS, n)
        }).collect();
        // (the oldest go, but none of this request's)
        while self.pics.len() > PICS.max(now) {
            let Some(i) = self.pics.iter().position(|x| !ids.iter().any(|i: &(u32, usize)| i.0 == PIC + x.0 * CELLS)) else { break };
            self.p.forget(self.pics.remove(i).0);
        }
        ids
    }
    fn row(&self, r: usize) -> &[f32] { unsafe { std::slice::from_raw_parts(self.p.logits().at(r * VOCAB), VOCAB) } }
    /// Reads what is new of the prompt; how much was there already. The states at the places `keep` and before its last token are kept.
    fn prompt(&mut self, t: &[u32], keep: &[usize], mut go: impl FnMut(usize) -> bool) -> Option<usize> {
        let same = self.p.hist.iter().zip(t).take_while(|(a, b)| a == b).count();
        let n = t.len();
        // (what comes after the common part is about to be overwritten)
        self.kept.retain(|k| k.0 <= same);
        self.same = same;
        let best = self.kept.iter().copied().filter(|k| k.0 < n).max();
        let had = match best {
            _ if same == self.p.hist.len() && same < n => same,
            Some((at, i)) => { self.p.rewind(i); at }
            None => { self.p.again(); self.kept.clear(); 0 }
        };
        let mut at = had;
        for &to in keep.iter().filter(|&&p| p > had && p + 1 < n).chain([&(n - 1)]) {
            while at < to {
                if !go(at) { return None; }
                let k = (to - at).min(crate::nano::MOST);
                self.p.forward(&t[at..at + k], &[]);
                at += k;
            }
            if self.kept.iter().any(|k| k.0 == to) { continue; }
            // the first is the one before the first user turn; after it, the oldest goes
            if self.kept.len() == pair::PLACES { self.kept.remove(1); }
            let i = (0..pair::PLACES).find(|i| self.kept.iter().all(|k| k.1 != *i)).unwrap();
            self.p.mark(i);
            self.kept.push((to, i));
        }
        self.p.forward(&t[n - 1..], &[0]);
        self.look = Look::new(t);
        Some(had)
    }
    /// After the token `t`: what follows it, one token or, with right guesses, more.
    fn write(&mut self, t: u32, sp: &Samp, rng: &mut Rng, out: &mut Vec<u32>) {
        out.clear();
        let t0 = Instant::now();
        let m = self.most.min(self.p.cap - self.p.pos - 1);
        let g = self.look.guess(m);
        let mut k = vec![t];
        k.extend(if !self.draft || g.len() >= 3 { g } else { self.p.draft(t, m) });
        let t1 = Instant::now();
        self.p.forward(&k, &(0..k.len()).collect::<Vec<_>>());
        let t2 = Instant::now();
        let mut a = 0;
        loop {
            let x = pick(self.row(a), sp, rng);
            out.push(x);
            self.look.push(x);
            a += 1;
            if a == k.len() || k[a] != x { break; }
        }
        self.look.told(k.len() - 1, a - 1);
        self.p.keep(k.len(), a);
        self.st.passes += 1;
        self.st.drafted += k.len() - 1;
        self.st.accepted += a - 1;
        for (i, d) in [t1 - t0, t2 - t1, t2.elapsed()].into_iter().enumerate() { self.st.t[i] += d.as_secs_f64(); }
    }
}
pub fn serve(path: &str, ctx: usize, port: u16) {
    let Some(to) = crate::arg("peer") else {
        eprintln!("this model takes two computers: start `a16 nano-help <gguf> at=<its address>:<port>` on the other, then give peer=<address>:<port> here");
        std::process::exit(1)
    };
    let num = |k: &str, d: usize| crate::arg(k).and_then(|s| s.parse().ok()).unwrap_or(d);
    let f = path.to_string();
    let tk = std::thread::spawn(move || Tok::new(&crate::gguf::Gguf::open(Path::new(&f))));
    let line = pair::reach(&to);
    let next = drafter(path);
    let file = crate::eye_file(Path::new(path));
    let most = if file.is_some() { num("most", 1024).clamp(64, eye::MOST) } else { 0 };
    let md: &'static Model = Box::leak(Box::new(Model::load(Path::new(path), num("ram", 0) * 1_000_000_000, 0, true, next.as_deref().map(Path::new))));
    let tk = tk.join().unwrap();
    let k = Marks::new(&tk);
    let _ = serve::ABOUT.set(serve::NANO);
    let p = Pair::call(md, path, line, ctx, num("pt", threads()));
    // (last: the launcher takes the open port for a loaded model)
    let eye = file.and_then(|f| Eye::open(&f).map_err(|e| eprintln!("no pictures: {e}")).ok());
    let rx = serve::listen(ctx, port, if eye.is_some() { most } else { 0 });
    let mut r = Runner { p, look: Look::new(&[]), most: num("draft", 3).min(DRAFT - 1), st: Stats::default(), draft: next.is_some(), eye, cells: most.max(1), pics: vec![], seen: 0, kept: vec![], same: 0 };
    println!("ready: http://127.0.0.1:{port} (chat page; API under /v1), context {ctx}, drafts {}, pictures {}", if r.draft { "on" } else { "off (no mtp- file beside the model)" }, if r.eye.is_some() { "on" } else { "off" });
    while let Ok(q) = rx.recv() {
        reply(&mut r, &tk, &k, q);
        r.p.save();
    }
}
#[derive(PartialEq)]
enum At { Text, Think, Name(String), Id(String), Args(bool) }
fn reply(r: &mut Runner, tk: &Tok, k: &Marks, mut q: Req) {
    let t = Instant::now();
    let v = std::mem::take(&mut q.pics);
    let (np, size) = (v.len(), v.iter().map(|p| eye::rows(eye::fit(p.w, p.h, r.cells))).sum::<usize>());
    if size + 8 > r.p.cap {
        let _ = q.out.send(Ev::Fail(format!("the pictures have {size} tokens; the context holds {}", r.p.cap)));
        return;
    }
    let pics = r.see(v);
    if np > 0 { println!("{np} pictures of {size} tokens in {:.2} s", t.elapsed().as_secs_f64()); }
    let (new, mut keep) = prompt(tk, k, &q, &pics);
    let was = new.len();
    let mut p = chat::again(tk, &r.p.hist, new);
    // (only what is before the new text can have been cut into more or fewer tokens)
    for x in &mut keep { *x = (*x + p.len()).saturating_sub(was); }
    if q.effort == "off" && q.tools.is_empty() { p.extend([k.think, k.unthink]); }
    let (n, cap) = (p.len(), r.p.cap);
    if n + 8 > cap {
        let _ = q.out.send(Ev::Fail(format!("the prompt has {n} tokens; the context holds {cap}")));
        return;
    }
    let mut had = None;
    let go = |at| q.out.send(Ev::Read(n, *had.get_or_insert(at), at, t.elapsed().as_secs_f64())).is_ok();
    let Some(kept) = r.prompt(&p, &keep, go) else { return };
    let tr = t.elapsed().as_secs_f64();
    let _ = q.out.send(Ev::Read(n, kept, n, tr));
    let t = Instant::now();
    r.st = Stats::default();
    let mut rng = Rng(q.seed);
    let mut next = vec![pick(r.row(0), &q.sp, &mut rng)];
    r.look.push(next[0]);
    let (mut wrote, mut why, mut called, mut at) = (0, "stop", false, At::Text);
    // bytes of a character not whole yet; text that may be the start of a stop string
    let (mut part, mut held): (Vec<u8>, String) = (vec![], String::new());
    let longest = q.stop.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut v = vec![];
    'all: loop {
        for &id in &next {
            wrote += 1;
            let mut ok = true;
            if id == k.eos || id == k.call || id == k.think || id == k.unthink {
                part.clear();
                if at == At::Args(false) { ok = q.out.send(Ev::Args("{}".into())).is_ok(); }
                at = if id == k.call && !q.tools.is_empty() { At::Name(String::new()) } else if id == k.think { At::Think } else { At::Text };
                if id == k.eos { break 'all; }
                if let (At::Name(_), false) = (&at, held.is_empty()) { let _ = q.out.send(Ev::Text(std::mem::take(&mut held))); }
            } else if id == k.id {
                if let At::Name(n) = &at { at = At::Id(n.clone()); }
            } else if id == k.args {
                if let At::Name(n) | At::Id(n) = &at {
                    ok = q.out.send(Ev::Call(n.trim().to_string())).is_ok();
                    called = true;
                    at = At::Args(false);
                }
            } else if tk.is_marker(id) {
                // (no text)
            } else {
                part.extend_from_slice(tk.bytes(id));
                // whole characters only
                let whole = match std::str::from_utf8(&part) { Err(e) if e.error_len().is_none() => e.valid_up_to(), _ => part.len() };
                let x = String::from_utf8_lossy(&part[..whole]).into_owned();
                part.drain(..whole);
                // (an empty event asks whether anyone is still listening)
                ok = match &mut at {
                    At::Think => q.out.send(Ev::Think(x)).is_ok(),
                    At::Name(n) => { *n += &x; q.out.send(Ev::Text(String::new())).is_ok() }
                    At::Id(_) => true,
                    At::Args(some) => { *some |= !x.is_empty(); q.out.send(Ev::Args(x)).is_ok() }
                    At::Text if longest == 0 => q.out.send(Ev::Text(x)).is_ok(),
                    At::Text => {
                        held += &x;
                        if let Some(i) = q.stop.iter().filter_map(|s| held.find(s.as_str())).min() { held.truncate(i); break 'all; }
                        let mut n = held.len().saturating_sub(longest - 1);
                        while !held.is_char_boundary(n) { n -= 1; }
                        q.out.send(Ev::Text(held.drain(..n).collect())).is_ok()
                    }
                };
            }
            if !ok { return; }
            if wrote >= q.max { why = "length"; break 'all; }
        }
        if r.p.pos + 2 >= cap { why = "length"; break; }
        r.write(*next.last().unwrap(), &q.sp, &mut rng, &mut v);
        std::mem::swap(&mut next, &mut v);
    }
    if !held.is_empty() { let _ = q.out.send(Ev::Text(held)); }
    let tw = t.elapsed().as_secs_f64();
    if called && why == "stop" { why = "tool_calls"; }
    let st = r.st;
    let ms = |i: usize| st.t[i] * 1e3 / st.passes.max(1) as f64;
    println!(
        "read {n} tokens ({kept} kept, {} as before) in {tr:.2} s = {:.0} tok/s; wrote {wrote} in {tw:.2} s = {:.1} tok/s; {} of {} drafts right in {} passes; ms a pass: draft {:.1}, pass {:.1}, pick {:.1}",
        r.same, (n - kept) as f64 / tr, wrote as f64 / tw, st.accepted, st.drafted, st.passes, ms(0), ms(1), ms(2)
    );
    let _ = q.out.send(Ev::Done { why, read: n, kept, wrote, tr, tw, st });
}
