//! Muse Glimmer 1.5's chat format, and its side of the server. Every message names whom it is for: the model itself
//! (its thinking), a tool, or the user.
use crate::chat::{self, Bit, Live, Tags, W};
use crate::glimeye::{self, CELL};
use crate::glimmer::Model;
use crate::glimrun::{self, Runner};
use crate::json::{J, s};
use crate::run::Stats;
use crate::serve::{self, About, Ev, Req, Rng, pick};
use crate::tok::Tok;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const TAGS: Tags = Tags {
    wrap: "<atem:function_calls>",
    call: ["<atem:invoke name=\"", "\">"],
    arg: ["<atem:parameter name=\"", "\">"],
    unarg: "</atem:parameter>",
    uncall: "</atem:invoke>",
    lines: false,
};
const TOOLS_HEAD: &str = "In this environment you have access to a set of tools you can use to answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\nString and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\nHere are the functions available in JSONSchema format:\n// Tool metadata\n";
const TOOLS_TAIL: &str = "\n\nHere's an example of how to call a function in the tool set:\n(If the tool namespace is not specified, invoke the function directly as `example_function_name` rather than `example_tool_name.example_function_name`)\n\nto=example_tool_name.example_function_name\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name.example_function_name\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

struct Marks {
    bos: u32,
    eos: u32,
    start: u32,
    message: u32,
    eom: u32,
    eot: u32,
}
impl Marks {
    fn new(t: &Tok) -> Marks {
        let m = |x: &str| t.marker(x);
        Marks { bos: 200000, eos: 200001, start: m("<|start|>"), message: m("<|message|>"), eom: m("<|eom|>"), eot: m("<|eot|>") }
    }
}
/// Today as YYYY-MM-DD (UTC).
fn today() -> String {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as i64 / 86400;
    date(d)
}
fn date(days: i64) -> String {
    // (years that begin in March, in eras of 400)
    let z = days + 719468;
    let (era, doe) = (z.div_euclid(146097), z.rem_euclid(146097));
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    format!("{:04}-{m:02}-{d:02}", yoe + era * 400 + (m <= 2) as i64)
}
fn func(t: &J) -> &J {
    if *t.get("function") != J::Null { t.get("function") } else { t }
}
/// What every first system message ends with: how hard to think, the tools, and whom messages may be for.
fn extras(w: &mut W, tools: &[J], effort: Option<&str>) {
    if let Some(e) = effort {
        w.s("\n\nReasoning strength: ").s(e).s(".");
    }
    let mut spaces: Vec<&str> = vec![];
    for t in tools {
        let n = func(t).get("name").str().unwrap_or("").split('.').next().unwrap();
        if !spaces.contains(&n) {
            spaces.push(n);
        }
    }
    if !tools.is_empty() {
        w.s("\n\n").s(TOOLS_HEAD);
        for n in &spaces {
            w.s(&format!("{{\"name\": {}, \"description\": \"\"}}\n", s(n).text(true)));
        }
        w.s("// Function schemas");
        for t in tools {
            let f = func(t);
            let d = s(f.get("description").str().unwrap_or(""));
            w.s(&format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", f.get("name").text(true), d.text(true), f.get("parameters").text(true)));
        }
        w.s(TOOLS_TAIL);
    }
    w.s("\n\n# Valid recipients: \"self\"");
    for n in &spaces {
        w.s(&format!(", \"{n}.*\""));
    }
    w.s(", \"user\".");
}
/// The prompt, up to the header of the reply. `pics`: each picture's first token id, and its count.
fn prompt(t: &Tok, k: &Marks, q: &Req, pics: &[(u32, usize)]) -> Vec<u32> {
    let effort = if q.effort == "off" { "low" } else { &q.effort };
    let mut pics = pics.iter();
    let mut w = W { t, out: vec![k.bos], text: String::new() };
    let role = |m: &J| match m.get("role").str().unwrap_or("user") {
        "developer" => "system".to_string(),
        r => r.to_string(),
    };
    let mut told = false;
    if !q.msgs.iter().any(|m| role(m) == "system") {
        w.m(k.start).s("system").m(k.message).s("You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\nCurrent date: ").s(&today()).s(".");
        extras(&mut w, &q.tools, Some(effort));
        w.m(k.eot);
        told = true;
    }
    for (i, m) in q.msgs.iter().enumerate() {
        let mut say = |w: &mut W| match m.get("content") {
            J::Arr(a) => {
                for p in a {
                    if chat::picture(m, p).is_some() {
                        let &(id, n) = pics.next().unwrap();
                        w.m(t.marker("<|image_start|>"));
                        w.out.extend(id..id + n as u32);
                        w.m(t.marker("<|image_end|>"));
                    } else {
                        w.s(p.get("text").str().unwrap_or(""));
                    }
                }
            }
            _ => {
                w.s(&chat::body(m));
            }
        };
        match &role(m)[..] {
            "system" => {
                let x = chat::body(m).replace("Reasoning effort", "Reasoning strength").replace("Reasoning Effort", "Reasoning Strength");
                let x = x.replace("reasoning effort", "reasoning strength").replace("REASONING EFFORT", "REASONING STRENGTH");
                w.m(k.start).s("system").m(k.message).s(&x);
                if !told {
                    let said = x.to_lowercase().contains("reasoning strength");
                    extras(&mut w, &q.tools, Some(effort).filter(|_| !said));
                    told = true;
                }
                w.m(k.eot);
            }
            "tool" => {
                let id = m.get("tool_call_id").str().unwrap_or("");
                let calls = q.msgs[..i].iter().flat_map(|m| m.get("tool_calls").arr());
                let from = calls.filter(|c| c.get("id").str() == Some(id)).last().and_then(|c| c.get("function").get("name").str());
                let n = m.get("name").str().or(from).unwrap_or(id);
                w.m(k.start).s("tool ").s(n).m(k.message).s("<tool_output name=\"").s(n).s("\">\n");
                say(&mut w);
                w.s("\n</tool_output>").m(k.eot);
            }
            "assistant" => {
                let r = m.get("reasoning_content").str().or(m.get("reasoning").str()).unwrap_or("");
                if !r.is_empty() {
                    w.m(k.start).s("assistant to=self").m(k.message).s(r).m(k.eom);
                }
                let (x, calls) = (chat::body(m), m.get("tool_calls").arr());
                if calls.is_empty() || !x.trim().is_empty() {
                    w.m(k.start).s("assistant to=user").m(k.message).s(&x).m(if calls.is_empty() { k.eot } else { k.eom });
                }
                for (i, c) in calls.iter().enumerate() {
                    let f = c.get("function");
                    let n = f.get("name").str().unwrap_or("");
                    // as the model writes it: a tool is its own namespace
                    let n = &if n.contains('.') { n.to_string() } else { format!("{n}.{n}") };
                    w.m(k.start).s("assistant to=").s(n).m(k.message).s(TAGS.wrap).s("\n").s(TAGS.call[0]).s(n).s("\">\n");
                    let a = match f.get("arguments") {
                        J::Str(a) => J::parse(a).unwrap_or(J::Null),
                        a => a.clone(),
                    };
                    if let J::Obj(o) = a {
                        for (n, v) in o {
                            let v = if let J::Str(x) = v { x } else { v.text(true) };
                            w.s(TAGS.arg[0]).s(&n).s("\">").s(&v).s(TAGS.unarg).s("\n");
                        }
                    }
                    w.s("</atem:invoke>\n</atem:function_calls>").m(if i + 1 < calls.len() { k.eom } else { k.eot });
                }
            }
            _ => {
                w.m(k.start).s("user").m(k.message);
                say(&mut w);
                w.m(k.eot);
            }
        }
    }
    w.m(k.start).s("assistant").flush();
    w.out
}
pub fn serve(path: &Path, ctx: usize, port: u16, most: usize) {
    let p = path.to_path_buf();
    let tk = std::thread::spawn(move || Tok::new(&crate::gguf::Gguf::open(&p)));
    let md = Model::load(path);
    let dr = glimrun::drafter(path);
    let mut r = Runner::new(md, dr.as_deref(), ctx, glimrun::conf());
    let tk = tk.join().unwrap();
    let k = Marks::new(&tk);
    let _ = serve::ABOUT.set(About { name: "muse-glimmer-1.5-30b", title: "Muse Glimmer 1.5", efforts: &["low", "medium", "high", "xhigh"], top_k: 64.0, fit: glimeye::fit });
    let file = crate::arg("mmproj").map(Into::into).or_else(|| glimrun::beside(path, "mmproj"));
    r.eye = file.filter(|f| f.as_os_str() != "off").map(|f: std::path::PathBuf| glimeye::Tower::open(&f).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    }));
    let most = if r.eye.is_some() { most } else { 0 };
    let rx = serve::listen(ctx, port, most);
    // the kernels' first use pages everything in
    r.prompt(&[k.bos, k.start], |_| true);
    r.write(k.start, |_| k.eot, &mut vec![]);
    println!("ready: http://127.0.0.1:{port} (chat page; API under /v1), context {ctx}, pictures {}, drafter {}", if most > 0 { "on" } else { "off" }, if r.dr.is_some() { "on" } else { "off" });
    while let Ok(q) = rx.recv() {
        reply(&mut r, &tk, &k, q);
    }
}
/// Whom the message being written is for.
enum To<'a> {
    /// its header is not whole yet
    Head(String),
    Me,
    User,
    Tool(Live<'a>),
    Nobody,
}
/// The new prompt, but where it has the same text as the tokens read already, those tokens: the model does not always
/// write a text the way the tokenizer cuts it, and its replies come back as text. Markers and pictures must be the same.
fn again(tk: &Tok, old: &[u32], new: Vec<u32>) -> Vec<u32> {
    let d = old.iter().zip(&new).take_while(|(a, b)| a == b).count();
    if d == old.len() || d == new.len() {
        return new;
    }
    // each token as bytes, a marker or a picture as one value above them; and where each token ends
    let flat = |v: &[u32]| {
        let (mut x, mut ends) = (vec![], vec![]);
        for &t in v {
            match tk.bytes(t) {
                b if !b.is_empty() && !tk.is_marker(t) => x.extend(b.iter().map(|&c| c as u64)),
                _ => x.push(256 + t as u64),
            }
            ends.push(x.len());
        }
        (x, ends)
    };
    let ((a, ea), (b, eb)) = (flat(&old[d..]), flat(&new[d..]));
    let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    // the last place both cut a token, within the same text
    let (mut i, mut j, mut best) = (0, 0, (0, 0));
    while i < ea.len() && j < eb.len() && ea[i].min(eb[j]) <= same {
        if ea[i] == eb[j] {
            best = (i + 1, j + 1);
            (i, j) = (i + 1, j + 1);
        } else if ea[i] < eb[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    if best.0 == 0 {
        return new;
    }
    let mut p = old[..d + best.0].to_vec();
    p.extend_from_slice(&new[d + best.1..]);
    p
}
fn reply(r: &mut Runner, tk: &Tok, k: &Marks, mut q: Req) {
    let t = Instant::now();
    let (np, size) = (q.pics.len(), q.pics.iter().map(|p| p.w * p.h / CELL / CELL).sum::<usize>());
    if size + 8 > r.st.cap {
        let _ = q.out.send(Ev::Fail(format!("the pictures have {size} tokens; the context holds {}", r.st.cap)));
        return;
    }
    let pics = r.see(std::mem::take(&mut q.pics));
    if np > 0 {
        println!("{np} pictures of {size} tokens in {:.2} s", t.elapsed().as_secs_f64());
    }
    let mut p = prompt(tk, k, &q, &pics);
    p = again(tk, &r.st.toks[..r.st.pos], p);
    let mut to = To::Head(String::new());
    if q.effort == "off" && q.tools.is_empty() {
        tk.encode(" to=user", &mut p);
        p.push(k.message);
        to = To::User;
    }
    if p.len() + 8 > r.st.cap {
        let _ = q.out.send(Ev::Fail(format!("the prompt has {} tokens; the context holds {}", p.len(), r.st.cap)));
        return;
    }
    let (n, mut had) = (p.len(), None);
    let go = |at| q.out.send(Ev::Read(n, *had.get_or_insert(at), at, t.elapsed().as_secs_f64())).is_ok();
    let Some(kept) = r.prompt(&p, go) else { return };
    let tr = t.elapsed().as_secs_f64();
    let _ = q.out.send(Ev::Read(n, kept, n, tr));
    let t = Instant::now();
    r.stats = Stats::default();
    let mut rng = Rng(q.seed);
    let mut next = vec![pick(r.logits(0), &q.sp, &mut rng)];
    let (mut wrote, mut why) = (0, "stop");
    // bytes of a character not whole yet; text that may be the start of a stop string
    let (mut part, mut held): (Vec<u8>, String) = (vec![], String::new());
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
            let ends = id == k.eot || id == k.eos;
            let mut ok = true;
            if ends || id == k.eom || id == k.start {
                part.clear();
                if let To::Tool(c) = &mut to {
                    if !c.name.is_empty() && !c.done() {
                        c.end(&mut bits);
                        called = true;
                        ok = tell(&mut bits);
                    }
                }
                if ends {
                    break 'all;
                }
                to = if id == k.start { To::Head(String::new()) } else { To::Nobody };
            } else if id == k.message {
                if let To::Head(h) = &to {
                    let name = h.split_once("to=").map_or("user", |x| x.1.split_whitespace().next().unwrap_or("user"));
                    to = match name {
                        "self" => To::Me,
                        "user" => To::User,
                        _ if q.tools.is_empty() => To::User,
                        _ => To::Tool(Live::of(&q.tools, &TAGS)),
                    };
                }
            } else {
                part.extend_from_slice(tk.bytes(id));
                // whole characters only
                let whole = match std::str::from_utf8(&part) {
                    Err(e) if e.error_len().is_none() => e.valid_up_to(),
                    _ => part.len(),
                };
                let x = String::from_utf8_lossy(&part[..whole]).into_owned();
                part.drain(..whole);
                // (an empty event asks whether anyone is still listening)
                match &mut to {
                    To::Head(h) => {
                        *h += &x;
                        ok = q.out.send(Ev::Text(String::new())).is_ok();
                    }
                    To::Nobody => {}
                    To::Me => ok = q.out.send(Ev::Think(x)).is_ok(),
                    To::User if longest == 0 => ok = q.out.send(Ev::Text(x)).is_ok(),
                    To::User => {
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
                    To::Tool(c) => {
                        let mut x = x;
                        loop {
                            if !c.feed(&x, &mut bits) {
                                // no call after all: it is shown as it was written
                                let x = std::mem::take(&mut c.buf);
                                ok = q.out.send(Ev::Text(x)).is_ok();
                                to = To::User;
                                break;
                            }
                            if !c.done() {
                                break;
                            }
                            c.end(&mut bits);
                            called = true;
                            // another may follow in the same message
                            x = std::mem::take(&mut c.buf);
                            match x.find(TAGS.call[0]) {
                                Some(i) => x.drain(..i),
                                None => {
                                    to = To::Nobody;
                                    break;
                                }
                            };
                            *c = Live::of(&q.tools, &TAGS);
                        }
                        ok &= if bits.is_empty() { q.out.send(Ev::Text(String::new())).is_ok() } else { tell(&mut bits) };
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
    let tw = t.elapsed().as_secs_f64();
    if called && why == "stop" {
        why = "tool_calls";
    }
    let st = r.stats;
    let ms = |i: usize| st.t[i] * 1e3 / st.passes.max(1) as f64;
    println!(
        "read {n} tokens ({kept} kept) in {tr:.2} s = {:.0} tok/s; wrote {wrote} in {tw:.2} s = {:.1} tok/s; {} of {} drafts right in {} passes; ms a pass: draft {:.1}, pass {:.1}, pick {:.1}, keep {:.1}, feed {:.1}",
        (n - kept) as f64 / tr, wrote as f64 / tw, st.accepted, st.drafted, st.passes, ms(0), ms(1), ms(2), ms(3), ms(4)
    );
    let _ = q.out.send(Ev::Done { why, read: n, kept, wrote, tr, tw, st });
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dates() {
        assert_eq!((date(0), date(19782), date(20807)), ("1970-01-01".into(), "2024-02-29".into(), "2026-12-20".into()));
    }
    #[test]
    fn two_calls_in_one_message() {
        let x = "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"a\">\nx \"y\"\n</atem:parameter>\n<atem:parameter name=\"n\">3</atem:parameter>\n</atem:invoke>\n<atem:invoke name=\"g\">\n</atem:invoke>\n</atem:function_calls>";
        let tools = J::parse(r#"[{"function":{"name":"f","parameters":{"properties":{"a":{"type":"string"},"n":{"type":"integer"}}}}}]"#).unwrap();
        for step in 1..x.len() {
            let (mut l, mut out) = (Live::of(tools.arr(), &TAGS), vec![]);
            for c in x.as_bytes().chunks(step) {
                assert!(l.feed(std::str::from_utf8(c).unwrap(), &mut out));
            }
            assert!(l.done() && l.buf.contains("name=\"g\""));
            l.end(&mut out);
            let args: String = out.iter().filter_map(|b| if let Bit::Args(a) = b { Some(a.as_str()) } else { None }).collect();
            assert_eq!(args, r#"{"a":"\nx \"y\"\n","n":3}"#);
        }
    }
}
