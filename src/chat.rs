//! Qwen4's chat format: the messages as tokens, and the calls a reply makes.
use crate::json::{J, obj, s};
use crate::model::PIC;
use crate::tok::Tok;

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

/// What JoltDesk adds to the last message only: the note is gone from it in the next request.
pub const NOTE: &str = "<bolt_permission_state>";

pub struct Marks {
    pub start: u32,
    pub end: u32,
    pub eot: u32,
    pub think: u32,
    pub unthink: u32,
    pub call: u32,
    pub uncall: u32,
    pub see: u32,
    pub unsee: u32,
}
impl Marks {
    pub fn new(t: &Tok) -> Marks {
        let m = |x: &str| t.marker(x);
        Marks {
            start: m("<|im_start|>"),
            end: m("<|im_end|>"),
            eot: m("<|endoftext|>"),
            think: m("<think>"),
            unthink: m("</think>"),
            call: m("<tool_call>"),
            uncall: m("</tool_call>"),
            see: m("<|vision_start|>"),
            unsee: m("<|vision_end|>"),
        }
    }
}
/// Text joined between markers, so that words are cut as in the whole prompt.
pub struct W<'a> {
    pub t: &'a Tok,
    pub out: Vec<u32>,
    pub text: String,
}
impl W<'_> {
    pub fn s(&mut self, x: &str) -> &mut Self {
        self.text += x;
        self
    }
    pub fn flush(&mut self) {
        self.t.encode(&std::mem::take(&mut self.text), &mut self.out);
    }
    pub fn m(&mut self, id: u32) -> &mut Self {
        self.flush();
        self.out.push(id);
        self
    }
}
/// The new prompt, but where it has the same text as the tokens read already, those tokens: the model does not always
/// write a text the way the tokenizer cuts it, and its replies come back as text. Markers and pictures must be the same.
#[cfg(any(gpu, target_arch = "aarch64"))]
pub fn again(tk: &Tok, old: &[u32], new: Vec<u32>) -> Vec<u32> {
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
/// A part that is a picture: its address. (A reply's parts are text only.)
pub fn picture<'a>(m: &J, part: &'a J) -> Option<&'a str> {
    let u = part.get("image_url");
    let is = matches!(part.get("type").str(), Some("image_url" | "image" | "input_image"));
    if !is || m.get("role").str() == Some("assistant") {
        return None;
    }
    u.str().or(u.get("url").str()).or(part.get("image").str()).or(Some(""))
}
/// The addresses of the messages' pictures, in the order `prompt` takes them.
pub fn pictures(msgs: &[J]) -> Vec<String> {
    let f = |m: &J| m.get("content").arr().iter().filter_map(|p| picture(m, p).map(String::from)).collect::<Vec<_>>();
    msgs.iter().flat_map(f).collect()
}
pub fn body(m: &J) -> String {
    match m.get("content") {
        J::Str(x) => x.clone(),
        J::Arr(a) => a.iter().filter_map(|p| p.get("text").str()).collect(),
        _ => String::new(),
    }
}
/// The prompt up to the assistant's header, and the places worth keeping the model's state at: after the opening
/// system turns, and the end (the reply's opener is not in it). `pics`: each picture's first token id, and its count.
pub fn prompt(
    t: &Tok,
    k: &Marks,
    msgs: &[J],
    pics: &[(u32, usize)],
    tools: &[J],
    effort: &str,
) -> (Vec<u32>, Vec<usize>) {
    let mut pics = pics.iter();
    let mut w = W { t, out: vec![], text: String::new() };
    w.m(k.start).s("system\nReasoning effort is set to ").s(effort).s(".");
    if !tools.is_empty() {
        w.s("\n\n").s(TOOLS_HEAD);
        for t in tools {
            let f = if *t.get("function") != J::Null {
                t.text(true)
            } else {
                obj([("type", s("function")), ("function", t.clone())]).text(true)
            };
            w.s(&f).s("\n");
        }
        // the example's markers are written as markers, as the model's own template has them
        for (i, x) in TOOLS_TAIL.split("<tool_call>").enumerate() {
            if i > 0 {
                w.m(k.call);
            }
            match x.split_once("</tool_call>") {
                Some((a, b)) => w.s(a).m(k.uncall).s(b),
                None => w.s(x),
            };
        }
    }
    w.m(k.end).s("\n");
    let mut keep = vec![];
    for m in msgs {
        let role = match m.get("role").str().unwrap_or("user") {
            "developer" => "system",
            r => r,
        };
        if role != "system" && keep.is_empty() {
            w.flush();
            keep.push(w.out.len());
        }
        w.m(k.start);
        let mut add = |w: &mut W, x: &str| {
            let Some(i) = x.rfind(NOTE) else {
                w.s(x);
                return;
            };
            let (a, b) = x.split_at(x[..i].trim_end_matches(['\n', '\r']).len());
            w.s(a).flush();
            // a few tokens early: the last ones may be cut differently once something else follows
            let n = w.out.len();
            let back = w.out[n.saturating_sub(4)..].iter().all(|&t| t < PIC);
            keep.push(if back { n.saturating_sub(4) } else { n });
            w.s(b);
        };
        let mut say = |w: &mut W| match m.get("content") {
            J::Arr(a) => {
                for p in a {
                    if picture(m, p).is_some() {
                        let &(id, n) = pics.next().unwrap();
                        w.m(k.see);
                        w.out.extend(id..id + n as u32);
                        w.m(k.unsee);
                    } else {
                        add(w, p.get("text").str().unwrap_or(""));
                    }
                }
            }
            _ => add(w, &body(m)),
        };
        match role {
            "assistant" => {
                let r = m.get("reasoning_content").str().or(m.get("reasoning").str()).unwrap_or("");
                w.s("assistant\n").m(k.think).s(r.trim()).m(k.unthink).s(body(m).trim());
                for c in m.get("tool_calls").arr() {
                    let f = c.get("function");
                    w.m(k.call).s("\n<function=").s(f.get("name").str().unwrap_or("")).s(">\n");
                    let a = match f.get("arguments") {
                        J::Str(a) => J::parse(a).unwrap_or(J::Null),
                        a => a.clone(),
                    };
                    if let J::Obj(o) = a {
                        for (n, v) in o {
                            let v = if let J::Str(x) = v { x } else { v.text(true) };
                            w.s("<parameter=").s(&n).s(">\n").s(&v).s("\n</parameter>\n");
                        }
                    }
                    w.s("</function>\n").m(k.uncall);
                }
            }
            "tool" => {
                w.s("tool\n");
                say(&mut w);
                w.s("\n");
            }
            _ => {
                w.s(role).s("\n");
                say(&mut w);
            }
        }
        w.m(k.end).s("\n");
    }
    w.m(k.start).s("assistant\n").flush();
    keep.push(w.out.len());
    keep.sort();
    keep.dedup();
    (w.out, keep)
}
/// A piece of a call, as the API streams it.
#[derive(Debug, PartialEq)]
pub enum Bit {
    Name(String),
    /// the next part of the arguments' JSON text
    Args(String),
}
/// How a format writes a call.
pub struct Tags {
    /// before the calls, if anything
    pub wrap: &'static str,
    pub call: [&'static str; 2],
    pub arg: [&'static str; 2],
    pub unarg: &'static str,
    /// after a call, if several may follow each other
    pub uncall: &'static str,
    /// whether a value stands on lines of its own
    pub lines: bool,
}
pub const QWEN: Tags = Tags { wrap: "", call: ["<function=", ">"], arg: ["<parameter=", ">"], unarg: "</parameter>", uncall: "", lines: true };
enum At {
    Head,
    /// the call is whole; what follows it is in `buf`
    Done,
    Between,
    /// inside a text value; whether it has just begun
    Text(bool),
    Value,
}
/// A call being written: turns what stands between its markers into a name and JSON arguments as it comes, so that a
/// client sees a long file while it is written.
pub struct Live<'a> {
    tools: &'a [J],
    /// what is not passed on yet
    pub buf: String,
    pub name: String,
    at: At,
    args: usize,
    f: &'static Tags,
}
fn inner(x: &str) -> String {
    let q = s(x).text(false);
    q[1..q.len() - 1].to_string()
}
impl<'a> Live<'a> {
    pub fn new(tools: &'a [J]) -> Live<'a> {
        Live::of(tools, &QWEN)
    }
    pub fn of(tools: &'a [J], f: &'static Tags) -> Live<'a> {
        Live { tools, buf: String::new(), name: String::new(), at: At::Head, args: 0, f }
    }
    pub fn done(&self) -> bool {
        matches!(self.at, At::Done)
    }
    fn tool(&self) -> Option<&'a J> {
        let f = self.tools.iter().map(|t| if *t.get("function") != J::Null { t.get("function") } else { t });
        f.clone().find(|f| f.get("name").str() == Some(&self.name))
    }
    pub fn known(&self) -> bool {
        self.tool().is_some()
    }
    /// Whether nothing is missing but the closing marker.
    pub fn whole(&self) -> bool {
        matches!(self.at, At::Between | At::Done)
    }
    /// Takes more text. False: this is no call (all of it is still in `buf`).
    pub fn feed(&mut self, x: &str, out: &mut Vec<Bit>) -> bool {
        self.buf += x;
        loop {
            match self.at {
                At::Head => {
                    let (mut t, tag, wrap) = (self.buf.trim_start(), self.f.call[0], self.f.wrap);
                    if !wrap.is_empty() {
                        if wrap.starts_with(t) {
                            return true;
                        }
                        t = t.strip_prefix(wrap).unwrap_or(t).trim_start();
                    }
                    if !t.starts_with(tag) {
                        return tag.starts_with(t);
                    }
                    let Some((n, rest)) = t[tag.len()..].split_once(self.f.call[1]) else { return t.len() < 200 };
                    (self.name, self.buf) = (n.to_string(), rest.to_string());
                    // (a tool without a namespace may be called as one of its own: f.f)
                    if let Some((_, n)) = self.name.rsplit_once('.').filter(|_| !self.f.wrap.is_empty() && !self.known()) {
                        self.name = n.to_string();
                    }
                    self.at = At::Between;
                    out.push(Bit::Name(self.name.clone()));
                    out.push(Bit::Args("{".into()));
                }
                At::Between => {
                    let p = self.buf.find(self.f.arg[0]);
                    if let Some(i) = self.buf.find(self.f.uncall).filter(|&i| !self.f.uncall.is_empty() && p.is_none_or(|p| i < p)) {
                        self.buf.drain(..i + self.f.uncall.len());
                        self.at = At::Done;
                        return true;
                    }
                    let Some(p) = p.map(|p| &self.buf[p + self.f.arg[0].len()..]) else { return true };
                    let Some((n, rest)) = p.split_once(self.f.arg[1]) else { return true };
                    // a value is text unless the tool's schema says otherwise
                    let ty = self.tool().map(|f| f.get("parameters").get("properties").get(n).get("type"));
                    let text = ty.is_some_and(|t| t.str() == Some("string"));
                    let comma = if self.args > 0 { "," } else { "" };
                    out.push(Bit::Args(format!("{comma}{}:{}", s(n).text(false), if text { "\"" } else { "" })));
                    self.buf = rest.to_string();
                    self.args += 1;
                    self.at = if text { At::Text(true) } else { At::Value };
                }
                At::Done => return true,
                At::Text(new) => {
                    if new && !self.buf.is_empty() {
                        if self.f.lines && self.buf.starts_with('\n') {
                            self.buf.remove(0);
                        }
                        self.at = At::Text(false);
                    } else if let Some(i) = self.buf.find(self.f.unarg) {
                        self.shut(i, out);
                    } else {
                        // the end may be the start of the closing tag, or the line break before it
                        let mut n = self.buf.len().saturating_sub(self.f.unarg.len() + 1);
                        while !self.buf.is_char_boundary(n) {
                            n -= 1;
                        }
                        if n > 0 {
                            out.push(Bit::Args(inner(&self.buf.drain(..n).collect::<String>())));
                        }
                        return true;
                    }
                }
                At::Value => match self.buf.find(self.f.unarg) {
                    Some(i) => self.shut(i, out),
                    None => return true,
                },
            }
        }
    }
    /// The value ends at i.
    fn shut(&mut self, i: usize, out: &mut Vec<Bit>) {
        let v = &self.buf[..i];
        let v = if self.f.lines { v.strip_suffix('\n').unwrap_or(v) } else { v };
        out.push(Bit::Args(if let At::Text(_) = self.at {
            inner(v) + "\""
        } else {
            let v = self.buf[..i].strip_prefix('\n').unwrap_or(&self.buf[..i]);
            let v = v.strip_suffix('\n').unwrap_or(v);
            J::parse(v).unwrap_or_else(|| s(v)).text(false)
        }));
        self.buf.drain(..(i + self.f.unarg.len()).min(self.buf.len()));
        self.at = At::Between;
    }
    /// The closing marker has come.
    pub fn end(&mut self, out: &mut Vec<Bit>) {
        if !self.whole() {
            self.shut(self.buf.len(), out);
        }
        out.push(Bit::Args("}".into()));
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calls_in_pieces() {
        let tools = J::parse(r#"[{"type":"function","function":{"name":"write","parameters":{"properties":{"path":{"type":"string"},
            "content":{"type":"string"},"n":{"type":"integer"},"edits":{"type":"array"}}}}}]"#).unwrap();
        let x = "\n<function=write>\n<parameter=path>\nC:\\a \"b\".html\n</parameter>\n<parameter=content>\n<p>é</p>\n\n  </param>\n\t😀 x\n\n</parameter>\n\
            <parameter=n>\n42\n</parameter>\n<parameter=edits>\n[{\"a\": 1}]\n</parameter>\n<parameter=other>\nplain\n</parameter>\n</function>\n";
        let want = r#"{"path":"C:\\a \"b\".html","content":"<p>é</p>\n\n  </param>\n\t😀 x\n","n":42,"edits":[{"a":1}],"other":"plain"}"#;
        for step in 1..x.chars().count() {
            let (mut l, mut out) = (Live::new(tools.arr()), vec![]);
            for c in x.chars().collect::<Vec<_>>().chunks(step) {
                assert!(l.feed(&c.iter().collect::<String>(), &mut out));
            }
            assert!(l.whole() && l.known());
            l.end(&mut out);
            let args: String = out.iter().filter_map(|b| if let Bit::Args(a) = b { Some(a.as_str()) } else { None }).collect();
            assert_eq!((&out[0], args.as_str()), (&Bit::Name("write".into()), want));
        }
        let (mut l, mut out) = (Live::new(tools.arr()), vec![]);
        assert!(!l.feed("\nnot a call", &mut out) && out.is_empty() && l.buf == "\nnot a call");
        // no parameters, and a value that never closed
        let (mut l, mut out) = (Live::new(&[]), vec![]);
        l.feed("<function=now>", &mut out);
        l.end(&mut out);
        assert_eq!(out, [Bit::Name("now".into()), Bit::Args("{".into()), Bit::Args("}".into())]);
    }
}
