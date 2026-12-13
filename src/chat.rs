//! Qwen4's chat format: the messages as tokens, and the calls a reply makes.
use crate::json::{J, obj, s};
use crate::tok::Tok;

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

pub struct Marks {
    pub start: u32,
    pub end: u32,
    pub eot: u32,
    pub think: u32,
    pub unthink: u32,
    pub call: u32,
    pub uncall: u32,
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
        }
    }
}
/// Text joined between markers, so that words are cut as in the whole prompt.
struct W<'a> {
    t: &'a Tok,
    out: Vec<u32>,
    text: String,
}
impl W<'_> {
    fn s(&mut self, x: &str) -> &mut Self {
        self.text += x;
        self
    }
    fn flush(&mut self) {
        self.t.encode(&std::mem::take(&mut self.text), &mut self.out);
    }
    fn m(&mut self, id: u32) -> &mut Self {
        self.flush();
        self.out.push(id);
        self
    }
}
fn body(m: &J) -> String {
    match m.get("content") {
        J::Str(x) => x.clone(),
        J::Arr(a) => a.iter().filter_map(|p| p.get("text").str()).collect(),
        _ => String::new(),
    }
}
/// The prompt up to the assistant's header, and the places worth keeping the model's state at: after the opening
/// system turns, and the end (the reply's opener is not in it).
pub fn prompt(t: &Tok, k: &Marks, msgs: &[J], tools: &[J], effort: &str) -> (Vec<u32>, Vec<usize>) {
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
        let b = body(m);
        match role {
            "assistant" => {
                let r = m.get("reasoning_content").str().or(m.get("reasoning").str()).unwrap_or("");
                w.s("assistant\n").m(k.think).s(r.trim()).m(k.unthink).s(b.trim());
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
                w.s("tool\n").s(&b).s("\n");
            }
            _ => {
                w.s(role).s("\n").s(&b);
            }
        }
        w.m(k.end).s("\n");
    }
    w.m(k.start).s("assistant\n").flush();
    keep.push(w.out.len());
    keep.dedup();
    (w.out, keep)
}
/// A call the model wrote (what stands between its markers), as the API has it: the name, and its arguments as JSON.
pub fn call(x: &str, tools: &[J]) -> Option<(String, String)> {
    let (_, r) = x.split_once("<function=")?;
    let (name, mut r) = r.split_once('>')?;
    let f = tools.iter().map(|t| if *t.get("function") != J::Null { t.get("function") } else { t });
    let schema = f.clone().find(|f| f.get("name").str() == Some(name)).map(|f| f.get("parameters").get("properties"));
    let mut a = vec![];
    while let Some((_, p)) = r.split_once("<parameter=") {
        let (n, p) = p.split_once('>')?;
        let (v, rest) = p.split_once("</parameter>").unwrap_or((p, ""));
        let v = v.strip_prefix('\n').unwrap_or(v);
        let v = v.strip_suffix('\n').unwrap_or(v);
        // a value is text unless the tool's schema says otherwise
        let text = schema.map(|s| s.get(n).get("type")).is_some_and(|t| t.str() == Some("string"));
        a.push((n.to_string(), if text { s(v) } else { J::parse(v).unwrap_or_else(|| s(v)) }));
        r = rest;
    }
    Some((name.to_string(), J::Obj(a).text(false)))
}
