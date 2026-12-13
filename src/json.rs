//! JSON, as much as an API needs: objects keep their order.
use std::fmt::Write;

#[derive(Clone, Debug, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}
static NULL: J = J::Null;
impl J {
    pub fn parse(s: &str) -> Option<J> {
        let mut p = P { b: s.as_bytes(), i: 0, depth: 0 };
        let v = p.val()?;
        p.ws();
        (p.i == p.b.len()).then_some(v)
    }
    pub fn get(&self, k: &str) -> &J {
        match self {
            J::Obj(o) => o.iter().find(|x| x.0 == k).map_or(&NULL, |x| &x.1),
            _ => &NULL,
        }
    }
    pub fn str(&self) -> Option<&str> {
        if let J::Str(s) = self { Some(s) } else { None }
    }
    pub fn num(&self) -> Option<f64> {
        if let J::Num(x) = self { Some(*x) } else { None }
    }
    pub fn bool(&self) -> Option<bool> {
        if let J::Bool(x) = self { Some(*x) } else { None }
    }
    pub fn arr(&self) -> &[J] {
        if let J::Arr(a) = self { a } else { &[] }
    }
    /// Text with a space after ':' and ',' (as Python's json.dumps and the chat template write it), or none.
    pub fn text(&self, sp: bool) -> String {
        let mut o = String::new();
        self.write(&mut o, if sp { " " } else { "" });
        o
    }
    fn write(&self, o: &mut String, sp: &str) {
        match self {
            J::Null => o.push_str("null"),
            J::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
            J::Num(x) if x.fract() == 0.0 && x.abs() < 1e15 => write!(o, "{}", *x as i64).unwrap(),
            J::Num(x) => write!(o, "{x}").unwrap(),
            J::Str(s) => quote(s, o),
            J::Arr(a) => {
                o.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        o.push(',');
                        o.push_str(sp);
                    }
                    v.write(o, sp);
                }
                o.push(']');
            }
            J::Obj(a) => {
                o.push('{');
                for (i, (k, v)) in a.iter().enumerate() {
                    if i > 0 {
                        o.push(',');
                        o.push_str(sp);
                    }
                    quote(k, o);
                    o.push(':');
                    o.push_str(sp);
                    v.write(o, sp);
                }
                o.push('}');
            }
        }
    }
}
fn quote(s: &str, o: &mut String) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 32 => write!(o, "\\u{:04x}", c as u32).unwrap(),
            c => o.push(c),
        }
    }
    o.push('"');
}
pub fn s(x: &str) -> J {
    J::Str(x.to_string())
}
pub fn obj<const N: usize>(v: [(&str, J); N]) -> J {
    J::Obj(v.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}
struct P<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}
impl P<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    fn eat(&mut self, c: u8) -> Option<()> {
        self.ws();
        (self.b.get(self.i) == Some(&c)).then(|| self.i += 1)
    }
    fn val(&mut self) -> Option<J> {
        self.ws();
        self.depth += 1;
        if self.depth > 200 {
            return None;
        }
        let v = match *self.b.get(self.i)? {
            b'{' => {
                self.i += 1;
                let mut o = vec![];
                if self.eat(b'}').is_none() {
                    loop {
                        self.ws();
                        let k = self.string()?;
                        self.eat(b':')?;
                        o.push((k, self.val()?));
                        if self.eat(b',').is_none() {
                            self.eat(b'}')?;
                            break;
                        }
                    }
                }
                J::Obj(o)
            }
            b'[' => {
                self.i += 1;
                let mut a = vec![];
                if self.eat(b']').is_none() {
                    loop {
                        a.push(self.val()?);
                        if self.eat(b',').is_none() {
                            self.eat(b']')?;
                            break;
                        }
                    }
                }
                J::Arr(a)
            }
            b'"' => J::Str(self.string()?),
            _ => {
                let a = self.i;
                while self.i < self.b.len()
                    && matches!(self.b[self.i], b'a'..=b'z' | b'0'..=b'9' | b'-' | b'+' | b'.' | b'E')
                {
                    self.i += 1;
                }
                match std::str::from_utf8(&self.b[a..self.i]).ok()? {
                    "null" => J::Null,
                    "true" => J::Bool(true),
                    "false" => J::Bool(false),
                    t => J::Num(t.parse().ok().filter(|x: &f64| x.is_finite())?),
                }
            }
        };
        self.depth -= 1;
        Some(v)
    }
    fn hex(&mut self) -> Option<u32> {
        let h = std::str::from_utf8(self.b.get(self.i..self.i + 4)?).ok()?;
        self.i += 4;
        u32::from_str_radix(h, 16).ok()
    }
    fn string(&mut self) -> Option<String> {
        (self.b.get(self.i) == Some(&b'"')).then_some(())?;
        self.i += 1;
        let mut o = vec![];
        loop {
            let c = *self.b.get(self.i)?;
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(o).ok(),
                b'\\' => {
                    let e = *self.b.get(self.i)?;
                    self.i += 1;
                    let c = match e {
                        b'n' => '\n',
                        b't' => '\t',
                        b'r' => '\r',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'u' => {
                            let mut u = self.hex()?;
                            if (0xD800..0xDC00).contains(&u) && self.b.get(self.i..self.i + 2) == Some(b"\\u") {
                                self.i += 2;
                                u = 0x10000 + ((u - 0xD800) << 10) + self.hex()?.wrapping_sub(0xDC00);
                            }
                            char::from_u32(u).unwrap_or('\u{FFFD}')
                        }
                        c => c as char,
                    };
                    o.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes());
                }
                c => o.push(c),
            }
        }
    }
}
