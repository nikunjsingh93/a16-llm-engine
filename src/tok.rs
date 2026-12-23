//! The model's tokenizer: byte-level BPE. Text is cut into words by Qwen's pattern; a word that is a token is taken
//! whole, any other is merged pair by pair, the lowest-ranked pair first.
use crate::gguf::{Gguf, V};
use crate::uniflags::RANGES;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub struct Tok {
    ids: HashMap<Vec<u8>, u32>,
    ranks: HashMap<(u32, u32), (u32, u32)>,
    text: Vec<Vec<u8>>,
    byte: [u32; 256],
    special: Vec<bool>,
    how: How,
}
/// How text is cut into words: as Qwen, Muse Glimmer or Mistral do.
#[derive(Clone, Copy, PartialEq)]
enum How {
    Qwen,
    Glimmer,
    Tekken,
}
fn flags(c: char) -> u8 {
    RANGES[RANGES.partition_point(|&(s, _)| s <= c as u32) - 1].1
}
/// The words of `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|
/// \s*[\r\n]+|\s+(?!\S)|\s+`, as byte ranges.
fn words(s: &str) -> Vec<(usize, usize)> {
    let cs: Vec<(usize, char, u8)> = s.char_indices().map(|(i, c)| (i, c, flags(c))).collect();
    let n = cs.len();
    let (num, let_) = (|i: usize| cs[i].2 & 2 != 0, |i: usize| cs[i].2 & 4 != 0);
    let lm = |i: usize| cs[i].2 & 20 != 0;
    let ws = |i: usize| cs[i].1.is_whitespace();
    let nl = |i: usize| matches!(cs[i].1, '\r' | '\n');
    let run = |mut i: usize, f: &dyn Fn(usize) -> bool| {
        while i < n && f(i) {
            i += 1;
        }
        i
    };
    let at = |i: usize| if i < n { cs[i].0 } else { s.len() };
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        let low = |k: usize| if i + k < n { cs[i + k].1.to_ascii_lowercase() } else { '\0' };
        let end = if cs[i].1 == '\'' && matches!(low(1), 's' | 't' | 'm' | 'd') {
            i + 2
        } else if cs[i].1 == '\'' && matches!((low(1), low(2)), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
            i + 3
        } else if !nl(i) && !let_(i) && !num(i) && i + 1 < n && lm(i + 1) {
            run(i + 1, &lm)
        } else if lm(i) {
            run(i, &lm)
        } else if num(i) {
            i + 1
        } else {
            let other = |i: usize| !ws(i) && !lm(i) && !num(i);
            let k = i + (cs[i].1 == ' ') as usize;
            let e = run(k, &other);
            let r = run(i, &ws);
            if e > k {
                run(e, &nl)
            } else if let Some(p) = (i..r).rev().find(|&p| nl(p)) {
                p + 1
            } else if r == n || r - i == 1 {
                r
            } else {
                r - 1
            }
        };
        out.push((at(i), at(end)));
        i = end;
    }
    out
}
/// The words of GPT-4o's pattern, where only the ASCII letters have a case: letters end before a capital that follows a
/// small one, and take an English ending ('s, 'll) with them; up to three digits; other signs with the line breaks and
/// slashes after them; line breaks; spaces.
/// Mistral's (`tekken`): the same, but all letters have their case, there are no English endings, and digits are grouped
/// by three from the right.
fn words_case(s: &str, tekken: bool) -> Vec<(usize, usize)> {
    let cs: Vec<(usize, char, u8)> = s.char_indices().map(|(i, c)| (i, c, flags(c))).collect();
    let n = cs.len();
    let (num, let_) = (|i: usize| cs[i].2 & 2 != 0, |i: usize| cs[i].2 & 4 != 0);
    let up = |i: usize| cs[i].2 & 20 != 0 && !if tekken { small(cs[i].1) } else { cs[i].1.is_ascii_lowercase() };
    let low = |i: usize| cs[i].2 & 20 != 0 && !if tekken { large(cs[i].1) } else { cs[i].1.is_ascii_uppercase() };
    let ws = |i: usize| cs[i].1.is_whitespace();
    let nl = |i: usize| matches!(cs[i].1, '\r' | '\n');
    let run = |mut i: usize, f: &dyn Fn(usize) -> bool| {
        while i < n && f(i) {
            i += 1;
        }
        i
    };
    // capitals (or none), then at least one other letter; or capitals alone
    let mixed = |k: usize| {
        let u = run(k, &up);
        (k..=u).rev().find(|&j| j < n && low(j)).map(|j| run(j, &low))
    };
    let caps = |k: usize| Some(run(k, &up)).filter(|&u| u > k);
    let ending = |i: usize| {
        if tekken {
            return i;
        }
        let c = |k: usize| if i + k < n { cs[i + k].1.to_ascii_lowercase() } else { '\0' };
        match (c(0), c(1), c(2)) {
            ('\'', 's' | 't' | 'm' | 'd', _) => i + 2,
            ('\'', 'r' | 'v', 'e') | ('\'', 'l', 'l') => i + 3,
            _ => i,
        }
    };
    let at = |i: usize| if i < n { cs[i].0 } else { s.len() };
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        let first = !nl(i) && !let_(i) && !num(i);
        let word = |f: &dyn Fn(usize) -> Option<usize>| if first { f(i + 1) } else { None }.or_else(|| f(i));
        let end = if let Some(e) = word(&mixed).or_else(|| word(&caps)) {
            ending(e)
        } else if num(i) {
            let e = run(i, &num);
            if tekken { i + (e - i + 2) % 3 + 1 } else { e.min(i + 3) }
        } else {
            let k = i + (cs[i].1 == ' ') as usize;
            let e = run(k, &|i| !ws(i) && !let_(i) && !num(i));
            let r = run(i, &ws);
            if e > k {
                run(e, &|i| nl(i) || cs[i].1 == '/')
            } else if let Some(p) = (i..r).rev().find(|&p| nl(p)) {
                p + 1
            } else if r == n || r - i == 1 {
                r
            } else {
                r - 1
            }
        };
        out.push((at(i), at(end)));
        i = end;
    }
    out
}
/// Whether a letter is of the category Ll. (Rust's own test also takes letters that are only written small, as \u{aa}.)
fn small(c: char) -> bool {
    let only = matches!(c as u32, 0xAA | 0xBA | 0x2B0..=0x2B8 | 0x2C0..=0x2C1 | 0x2E0..=0x2E4 | 0x345 | 0x37A | 0x10FC | 0x1D2C..=0x1D6A | 0x1D78 | 0x1D9B..=0x1DBF
        | 0x2071 | 0x207F | 0x2090..=0x209C | 0x2C7C..=0x2C7D | 0xA69C..=0xA69D | 0xA770 | 0xA7F2..=0xA7F4 | 0xA7F8..=0xA7F9 | 0xAB5C..=0xAB5F | 0xAB69 | 0x10780..=0x107BA | 0x1E030..=0x1E06D);
    c.is_lowercase() && !only
}
/// Whether a letter is of the category Lu or Lt.
fn large(c: char) -> bool {
    c.is_uppercase() || matches!(c as u32, 0x1C5 | 0x1C8 | 0x1CB | 0x1F2 | 0x1F88..=0x1F8F | 0x1F98..=0x1F9F | 0x1FA8..=0x1FAF | 0x1FBC | 0x1FCC | 0x1FFC)
}
impl Tok {
    pub fn new(g: &Gguf) -> Tok {
        let (Some(V::AS(toks)), Some(V::AS(merges))) =
            (g.kv.get("tokenizer.ggml.tokens"), g.kv.get("tokenizer.ggml.merges"))
        else {
            panic!("the file has no tokenizer")
        };
        // GPT-2's printable stand-ins for bytes
        let mut cb = HashMap::new();
        let mut k = 0;
        for b in 0..256u32 {
            let c = if matches!(b, 33..=126 | 161..=172 | 174..=255) {
                b
            } else {
                k += 1;
                255 + k
            };
            cb.insert(char::from_u32(c).unwrap(), b as u8);
        }
        let raw = |t: &[u8]| -> Vec<u8> {
            let mut o = vec![];
            for c in String::from_utf8_lossy(t).chars() {
                match cb.get(&c) {
                    Some(&b) => o.push(b),
                    None => o.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
                }
            }
            o
        };
        let special: Vec<bool> = g.ints("tokenizer.ggml.token_type").iter().map(|&t| t == 3 || t == 4).collect();
        let text: Vec<Vec<u8>> =
            toks.iter().zip(&special).map(|(t, &s)| if s { t.clone() } else { raw(t) }).collect();
        // ordinary tokens only: markers are asked for by name
        let mut ids = HashMap::with_capacity(text.len());
        let ty = g.ints("tokenizer.ggml.token_type");
        for (i, t) in text.iter().enumerate() {
            if ty[i] == 1 {
                ids.entry(t.clone()).or_insert(i as u32);
            }
        }
        let byte = std::array::from_fn(|b| ids.get(&vec![b as u8]).copied().unwrap_or(0));
        let mut ranks = HashMap::with_capacity(merges.len());
        for (r, m) in merges.iter().enumerate() {
            let p = m.iter().position(|&b| b == b' ').unwrap();
            let (a, b) = (raw(&m[..p]), raw(&m[p + 1..]));
            if let (Some(&x), Some(&y), Some(&z)) = (ids.get(&a), ids.get(&b), ids.get(&[&a[..], &b[..]].concat())) {
                ranks.entry((x, y)).or_insert((r as u32, z));
            }
        }
        let how = match g.kv.get("tokenizer.ggml.pre") {
            Some(V::S(p)) if p == b"inkling2" => How::Glimmer,
            Some(V::S(p)) if p == b"tekken-num3" => How::Tekken,
            _ => How::Qwen,
        };
        Tok { ids, ranks, text, byte, special, how }
    }
    /// The id of a marker such as `<|im_end|>`.
    pub fn marker(&self, s: &str) -> u32 {
        let i = (0..self.text.len()).find(|&i| self.special[i] && self.text[i] == s.as_bytes());
        i.unwrap_or_else(|| panic!("no token {s}")) as u32
    }
    /// A marker such as `<|eot|>`, not text.
    pub fn is_marker(&self, id: u32) -> bool {
        self.special.get(id as usize) == Some(&true)
    }
    pub fn bytes(&self, id: u32) -> &[u8] {
        self.text.get(id as usize).map_or(&[], |t| t)
    }
    /// Plain text to tokens: what reads like a marker stays text.
    pub fn encode(&self, s: &str, out: &mut Vec<u32>) {
        for (a, b) in if self.how == How::Qwen { words(s) } else { words_case(s, self.how == How::Tekken) } {
            let w = &s.as_bytes()[a..b];
            match self.ids.get(w) {
                Some(&id) => out.push(id),
                None => self.merge(w, out),
            }
        }
    }
    fn merge(&self, w: &[u8], out: &mut Vec<u32>) {
        const NO: usize = usize::MAX;
        // (id, previous, next), NO where there is none; a merged-away piece has id u32::MAX
        let n = w.len();
        let mut p: Vec<(u32, usize, usize)> = (0..n)
            .map(|i| (self.byte[w[i] as usize], i.wrapping_sub(1), if i + 1 < n { i + 1 } else { NO }))
            .collect();
        let mut q = BinaryHeap::new();
        let add = |p: &[(u32, usize, usize)], q: &mut BinaryHeap<_>, l: usize, r: usize| {
            if l != NO && r != NO {
                if let Some(&(rank, id)) = self.ranks.get(&(p[l].0, p[r].0)) {
                    q.push(Reverse((rank, l, r, p[l].0, p[r].0, id)));
                }
            }
        };
        for i in 1..n {
            add(&p, &mut q, i - 1, i);
        }
        while let Some(Reverse((_, l, r, a, b, id))) = q.pop() {
            if p[l].0 != a || p[r].0 != b || p[l].2 != r {
                continue;
            }
            p[l].0 = id;
            p[l].2 = p[r].2;
            p[r].0 = u32::MAX;
            let (pl, nx) = (p[l].1, p[l].2);
            if nx != NO {
                p[nx].1 = l;
            }
            add(&p, &mut q, pl, l);
            add(&p, &mut q, l, nx);
        }
        out.extend(p.iter().filter(|s| s.0 != u32::MAX).map(|s| s.0));
    }
}
