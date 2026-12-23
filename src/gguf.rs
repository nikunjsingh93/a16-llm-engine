//! Reads a (split) GGUF: metadata and where each tensor's bytes are.
use crate::sys::Map;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub enum V { I(i64), F(f64), S(Vec<u8>), AI(Vec<i64>), AF(Vec<f32>), AS(Vec<Vec<u8>>) }
#[derive(Clone, Debug)]
pub struct T { pub part: usize, pub off: usize, pub ty: u32, pub cols: usize, pub rows: usize, pub n3: usize }
pub struct Gguf { pub kv: HashMap<String, V>, pub t: HashMap<String, T>, pub maps: Vec<Option<Map>>, pub paths: Vec<PathBuf> }

struct R<'a> { b: &'a [u8], i: usize }
impl R<'_> {
    fn take(&mut self, n: usize) -> &[u8] { self.i += n; &self.b[self.i - n..self.i] }
    fn u32(&mut self) -> u32 { u32::from_le_bytes(self.take(4).try_into().unwrap()) }
    fn u64(&mut self) -> u64 { u64::from_le_bytes(self.take(8).try_into().unwrap()) }
    fn s(&mut self) -> Vec<u8> { let n = self.u64() as usize; self.take(n).to_vec() }
    fn v(&mut self, t: u32) -> V {
        match t {
            0 | 7 => V::I(self.take(1)[0] as i64),
            1 => V::I(self.take(1)[0] as i8 as i64),
            2 => V::I(u16::from_le_bytes(self.take(2).try_into().unwrap()) as i64),
            3 => V::I(i16::from_le_bytes(self.take(2).try_into().unwrap()) as i64),
            4 => V::I(self.u32() as i64),
            5 => V::I(self.u32() as i32 as i64),
            6 => V::F(f32::from_bits(self.u32()) as f64),
            8 => V::S(self.s()),
            9 => {
                let et = self.u32();
                let n = self.u64() as usize;
                match et {
                    8 => V::AS((0..n).map(|_| self.s()).collect()),
                    6 => V::AF((0..n).map(|_| f32::from_bits(self.u32())).collect()),
                    _ => V::AI((0..n).map(|_| match self.v(et) { V::I(x) => x, _ => 0 }).collect()),
                }
            }
            10 | 11 => V::I(self.u64() as i64),
            12 => V::F(f64::from_bits(self.u64())),
            _ => panic!("gguf: value type {t}"),
        }
    }
}
/// (block length, block bytes) of a ggml type
pub fn block(ty: u32) -> (usize, usize) {
    match ty {
        0 => (1, 4), 1 | 30 => (1, 2), 3 => (32, 20), 6 => (32, 22), 8 => (32, 34), 12 => (256, 144), 13 => (256, 176), 14 => (256, 210), 39 => (32, 17),
        _ => panic!("tensor type {ty} is not one this engine was built for"),
    }
}
impl Gguf {
    pub fn open(first: &Path) -> Gguf {
        let name = first.file_name().unwrap().to_string_lossy().to_string();
        let mut g = Gguf { kv: HashMap::new(), t: HashMap::new(), maps: vec![], paths: vec![] };
        let dir = first.parent().unwrap_or(Path::new("."));
        let mut parts = 1;
        let mut i = 0;
        while i < parts {
            let p = if i == 0 { first.to_path_buf() } else { dir.join(name.replace("-00001-of-", &format!("-{:05}-of-", i + 1))) };
            let m = Map::open(&p).unwrap_or_else(|e| panic!("cannot open {}: {e}", p.display()));
            g.paths.push(p.clone());
            let mut r = R { b: m.all(), i: 0 };
            assert_eq!(r.take(4), b"GGUF", "not a GGUF: {}", p.display());
            r.u32();
            let (nt, nk) = (r.u64(), r.u64());
            for _ in 0..nk {
                let k = String::from_utf8(r.s()).unwrap();
                let t = r.u32();
                let v = r.v(t);
                if i == 0 { g.kv.insert(k, v); }
            }
            let mut v = vec![];
            for _ in 0..nt {
                let n = String::from_utf8(r.s()).unwrap();
                let nd = r.u32();
                let mut d = [1usize; 4];
                for x in d.iter_mut().take(nd as usize) { *x = r.u64() as usize; }
                let ty = r.u32();
                let off = r.u64() as usize;
                v.push((n, T { part: i, off, ty, cols: d[0], rows: d[1], n3: d[2] * d[3] }));
            }
            let base = r.i.div_ceil(32) * 32;
            for (n, mut t) in v { t.off += base; g.t.insert(n, t); }
            g.maps.push(Some(m));
            if i == 0 { parts = g.int("split.count").unwrap_or(1).max(1) as usize; }
            i += 1;
        }
        g
    }
    pub fn int(&self, k: &str) -> Option<i64> { match self.kv.get(k) { Some(V::I(x)) => Some(*x), _ => None } }
    pub fn ints(&self, k: &str) -> Vec<i64> { match self.kv.get(k) { Some(V::AI(x)) => x.clone(), _ => panic!("gguf: missing {k}") } }
    pub fn tensor(&self, n: &str) -> &T { self.t.get(n).unwrap_or_else(|| panic!("gguf: missing tensor {n}")) }
    pub fn data(&self, t: &T) -> &[u8] {
        let (bl, bb) = block(t.ty);
        &self.maps[t.part].as_ref().unwrap().all()[t.off..t.off + t.cols / bl * bb * t.rows * t.n3]
    }
    /// Says that a tensor won't be read again.
    pub fn done(&self, _t: &T) {
        #[cfg(target_os = "linux")]
        self.maps[_t.part].as_ref().unwrap().release(_t.off, self.data(_t).len());
    }
    pub fn f32s(&self, n: &str) -> Vec<f32> {
        let t = self.tensor(n);
        let d = self.data(t);
        match t.ty {
            0 => d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            30 => d.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16)).collect(),
            8 => { let mut o = vec![0.0; t.cols * t.rows]; for (r, o) in o.chunks_exact_mut(t.cols).enumerate() { row(8, &d[r * t.cols / 32 * 34..], o); } o }
            1 => d.chunks_exact(2).map(|c| f16(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            _ => panic!("{n}: type {}", t.ty),
        }
    }
}
pub fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 >> 15) << 31, (h as u32 >> 10) & 31, h as u32 & 1023);
    if e == 0 { return f32::from_bits(s | ((m as f32) * 2f32.powi(-24)).to_bits()); }
    f32::from_bits(s | (if e == 31 { 255 } else { e + 112 }) << 23 | m << 13)
}
fn h(b: &[u8], i: usize) -> f32 { f16(u16::from_le_bytes([b[i], b[i + 1]])) }
/// Dequantizes one row (Q8_0 or Q5_0).
pub fn row(ty: u32, d: &[u8], o: &mut [f32]) {
    match ty {
        0 => for (b, o) in d.chunks_exact(4).zip(o) { *o = f32::from_le_bytes(b.try_into().unwrap()); },
        30 => for (b, o) in d.chunks_exact(2).zip(o) { *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16); },
        8 => for (b, o) in d.chunks_exact(34).zip(o.chunks_exact_mut(32)) {
            let s = h(b, 0);
            for i in 0..32 { o[i] = b[2 + i] as i8 as f32 * s; }
        },
        6 => for (b, o) in d.chunks_exact(22).zip(o.chunks_exact_mut(32)) {
            let s = h(b, 0);
            let bits = u32::from_le_bytes(b[2..6].try_into().unwrap());
            for i in 0..16 {
                o[i] = (((b[6 + i] & 15) as u32 | (bits >> i & 1) << 4) as i32 - 16) as f32 * s;
                o[i + 16] = (((b[6 + i] >> 4) as u32 | (bits >> (i + 16) & 1) << 4) as i32 - 16) as f32 * s;
            }
        },
        _ => panic!(),
    }
}
/// The 6-bit scales and mins of a Q4_K / Q5_K block.
fn sm(b: &[u8]) -> ([u8; 8], [u8; 8]) {
    let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let (a, c, e) = (u(0), u(4), u(8));
    let mut s = [0; 8];
    let mut m = [0; 8];
    s[..4].copy_from_slice(&(a & 0x3f3f3f3f).to_le_bytes());
    s[4..].copy_from_slice(&((e & 0x0f0f0f0f) | ((a >> 6) & 0x03030303) << 4).to_le_bytes());
    m[..4].copy_from_slice(&(c & 0x3f3f3f3f).to_le_bytes());
    m[4..].copy_from_slice(&((e >> 4 & 0x0f0f0f0f) | ((c >> 6) & 0x03030303) << 4).to_le_bytes());
    (s, m)
}
/// One K-quant row split into its integers and, per 16 columns, its step and offset: w = step q - off.
pub fn krow(ty: u32, d: &[u8], q: &mut [u8], step: &mut [f32], off: &mut [f32]) {
    let bb = block(ty).1;
    for (bi, b) in d.chunks_exact(bb).take(q.len() / 256).enumerate() {
        let q = &mut q[bi * 256..][..256];
        if ty == 14 {
            let s = h(b, 208);
            for j in 0..16 { let k = b[192 + j] as i8 as f32 * s; step[bi * 16 + j] = k; off[bi * 16 + j] = 32.0 * k; }
            for p in 0..2 { for j in 0..32 {
                let (l0, l1, hh) = (b[p * 64 + j], b[p * 64 + 32 + j], b[128 + p * 32 + j]);
                q[p * 128 + j] = l0 & 15 | (hh & 3) << 4;
                q[p * 128 + 32 + j] = l1 & 15 | (hh >> 2 & 3) << 4;
                q[p * 128 + 64 + j] = l0 >> 4 | (hh >> 4 & 3) << 4;
                q[p * 128 + 96 + j] = l1 >> 4 | (hh >> 6) << 4;
            } }
        } else {
            let (ds, dm) = (h(b, 0), h(b, 2));
            let (s, m) = sm(&b[4..16]);
            for j in 0..16 { step[bi * 16 + j] = ds * s[j / 2] as f32; off[bi * 16 + j] = dm * m[j / 2] as f32; }
            let (qh, qs) = if ty == 13 { (&b[16..48], &b[48..176]) } else { (&b[..0], &b[16..144]) };
            for p in 0..4 { for j in 0..32 {
                let x = qs[p * 32 + j];
                let (mut a, mut c) = (x & 15, x >> 4);
                if ty == 13 { a |= (qh[j] >> (2 * p) & 1) << 4; c |= (qh[j] >> (2 * p + 1) & 1) << 4; }
                q[p * 64 + j] = a;
                q[p * 64 + 32 + j] = c;
            } }
        }
    }
}
