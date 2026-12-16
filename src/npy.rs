//! Reads and writes .npy files of f32, for the image transformers.
use std::path::Path;

pub struct Arr { pub shape: Vec<usize>, pub d: Vec<f32> }

pub fn load(p: &Path) -> Result<Arr, String> {
    let b = std::fs::read(p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
    let bad = || format!("{}: not a .npy of little-endian f32", p.display());
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" { return Err(bad()); }
    let n = if b[6] == 1 { 10 + u16::from_le_bytes([b[8], b[9]]) as usize } else { 12 + u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize };
    let h = String::from_utf8_lossy(b.get(8..n).ok_or_else(bad)?).to_string();
    if !h.contains("<f4") || h.contains("True") { return Err(bad()); }
    let s = h.split("'shape':").nth(1).and_then(|s| s.split('(').nth(1)?.split(')').next()).ok_or_else(bad)?;
    let shape: Vec<usize> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let d: Vec<f32> = b[n..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    if d.len() != shape.iter().product::<usize>() { return Err(bad()); }
    Ok(Arr { shape, d })
}

pub fn save(p: &Path, shape: &[usize], d: &[f32]) -> Result<(), String> {
    let s: String = shape.iter().map(|x| format!("{x}, ")).collect();
    let mut h = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({s}), }}");
    while (10 + h.len() + 1) % 64 != 0 { h.push(' '); }
    h.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend((h.len() as u16).to_le_bytes());
    b.extend(h.as_bytes());
    for x in d { b.extend(x.to_le_bytes()); }
    std::fs::write(p, b).map_err(|e| format!("cannot write {}: {e}", p.display()))
}
