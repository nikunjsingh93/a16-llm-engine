//! Add-ons (LoRA) for the image transformers: a safetensors file with two thin matrices for each matrix it changes, whose
//! product is worked into the model's weights when they are loaded. Trainers name the parts in several ways; names are
//! compared without the prefix, in small letters and with `_` for `.`, which covers diffusers, ComfyUI, ai-toolkit and kohya.
use std::sync::Mutex;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// What an add-on adds to row r of a matrix: the sum of B's row r - r0 times A.
pub struct Add { a: Vec<f32>, b: Vec<f32>, r0: usize }
impl Add {
    pub fn to_row(&self, r: usize, o: &mut [f32]) {
        let k = self.a.len() / o.len();
        let Some(b) = r.checked_sub(self.r0).and_then(|r| self.b.get(r * k..(r + 1) * k)) else { return };
        for (b, a) in b.iter().zip(self.a.chunks_exact(o.len())) { for (o, a) in o.iter_mut().zip(a) { *o += b * a; } }
    }
}

#[derive(Clone)]
struct Tensor { ty: String, shape: Vec<usize>, at: std::ops::Range<usize> }
#[derive(Default)]
struct Part { a: Option<Tensor>, b: Option<Tensor>, alpha: Option<f32> }
pub struct Lora { name: String, data: Vec<u8>, strength: f32, parts: HashMap<String, Part>, used: Mutex<HashSet<String>> }

/// What trainers put before a module's name, and what they call the two matrices.
const BEFORE: [&str; 9] = ["base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "lora_unet_", "lora_transformer_", "lycoris_", "unet.", "model."];
const DOWN: [&str; 4] = [".lora_A.weight", ".lora_A.default.weight", ".lora_down.weight", ".lora.down.weight"];
const UP: [&str; 4] = [".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight", ".lora.up.weight"];

fn plain(module: &str) -> String {
    let mut m = module;
    while let Some(r) = BEFORE.iter().find_map(|b| m.strip_prefix(b)) { m = r; }
    m.replace('.', "_").to_ascii_lowercase().replace("all_x_embedder_2-1", "x_embedder").replace("all_final_layer_2-1", "final_layer")
}

impl Lora {
    pub fn open(p: &Path, strength: f32) -> Result<Lora, String> {
        let name = p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let bad = |w: &str| format!("{name}: {w}");
        let data = std::fs::read(p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
        let n = data.get(..8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).filter(|&n| n < data.len() as u64).ok_or_else(|| bad("not a safetensors file"))? as usize + 8;
        let h = data.get(8..n).and_then(|h| std::str::from_utf8(h).ok()).ok_or_else(|| bad("not a safetensors file"))?;
        let mut parts: HashMap<String, Part> = HashMap::new();
        // entries look like "name":{"dtype":"BF16","shape":[32,4608],"data_offsets":[0,294912]}
        for (e, before) in h.split("\"dtype\":\"").skip(1).zip(h.split("\"dtype\":\"")) {
            let key = before.rsplit('"').nth(1).unwrap_or("");
            let list = |k: &str| -> Option<Vec<usize>> { e.split(k).nth(1)?.split('[').nth(1)?.split(']').next().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()) };
            let (shape, at) = (list("\"shape\"").ok_or_else(|| bad("broken header"))?, list("\"data_offsets\"").ok_or_else(|| bad("broken header"))?);
            if at.len() != 2 || at[0] > at[1] || n + at[1] > data.len() { return Err(bad("broken offsets")); }
            let t = Tensor { ty: e.split('"').next().unwrap_or("").into(), shape, at: n + at[0]..n + at[1] };
            if ["lokr_", "hada_", "dora_scale", "oft_", "lora_mid"].iter().any(|k| key.contains(k)) { return Err(bad("this kind of add-on (LoKr, LoHa, DoRA) is not supported, only LoRA")); }
            if let Some(m) = DOWN.iter().find_map(|s| key.strip_suffix(s)) { parts.entry(plain(m)).or_default().a = Some(t); }
            else if let Some(m) = UP.iter().find_map(|s| key.strip_suffix(s)) { parts.entry(plain(m)).or_default().b = Some(t); }
            else if let Some(m) = key.strip_suffix(".alpha") { parts.entry(plain(m)).or_default().alpha = values(&data, &t).and_then(|v| v.first().copied()); }
        }
        parts.retain(|_, p| p.a.is_some() && p.b.is_some());
        if parts.is_empty() { return Err(bad("no LoRA in this file")); }
        Ok(Lora { name, data, strength, parts, used: Default::default() })
    }
    /// What it adds to the matrix `module`, `rows` x `cols`. Queries, keys and values are one matrix in the model, and
    /// three in most add-ons.
    pub fn adds(&self, module: &str, rows: usize, cols: usize, o: &mut Vec<Add>) -> Result<(), String> {
        let own = plain(module);
        let mut to = vec![(own.clone(), 0, rows)];
        if let Some(a) = own.strip_suffix("_qkv") { for (i, n) in ["_to_q", "_to_k", "_to_v"].iter().enumerate() { to.push((format!("{a}{n}"), i * rows / 3, rows / 3)); } }
        if let Some(a) = own.strip_suffix("attention_out").or_else(|| own.strip_suffix("attention_o")) { for n in ["attention_to_out_0", "attention_to_out"] { to.push((format!("{a}{n}"), 0, rows)); } }
        for (k, r0, rows) in to {
            let Some(p) = self.parts.get(&k) else { continue };
            let (a, b) = (p.a.as_ref().unwrap(), p.b.as_ref().unwrap());
            let rank = a.shape[0];
            if a.shape[..] != [rank, cols] || b.shape[..] != [rows, rank] { return Err(format!("{}: made for another model ({k} is {:?} by {:?}, not {rows} by {cols})", self.name, b.shape, a.shape)); }
            let read = |t: &Tensor| values(&self.data, t).ok_or_else(|| format!("{}: type {}", self.name, t.ty));
            let s = self.strength * p.alpha.map_or(1.0, |x| x / rank as f32);
            let mut b = read(b)?;
            if s != 1.0 { for b in &mut b { *b *= s; } }
            o.push(Add { a: read(a)?, b, r0 });
            self.used.lock().unwrap().insert(k);
        }
        Ok(())
    }
    /// Says what it changed; an error if that is nothing.
    pub fn report(&self) -> Result<String, String> {
        let (u, n) = (self.used.lock().unwrap().len(), self.parts.len());
        if u == 0 { return Err(format!("{}: made for another model (none of its {n} parts fits)", self.name)); }
        Ok(format!("add-on {} at {}: {u} of {n} parts", self.name, self.strength))
    }
}
fn values(data: &[u8], t: &Tensor) -> Option<Vec<f32>> {
    let d = &data[t.at.clone()];
    Some(match t.ty.as_str() {
        "F32" => d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        "F64" => d.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
        "F16" => d.chunks_exact(2).map(|c| crate::gguf::f16(u16::from_le_bytes([c[0], c[1]]))).collect(),
        "BF16" => d.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        _ => return None,
    })
}
