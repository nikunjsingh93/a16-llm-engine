//! `a16 draw`: an image transformer's steps (Ideogram 4.6, Z-Image). stable-diffusion.cpp reads the prompt, makes the noise
//! and decodes the picture. `a16 ideogram` is the command's older name.
use crate::dit::{LAPS, Laps};
use crate::gguf::Gguf;
use crate::lora::Lora;
use crate::pool::Pool;
use crate::{ideogram, zimage};
use std::path::Path;
use std::time::Instant;

enum Model { Ideogram(ideogram::Model), ZImage(zimage::Model) }

const USE: &str = "a16 draw run model=<gguf> cond=<npy> start=<npy> sigmas=<npy> out=<npy> [lora=<safetensors> [strength=<number>]]... [steps=<n>] [planes=1|2] [exact=1] [time=1] [threads=18] [dump=<folder>] [ref=<npy>]
a16 draw serve model=<gguf> [lora=<safetensors> [strength=<number>]]... [planes=1|2] [exact=1] [threads=18] [idle=<seconds>]
  keeps the model loaded and reads jobs from its input, one a line, settings apart by tabs: cond= start= sigmas= out= [steps=]
  [ref=] [time=1] [dump=]; answers each with \"done\" or \"error: ...\" on a line. Ends at the input's end, or after idle seconds
  without a job.
a16 draw cmp <npy> <npy>";
const MODEL_KEYS: [&str; 6] = ["model", "lora", "strength", "planes", "exact", "threads"];
const JOB_KEYS: [&str; 8] = ["cond", "start", "sigmas", "out", "steps", "time", "dump", "ref"];

impl Model {
    fn blocks(&self) -> &crate::dit::Dit { match self { Model::Ideogram(m) => &m.b, Model::ZImage(m) => &m.b } }
}

fn setting<'a>(a: &'a [String], k: &str) -> Option<&'a str> { a.iter().find_map(|x| x.strip_prefix(k)?.strip_prefix('=')) }

/// The pool and the model as `model=` and the others ask.
fn open(a: &[String]) -> Result<(Pool, Model, usize), String> {
    let get = |k: &str| setting(a, k);
    let nt = get("threads").map_or(Ok(crate::pool::all()), |v| v.parse().map_err(|_| "threads".to_string()))?.clamp(1, crate::pool::all());
    // a strength is that of the add-on before it
    let mut files: Vec<(&str, f32)> = vec![];
    for x in a {
        if let Some(p) = x.strip_prefix("lora=") { files.push((p, 1.0)); }
        if let Some(s) = x.strip_prefix("strength=") { files.last_mut().ok_or("strength= comes after its lora=")?.1 = s.parse().map_err(|_| format!("strength: {s}"))?; }
    }
    let lora = files.iter().map(|(p, s)| Lora::open(Path::new(p), *s)).collect::<Result<Vec<_>, _>>()?;
    let pool = Pool::new(nt);
    let t = Instant::now();
    let path = Path::new(get("model").ok_or(format!("model= is missing\n{USE}"))?);
    if !path.is_file() { return Err(format!("cannot read {}", path.display())); }
    let (g, exact, two) = (Gguf::open(path), get("exact") == Some("1"), get("planes") == Some("2"));
    let m = if g.t.contains_key("llm_cond_proj.weight") { Model::Ideogram(ideogram::Model::open(g, lora, exact, two, &pool)?) }
        else if g.t.contains_key("cap_embedder.1.weight") { Model::ZImage(zimage::Model::open(g, lora, exact, two, &pool)?) }
        else { return Err(format!("{}: neither Ideogram 4.6 nor Z-Image", path.display())) };
    let b = m.blocks();
    for l in &b.lora { println!("{}", l.report()?); }
    println!("loaded {} layers in {:.2} s", b.l.len(), t.elapsed().as_secs_f64());
    Ok((pool, m, nt))
}

fn run(a: &[String]) -> Result<(), String> {
    for x in a { if !MODEL_KEYS.contains(&x.split('=').next().unwrap()) && !JOB_KEYS.contains(&x.split('=').next().unwrap()) { return Err(format!("unknown setting {x}\n{USE}")); } }
    let (pool, mut m, nt) = open(a)?;
    job(&mut m, &pool, nt, a)
}

/// One picture's steps: cond= start= sigmas= out= and the rest.
fn job(m: &mut Model, pool: &Pool, nt: usize, a: &[String]) -> Result<(), String> {
    let get = |k: &str| setting(a, k);
    let need = |k: &str| get(k).ok_or(format!("{k}= is missing\n{USE}"));
    let (c, x, s) = (crate::npy::load(Path::new(need("cond")?))?, crate::npy::load(Path::new(need("start")?))?, crate::npy::load(Path::new(need("sigmas")?))?);
    let out = need("out")?;
    let [1, ch, h, w] = x.shape[..] else { return Err(format!("start: shape {:?}", x.shape)) };
    let steps = get("steps").map_or(Ok(s.d.len() - 1), |v| v.parse().map_err(|_| "steps".to_string()))?.min(s.d.len() - 1);
    let dump = get("dump").map(String::from);
    let t = Instant::now();
    let reads = |n: usize, t: Instant| println!("prompt: {n} tokens in {:.2} s", t.elapsed().as_secs_f64());
    let shape = x.shape;
    let x = match m {
        Model::Ideogram(m) => {
            use ideogram::{CH, D, work};
            if ch != CH || c.shape.len() != 2 { return Err(format!("not Ideogram's start or prompt: {shape:?}, {:?}", c.shape)); }
            m.b.dump = dump;
            let mut text = m.prompt(pool, &c.d);
            let (mut rh, mut rw) = (0, 0);
            if let Some(r) = get("ref") {
                let r = crate::npy::load(Path::new(r))?;
                let [1, CH, h, w] = r.shape[..] else { return Err(format!("ref: shape {:?}", r.shape)) };
                if h % 2 + w % 2 > 0 { return Err("ref: its height and width must be even".into()); }
                let (t, a, b) = m.reference(pool, &r.d, h, w);
                text.extend(t);
                (rh, rw) = (a, b);
                println!("picture to edit: {} tokens", rh * rw);
            }
            let mut k = work(text.len() / D, rh, rw, h, w, nt);
            reads(text.len() / D, t);
            euler(x.d, &s.d, steps, get("time") == Some("1"), |x, s, l| m.step(pool, &mut k, &text, x, h, w, s, l))
        }
        Model::ZImage(m) => {
            if ch != zimage::CH || h % 2 + w % 2 > 0 || c.shape.get(1) != Some(&2560) { return Err(format!("not Z-Image's start or prompt: {shape:?}, {:?}", c.shape)); }
            if get("ref").is_some() { return Err("ref: Z-Image does not edit pictures".into()); }
            m.b.dump = dump;
            let (text, mut k) = m.prompt(pool, &c.d, h / 2, w / 2);
            reads(c.shape[0], t);
            euler(x.d, &s.d, steps, get("time") == Some("1"), |x, s, l| m.step(pool, &mut k, &text, x, h / 2, w / 2, s, l))
        }
    };
    crate::npy::save(Path::new(out), &shape, &x)
}
/// Euler's steps along the velocities `v` gives for a picture and a sigma.
fn euler(mut x: Vec<f32>, s: &[f32], steps: usize, time: bool, mut v: impl FnMut(&[f32], f32, &mut Laps) -> Vec<f32>) -> Vec<f32> {
    let t0 = Instant::now();
    for i in 0..steps {
        let (t, mut laps) = (Instant::now(), Laps::default());
        let v = v(&x, s[i], &mut laps);
        for (x, v) in x.iter_mut().zip(&v) { *x += (s[i + 1] - s[i]) * v; }
        println!("step {}/{steps} in {:.2} s", i + 1, t.elapsed().as_secs_f64());
        if time { println!("  {}", LAPS.iter().zip(laps.0).map(|(n, t)| format!("{n} {t:.2}")).collect::<Vec<_>>().join(", ")); }
    }
    println!("{steps} steps in {:.2} s", t0.elapsed().as_secs_f64());
    x
}

/// The model stays loaded; jobs come on the input.
fn serve(a: &[String]) -> Result<(), String> {
    for x in a { if !MODEL_KEYS.contains(&x.split('=').next().unwrap()) && !x.starts_with("idle=") { return Err(format!("unknown setting {x}\n{USE}")); } }
    let idle = setting(a, "idle").map_or(Ok(u64::MAX / 4), |v| v.parse::<u64>().map_err(|_| "idle".to_string()))?;
    let (pool, mut m, nt) = open(a)?;
    println!("ready");
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || for l in std::io::stdin().lines() { if l.is_err() || tx.send(l.unwrap()).is_err() { break; } });
    use std::io::Write;
    loop {
        let Ok(line) = rx.recv_timeout(std::time::Duration::from_secs(idle)) else { break };
        let line = line.trim();
        if line.is_empty() { continue; }
        let args: Vec<String> = line.split('\t').map(String::from).collect();
        let r = match args.iter().find(|x| !JOB_KEYS.contains(&x.split('=').next().unwrap())) {
            Some(x) => Err(format!("unknown setting {x}")),
            None => job(&mut m, &pool, nt, &args),
        };
        match r { Ok(()) => println!("done"), Err(e) => println!("error: {}", e.replace('\n', " ")) }
        let _ = std::io::stdout().flush();
    }
    Ok(())
}
fn cmp(a: &str, b: &str) -> Result<(), String> {
    let (a, b) = (crate::npy::load(Path::new(a))?.d, crate::npy::load(Path::new(b))?.d);
    if a.len() != b.len() { return Err("different sizes".into()); }
    let e = |f: &dyn Fn(f64, f64) -> f64| a.iter().zip(&b).map(|(x, y)| f(*x as f64, *y as f64)).sum::<f64>();
    println!("relative difference {:.5}, cosine {:.6}", (e(&|x, y| (x - y) * (x - y)) / e(&|_, y| y * y)).sqrt(), e(&|x, y| x * y) / (e(&|x, _| x * x) * e(&|_, y| y * y)).sqrt());
    Ok(())
}
/// a16 draw run ... | a16 draw cmp <a> <b>
pub fn cli() {
    let a: Vec<String> = std::env::args().skip(2).collect();
    let r = match a.first().map(|s| s.as_str()) {
        Some("run") => run(&a[1..]),
        Some("serve") => serve(&a[1..]),
        Some("cmp") if a.len() == 3 => cmp(&a[1], &a[2]),
        _ => Err(USE.into()),
    };
    if let Err(e) = r { eprintln!("{e}"); std::process::exit(1); }
}
