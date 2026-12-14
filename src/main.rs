#![allow(clippy::missing_safety_doc, clippy::needless_range_loop)]
mod attn;
mod chat;
mod delta;
mod gate;
mod gguf;
mod image;
mod json;
mod kern;
mod load;
mod model;
mod pool;
mod run;
mod serve;
#[cfg(windows)]
mod sys;
#[cfg(target_os = "linux")]
#[path = "linux.rs"]
mod sys;
mod tok;
mod uniflags;
mod vision;
use load::{Model, VOCAB};
use model::*;
use std::time::Instant;

fn arg(k: &str) -> Option<String> {
    let given = std::env::args().find_map(|a| a.strip_prefix(&format!("{k}=")).map(|s| s.to_string()));
    given.or_else(|| SETTINGS.get()?.iter().find(|x| x.0 == k).map(|x| x.1.clone()))
}
fn num(k: &str, d: usize) -> usize {
    arg(k).and_then(|v| number(&v)).unwrap_or(d)
}
/// The settings file's lines; what the command line says goes before them.
static SETTINGS: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();
/// 131072, 131,072 or 128k
fn number(v: &str) -> Option<usize> {
    let v = v.trim().replace([',', '_'], "").to_ascii_lowercase();
    match v.strip_suffix('k') {
        Some(k) => k.trim().parse::<usize>().ok()?.checked_mul(1024),
        None => v.parse().ok(),
    }
}
/// Lines of name = value; # starts a comment. A wrong line is an error that names it.
fn settings(text: &str) -> Result<Vec<(String, String)>, String> {
    let mut o = vec![];
    for (i, l) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let bad = |why: &str| format!("line {}: {l}\n  {why}", i + 1);
        let (k, v) = l.split_once('=').ok_or_else(|| bad("write it as name = value"))?;
        let (k, v) = (k.trim().to_ascii_lowercase(), v.split('#').next().unwrap().trim().trim_matches('"'));
        let within = match k.as_str() {
            "ctx" => 2048..=262144,
            "port" => 1..=65535,
            "drafts" => 0..=3,
            "most" => 64..=4096,
            "block" => 256..=4096,
            "pt" | "dt" => 1..=pool::ALL,
            "idle" => 0..=86400,
            "mmproj" | "host" | "key" => {
                o.push((k, v.to_string()));
                continue;
            }
            _ => return Err(bad("no such setting (ctx, port, mmproj, most, drafts, block, pt, dt, host, key, idle)")),
        };
        if !number(v).is_some_and(|n| within.contains(&n)) {
            return Err(bad(&format!("this takes a number from {} to {}", within.start(), within.end())));
        }
        o.push((k, v.to_string()));
    }
    Ok(o)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn settings_files() {
        let x = settings("\u{feff}# a\r\n\r\nCTX = 64k # longest chat\r\nport=8190\r\nmmproj = off\r\n").unwrap();
        assert_eq!(x.iter().map(|x| (x.0.as_str(), x.1.as_str())).collect::<Vec<_>>(), [("ctx", "64k"), ("port", "8190"), ("mmproj", "off")]);
        assert_eq!([number("64k"), number("131,072"), number("12 k"), number("x"), number("")], [Some(65536), Some(131072), Some(12288), None, None]);
        for bad in ["ctx", "ctx=", "ctx=lots", "ctx=10", "ctx=9999k", "contxt=4096", "port=0"] {
            assert!(settings(bad).is_err(), "{bad}");
        }
    }
}
fn prof(b: &Buf, n: usize) {
    let t: Vec<_> =
        b.prof.iter().map(|p| p.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e3 / n as f64).collect();
    let s: Vec<_> = PROF.iter().zip(&t).map(|(n, t)| format!("{n} {t:.0}")).collect();
    println!("  us/token: {}  total {:.0}", s.join(", "), t.iter().sum::<f64>());
}
fn top(l: &[f32]) -> u32 {
    l.iter().enumerate().fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0 as u32
}
/// a16 kl <tokens> <reference.f32> <logits.f32>: how far one dump of logits is from another
/// a16 pool: a test of the threads; a16 kern: the kernels' speed
/// a16 tok <model.gguf> text=<file> out=<int32 file>: tokens of a text
/// a16 see <mmproj.gguf> image=<file> [out=<f32 file>] [most=1024] [rounds=3]: the vision tower alone
/// a16 serve <model.gguf> [settings=<file>] [port=8190] [ctx=32768] [mmproj=<file>|off] [most=1024] [follow=1]: the server and chat page
/// a16 gate <model.gguf> [host=127.0.0.1] [key=<file>] [idle=600] and serve's: starts the server when it is asked something, ends it when idle
/// a16 run <model.gguf> tokens=<int32 file> [n=] [block=] [gen=] [rounds=] [dt=] [pt=] [dump= from= step=]
/// The vision file: the one named, or the one beside the model.
fn eye_file(model: &std::path::Path) -> Option<std::path::PathBuf> {
    match arg("mmproj") {
        Some(p) if p == "off" => None,
        Some(p) => Some(p.into()),
        None => {
            let d = std::fs::read_dir(model.parent()?).ok()?;
            let mut v: Vec<_> = d.flatten().map(|e| e.path()).collect();
            v.retain(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("mmproj")));
            v.sort();
            v.into_iter().next()
        }
    }
}
fn eye(model: &std::path::Path) -> Option<vision::Tower> {
    vision::Tower::open(&eye_file(model)?).map_err(|e| eprintln!("no pictures: {e}")).ok()
}
fn see() {
    vision::test();
    let t = vision::Tower::open(std::path::Path::new(&std::env::args().nth(2).unwrap())).unwrap();
    let p = image::decode(&std::fs::read(arg("image").unwrap()).unwrap()).unwrap();
    let (w, h) = vision::fit(p.w, p.h, num("most", 1024));
    println!("{} x {} read at {w} x {h}: {} tokens", p.w, p.h, w * h / vision::CELL / vision::CELL);
    let (p, pool) = (p.resize(w, h), pool::Pool::new(pool::ALL));
    for _ in 0..num("rounds", 3) {
        let i = Instant::now();
        let v = t.see(&pool, num("pt", pool::PT), &p);
        println!("{:.3} s", i.elapsed().as_secs_f64());
        if let Some(o) = arg("out") {
            std::fs::write(o, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
    }
}
fn read_settings() {
    if let Some(f) = arg("settings") {
        let r = std::fs::read_to_string(&f).map_err(|e| e.to_string()).and_then(|x| settings(&x));
        let _ = SETTINGS.set(r.unwrap_or_else(|e| {
            eprintln!("{f}, {e}");
            std::process::exit(1)
        }));
    }
}
/// The launcher: its own options, and the same ones handed on to the engine it starts.
fn gate() {
    read_settings();
    let model = std::env::args().nth(2).expect("a16 gate <first.gguf> [key=<file>] [host=] [idle=]");
    let stop = |e: String| -> ! {
        eprintln!("{e}");
        std::process::exit(1)
    };
    if !std::path::Path::new(&model).is_file() {
        stop(format!("no model at {model}"));
    }
    let keys = arg("key").map_or(vec![], |f| {
        let t = std::fs::read_to_string(&f).unwrap_or_else(|e| stop(format!("{f}: {e}")));
        let v: Vec<String> = t.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        if v.is_empty() { stop(format!("{f} holds no key")) }
        v
    });
    let most = if eye_file(std::path::Path::new(&model)).is_some() { num("most", 1024).clamp(64, model::CELLS as usize) } else { 0 };
    let mine = ["port=", "host=", "key=", "idle=", "follow="];
    let rest = std::env::args().skip(3).filter(|a| !mine.iter().any(|m| a.starts_with(m)));
    gate::run(gate::Conf {
        host: arg("host").unwrap_or("127.0.0.1".into()),
        port: num("port", 8190) as u16,
        keys,
        idle: std::time::Duration::from_secs(num("idle", 600) as u64),
        models: serve::models(num("ctx", 32768), most),
        args: ["serve".to_string(), model].into_iter().chain(rest).collect(),
    })
}
fn main() {
    if std::env::args().nth(1).as_deref() == Some("kern") {
        return kbench();
    }
    if std::env::args().nth(1).as_deref() == Some("kl") {
        return kl();
    }
    if std::env::args().nth(1).as_deref() == Some("pool") {
        return pool_test();
    }
    if std::env::args().nth(1).as_deref() == Some("tok") {
        // a16 tok <model.gguf> text=<file> out=<int32 file>
        let t = Instant::now();
        let tk = tok::Tok::new(&gguf::Gguf::open(std::path::Path::new(&std::env::args().nth(2).unwrap())));
        let (s, mut v) = (std::fs::read_to_string(arg("text").unwrap()).unwrap(), vec![]);
        let l = t.elapsed();
        tk.encode(&s, &mut v);
        let back: Vec<u8> = v.iter().flat_map(|&i| tk.bytes(i).to_vec()).collect();
        println!("{} tokens, back to the same text: {}; loaded in {l:?}, {:?}", v.len(), back == s.as_bytes(), t.elapsed() - l);
        std::fs::write(arg("out").unwrap(), v.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("see") {
        return see();
    }
    if std::env::args().nth(1).as_deref() == Some("gate") {
        return gate();
    }
    let path = std::env::args().nth(2).expect("a16 run <first.gguf> tokens=<file>");
    if std::env::args().nth(1).as_deref() == Some("serve") {
        if num("follow", 0) == 1 {
            sys::follow_parent();
        }
        read_settings();
        let p = path.clone();
        // the tokenizer needs no model: read beside it
        let tk = std::thread::spawn(move || tok::Tok::new(&gguf::Gguf::open(std::path::Path::new(&p))));
        let md: &'static Model = Box::leak(Box::new(Model::load(std::path::Path::new(&path))));
        let c = run::Conf { pt: num("pt", pool::PT), dt: num("dt", pool::DT), block: num("block", 2048), drafts: num("drafts", 3) };
        let eye = eye(std::path::Path::new(&path));
        let most = num("most", 1024).clamp(64, model::CELLS as usize);
        return serve::serve(md, &tk.join().unwrap(), c, num("ctx", 32768), num("port", 8190) as u16, eye, most);
    }
    let t = Instant::now();
    let md: &'static Model = Box::leak(Box::new(Model::load(std::path::Path::new(&path))));
    println!("loaded in {:.1} s", t.elapsed().as_secs_f64());
    let raw = std::fs::read(arg("tokens").unwrap()).unwrap();
    let tk: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = num("n", tk.len()).min(tk.len());
    let (block, dt, pt, gen_n) = (num("block", 2048), num("dt", pool::DT), num("pt", pool::PT), num("gen", 64));
    let pool = pool::Pool::new(pool::ALL);
    let mut st = State::new(n + gen_n + 64);
    let b = Buf::new(block.max(8));
    let l = |i: usize| unsafe { b.logits.sl(i * VOCAB, VOCAB) as &[f32] };
    if let Some(d) = arg("dump") {
        // the logits of the positions from `from` on, `step` (1 to 4) tokens a pass, after reading the rest in blocks
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(d).unwrap());
        let (from, step) = (num("from", 0), num("step", 1));
        st.toks = tk[..n].to_vec();
        while st.pos < from {
            let k = block.min(from - st.pos);
            forward(&pool, pt, md, &mut st, &b, k, Want::None);
        }
        while st.pos < n {
            let k = step.min(n - st.pos);
            forward(&pool, if k <= SMALL { dt } else { pt }, md, &mut st, &b, k, if k <= SMALL { Want::All } else { Want::Last });
            for i in 0..if k <= SMALL { k } else { 1 } {
                f.write_all(unsafe { std::slice::from_raw_parts(l(i).as_ptr() as *const u8, VOCAB * 4) }).unwrap();
            }
        }
        return;
    }
    drop((b, st, pool));
    let c = run::Conf { pt, dt, block, drafts: num("drafts", 3) };
    let mut r = run::Runner::new(md, n + gen_n + 64, c);
    if arg("sizes").is_some() {
        for k in 1..=SMALL {
            r.st.clear();
            r.read(&tk[..n - 160], |_| true);
            prof(&r.b, 1);
            r.st.toks.extend_from_slice(&tk[n - 160..n]);
            prefetch(md, &r.st.toks, n - 160, n);
            for i in 0..160 / k {
                if i == 8 {
                    prof(&r.b, 1);
                }
                r.st.spec = true;
                forward(&r.pool, dt, md, &mut r.st, &r.b, k, Want::All);
                commit(&r.pool, dt, md, &mut r.st, k, k);
            }
            println!("^^ passes of {k}:");
            prof(&r.b, 160 / k - 8);
        }
        return;
    }
    for round in 0..num("rounds", 2) {
        r.st.clear();
        let t = Instant::now();
        r.read(&tk[..n], |_| true);
        let e = t.elapsed().as_secs_f64();
        println!("round {round}: read {n} tokens in {e:.2} s = {:.1} tok/s", n as f64 / e);
        prof(&r.b, n);
        let h = r.logits(0).iter().fold(0u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3).rotate_left(5));
        println!("  last logits {h:016x}");
        let t = Instant::now();
        let mut out = vec![top(r.logits(0))];
        let mut v = vec![];
        r.stats = Default::default();
        while out.len() <= gen_n {
            r.write(*out.last().unwrap(), top, &mut v);
            out.extend_from_slice(&v);
        }
        let (e, k) = (t.elapsed().as_secs_f64(), out.len() - 1);
        println!("round {round}: wrote {k} tokens in {e:.2} s = {:.1} tok/s", k as f64 / e);
        prof(&r.b, r.stats.passes);
        let s = r.stats;
        println!("  {} passes, {} drafted, {} accepted; {}", s.passes, s.drafted, s.accepted, r.times());
        println!("  ids {:?}", &out[..out.len().min(num("show", 24))]);
        println!("  first 300 ids {:016x}", out.iter().take(300).fold(0u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3).rotate_left(5)));
    }
}

/// KL(reference || other) over the positions in nats, top-1 agreement, and the perplexity of the tokens under both.
fn kl() {
    use std::io::Read;
    let a: Vec<String> = std::env::args().skip(2).collect();
    assert!(a.len() == 3, "a16 kl <tokens.i32> <reference.f32> <logits.f32>");
    let raw = std::fs::read(&a[0]).unwrap();
    let tk: Vec<usize> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
    let mut f = [&a[1], &a[2]].map(|p| std::io::BufReader::new(std::fs::File::open(p).unwrap()));
    let n = tk.len();
    for p in &a[1..] {
        assert_eq!(std::fs::metadata(p).unwrap().len() as usize, n * VOCAB * 4, "{p} is not {n} rows of logits");
    }
    let logp = |l: &[f32]| -> Vec<f64> {
        let m = l.iter().fold(f32::MIN, |a, &v| a.max(v)) as f64;
        let z = l.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m;
        l.iter().map(|&v| v as f64 - z).collect()
    };
    let (mut sum, mut worst, mut same, mut nll) = (0f64, 0f64, 0, [0f64; 2]);
    let mut b = vec![0u8; VOCAB * 4];
    for i in 0..n {
        let r: [Vec<f32>; 2] = std::array::from_fn(|j| {
            f[j].read_exact(&mut b).unwrap();
            b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        });
        let l = [logp(&r[0]), logp(&r[1])];
        let d: f64 = l[0].iter().zip(&l[1]).map(|(x, y)| x.exp() * (x - y)).sum();
        sum += d;
        worst = worst.max(d);
        same += (top(&r[0]) == top(&r[1])) as usize;
        if i + 1 < n {
            for j in 0..2 {
                nll[j] -= l[j][tk[i + 1]];
            }
        }
    }
    let k = (n - 1) as f64;
    println!(
        "KL mean {:.3e} max {:.3e} nats, top-1 {same}/{n}, perplexity {:.5} ({:+.2}%)",
        sum / n as f64, worst, (nll[1] / k).exp(), 100.0 * ((nll[1] - nll[0]) / k).exp_m1()
    );
}

/// Jobs of all sizes, close together and after pauses long enough for the threads to park: every item must run once.
fn pool_test() {
    use std::sync::atomic::{AtomicU64, Ordering::*};
    let pool = pool::Pool::new(pool::ALL);
    let (t, mut jobs, mut worst) = (Instant::now(), 0u64, 0.0f64);
    while t.elapsed().as_secs() < 60 {
        let (nt, n) = ([1, 12, pool::ALL, 2, 12, pool::ALL, 7][jobs as usize % 7], jobs as usize % 97);
        let c = AtomicU64::new(0);
        let i = Instant::now();
        pool.run(nt, &|th: &pool::Th| {
            for _ in 0..5 {
                th.each(n, |k| { c.fetch_add(k as u64 + 1, Relaxed); });
            }
        });
        worst = worst.max(i.elapsed().as_secs_f64());
        assert_eq!(c.load(Relaxed), 5 * (n * (n + 1) / 2) as u64);
        jobs += 1;
        if jobs % 5000 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(jobs / 5000 % 12));
        }
    }
    println!("{jobs} jobs right, the slowest took {:.2} ms", worst * 1e3);
}

/// The matrix kernels' speed, over private pieces of an expert's size (in the cache) and of 64 MB (from memory).
#[cfg(target_arch = "x86_64")]
fn kbench() {
    use kern::*;
    use std::sync::atomic::{AtomicU64, Ordering::*};
    let pool = pool::Pool::new(pool::ALL);
    for (what, bits) in [("int8", 8), ("6 bits", 6), ("5 bits", 5), ("4 bits", 4)] {
        for (place, e) in [("cache", 1), ("memory", 64 / pool::ALL)] {
            for nv in [1, 4, 64] {
                let mut line = format!("{what:7} {place:7} {nv:3} vectors:");
                for nt in [1, 6, 12] {
                    let c = AtomicU64::new(0);
                    pool.run(nt, &|th: &pool::Th| unsafe {
                        let (rows, cols) = (64, 2048);
                        let e = e * 8;
                        let w = W8::new(if bits == 8 { rows * e } else { 32 }, cols);
                        let k = Kq::new(if bits == 8 { 4 } else { bits }, rows, cols, if bits == 8 { 1 } else { e });
                        std::ptr::write_bytes(w.p, 1, w.padded() * cols);
                        std::ptr::write_bytes(k.p, 1, k.stride * if bits == 8 { 1 } else { e });
                        let q = vec![3i8; 64 * cols];
                        let (s, b) = (vec![1f32; 64 * segs(cols)], vec![48i32; 64 * cols / 16]);
                        let x: Vec<Vx> = (0..nv).map(|i| Vx { q: q[i * cols..].as_ptr(), s: s[i * segs(cols)..].as_ptr(), b: b[i * cols / 16..].as_ptr(), q2: std::ptr::null(), s2: std::ptr::null(), b2: std::ptr::null() }).collect();
                        let mut y = vec![0f32; nv * rows * e];
                        let o: Vec<*mut f32> = (0..nv).map(|i| y.as_mut_ptr().add(i * rows * e)).collect();
                        th.barrier();
                        let (t, mut n) = (Instant::now(), 0u64);
                        while t.elapsed().as_millis() < 200 {
                            if bits == 8 { w8_vec(&w, 0, rows * e / 16, &x, &o) } else { for i in 0..e { kq_vec(&k, i, 0, rows / 16, &x, &o) } }
                            n += 1;
                        }
                        c.fetch_add((n as f64 * (rows * cols * nv * e) as f64 / t.elapsed().as_secs_f64() / 1e7) as u64, Relaxed);
                    });
                    line += &format!("  {nt:2} threads {:6.1}", c.load(Relaxed) as f64 / 100.0);
                }
                println!("{line} GMAC/s");
            }
        }
    }
}
#[cfg(target_arch = "aarch64")]
/// The batch kernels' speed: which threads do what, over private matrices of an expert's size.
fn kbench() {
    use kern::*;
    use std::sync::atomic::{AtomicU64, Ordering::*};
    let pool = pool::Pool::new(pool::ALL);
    for nt in [1, 12, 18] {
        for rows in [64, 128] {
            let c = AtomicU64::new(0);
            pool.run(nt, &|th: &pool::Th| unsafe {
                let s = sys::alloc::<f32>(16384);
                let v = [0.1f32; 128];
                let mut o = [0f32; 128];
                th.barrier();
                let t = Instant::now();
                for _ in 0..20000 {
                    delta(s, s, rows, v.as_ptr(), v.as_ptr(), v.as_ptr(), 0.9, 0.5, o.as_mut_ptr());
                }
                c.fetch_add(t.elapsed().as_nanos() as u64 / 20000, Relaxed);
            });
            println!("delta {rows} rows, {nt} threads: {} ns", c.load(Relaxed) / nt as u64);
        }
    }
    for (name, rows, cols, nv) in [("1024x2048 by 64", 1024, 2048, 64), ("1024x2048 by 32", 1024, 2048, 32), ("1024x2048 by 16", 1024, 2048, 16), ("2048x512 by 64", 2048, 512, 64), ("512x256 by 32", 512, 256, 32)] {
        for (who, f) in [("sme 1", 0usize), ("sme 3", 1), ("neon 1", 2), ("neon 15", 3), ("sme 3 + neon 15", 4)] {
            let (a, c) = (AtomicU64::new(0), AtomicU64::new(0));
            pool.run(18, &|th: &pool::Th| unsafe {
                let on = match f { 0 => th.id == 0, 1 => th.id < 3, 2 => th.id == 3, 3 => th.id >= 3, _ => true };
                let w = sys::alloc::<i8>(rows * cols);
                let x = sys::alloc::<i8>(nv * cols);
                for i in 0..rows * cols { *w.add(i) = (i * 7 % 251) as i8; }
                for i in 0..nv * cols { *x.add(i) = (i * 5 % 241) as i8; }
                let (rs, xs) = (vec![1f32; rows * segs(cols)], vec![1f32; nv * segs(cols)]);
                let y = sys::alloc::<f32>(rows * nv);
                th.barrier();
                if !on { return; }
                let t = Instant::now();
                let mut n = 0u64;
                while t.elapsed().as_millis() < 300 {
                    mul(th.sme, Pan { p: w, cols, rs: rs.as_ptr() }, 0, rows, Pk { p: x, xs: xs.as_ptr(), n: nv, p2: std::ptr::null(), xs2: std::ptr::null() }, y, rows);
                    n += 1;
                }
                let g = (n as f64 * (rows * cols * nv) as f64 / t.elapsed().as_secs_f64() / 1e9) as u64;
                if th.sme { a.fetch_add(g, Relaxed); } else { c.fetch_add(g, Relaxed); }
            });
            println!("{name:18} {who:16} sme {:5} + neon {:5} GMAC/s", a.load(Relaxed), c.load(Relaxed));
        }
    }
}
