#![allow(clippy::missing_safety_doc, clippy::needless_range_loop)]
mod attn;
#[cfg(gpu)]
mod b32;
#[cfg(target_arch = "aarch64")]
mod bfatt;
mod chat;
mod delta;
#[cfg(target_arch = "aarch64")]
mod dflash;
#[cfg(target_arch = "aarch64")]
mod dit;
#[cfg(target_arch = "aarch64")]
mod draw;
mod gate;
#[cfg(target_arch = "aarch64")]
mod glimmer;
#[cfg(target_arch = "aarch64")]
mod glimrun;
#[cfg(target_arch = "aarch64")]
mod glimchat;
#[cfg(target_arch = "aarch64")]
mod glimeye;
mod gguf;
#[cfg(gpu)]
mod gpu;
#[cfg(gpu)]
mod radeon;
mod image;
#[cfg(target_arch = "aarch64")]
mod ideogram;
mod json;
mod kern;
mod load;
#[cfg(target_arch = "aarch64")]
mod lora;
mod model;
#[cfg(gpu)]
mod nano;
#[cfg(gpu)]
mod nanochat;
#[cfg(target_arch = "aarch64")]
mod npy;
mod paint;
mod song;
mod pool;
#[cfg(target_arch = "aarch64")]
mod q4;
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
#[cfg(target_arch = "aarch64")]
mod zimage;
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
            "nanoctx" => 2048..=131072,
            "port" => 1..=65535,
            "drafts" => 0..=3,
            // (Muse Glimmer's own)
            "guesses" => 0..=31,
            "most" => 64..=4096,
            "block" => 256..=4096,
            "pt" | "dt" => 1..=pool::all(),
            "idle" => 0..=86400,
            "acefit" => 15..=600,
            "ram" => 0..=1024,
            "heat" => 0..=110,
            "mmproj" | "host" | "key" | "card" | "page" | "klein" | "flux3" | "zimage" | "upscaler" | "sd" | "sddevice" | "pictures" | "acestep" | "acelong" | "ace" | "acedevice" | "songs" | "nano" | "peer" => {
                o.push((k, v.to_string()));
                continue;
            }
            _ => return Err(bad("no such setting (ctx, port, mmproj, most, drafts, guesses, block, pt, dt, host, key, page, idle, card, ram, heat, klein, flux3, zimage, upscaler, sd, sddevice, pictures, acestep, acelong, acefit, ace, acedevice, songs, nano, peer, nanoctx)")),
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
/// The memory the experts may take, in bytes; 0: the usual.
fn room() -> usize {
    (arg("ram").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) * 1e9) as usize
}
/// Without an NVIDIA card: whether some experts stay on the SSD.
#[cfg(gpu)]
fn some_far() -> bool {
    (1..gpu::cache::whole()).contains(&room())
}
/// What a pass takes: with a graphics card the processor has half the work, and 4 threads heat a laptop less than all.
fn conf() -> run::Conf {
    let (mut pt, mut dt) = pool::usual();
    #[allow(unused_mut)]
    let mut block = num("block", 2048);
    #[cfg(gpu)]
    if gpu::cuda::cu().is_some() {
        (pt, dt) = (pt.min(4), dt.min(4));
        gpu::heat::watch(num("heat", 94));
        // (longer passes take memory of the card that chats need)
        block = block.min(2048);
    } else if let Some(v) = radeon::vk::vk() {
        println!("{} helps reading", v.name);
        gpu::heat::watch(num("heat", 94));
    }
    (pt, dt) = (num("pt", pt), num("dt", dt));
    run::Conf { pt, dt, block, drafts: num("drafts", 3), room: room() }
}
fn prof(b: &Buf, n: usize) {
    let t: Vec<_> =
        b.prof.iter().map(|p| p.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e3 / n as f64).collect();
    let s: Vec<_> = PROF.iter().zip(&t).map(|(n, t)| format!("{n} {t:.0}")).collect();
    println!("  us/token: {}  total {:.0}", s.join(", "), t.iter().sum::<f64>());
    #[cfg(gpu)]
    if let Some(c) = gpu::cuda::cu() {
        c.tell();
    } else if let Some(v) = radeon::vk::vk() {
        v.tell();
    }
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
        None => eye_beside(model),
    }
}
fn eye_beside(model: &std::path::Path) -> Option<std::path::PathBuf> {
    let d = std::fs::read_dir(model.parent()?).ok()?;
    let mut v: Vec<_> = d.flatten().map(|e| e.path()).collect();
    v.retain(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("mmproj") && !n.to_string_lossy().ends_with(".part")));
    v.sort();
    v.into_iter().next()
}
fn eye(model: &std::path::Path) -> Option<vision::Tower> {
    vision::Tower::open(&eye_file(model)?).map_err(|e| eprintln!("no pictures: {e}")).ok()
}
/// The card for `a16 see`, with memory of its own.
#[cfg(gpu)]
fn eye_alone(t: &vision::Tower, x: load::P<f32>, n: usize, cs: &[f32]) -> Option<Vec<f32>> {
    static ROOM: std::sync::OnceLock<[(u64, usize); 2]> = std::sync::OnceLock::new();
    let cu = gpu::cuda::cu()?;
    cu.here();
    let room = ROOM.get_or_init(|| [71 << 20, 119 << 20].map(|n| (cu.alloc(n), n)));
    let v = gpu::eye::see(cu, *room, t, x, n, cs);
    cu.tell();
    v
}
#[cfg(not(gpu))]
fn eye_alone(_: &vision::Tower, _: load::P<f32>, _: usize, _: &[f32]) -> Option<Vec<f32>> {
    None
}
fn see() {
    vision::test();
    let t = vision::Tower::open(std::path::Path::new(&std::env::args().nth(2).unwrap())).unwrap();
    let p = image::decode(&std::fs::read(arg("image").unwrap()).unwrap()).unwrap();
    let (w, h) = vision::fit(p.w, p.h, num("most", 1024));
    println!("{} x {} read at {w} x {h}: {} tokens", p.w, p.h, w * h / vision::CELL / vision::CELL);
    let (p, pool) = (p.resize(w, h), pool::Pool::new(pool::all()));
    for _ in 0..num("rounds", 3) {
        let i = Instant::now();
        let v = t.see(&pool, num("pt", pool::usual().0), &p, eye_alone);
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
    let mine = ["port=", "host=", "key=", "page=", "idle=", "follow=", "klein=", "flux3=", "zimage=", "upscaler=", "sd=", "sddevice=", "pictures=", "acestep=", "acelong=", "acefit=", "ace=", "acedevice=", "songs=", "nano=", "peer=", "nanoctx="];
    // the image models: a folder for each, and stable-diffusion.cpp's sd-cli
    let files = |k: &str| arg(k).map(|d| paint::Files::find(std::path::Path::new(&d)).unwrap_or_else(|e| stop(format!("{k}: {e}"))));
    let (klein, flux3, zimage) = (files("klein"), files("flux3"), files("zimage"));
    let paint = (klein.is_some() || flux3.is_some() || zimage.is_some()).then(|| {
        let need = |k: &str| arg(k).unwrap_or_else(|| stop(format!("pictures need the setting {k} too")));
        let sd = std::path::PathBuf::from(need("sd"));
        if !sd.is_file() { stop(format!("sd: no program at {}", sd.display())) }
        let upscaler = arg("upscaler").map(std::path::PathBuf::from);
        if let Some(f) = upscaler.as_ref().filter(|f| !f.is_file()) { stop(format!("upscaler: no file at {}", f.display())) }
        paint::Conf { sd, device: arg("sddevice"), klein, flux3, zimage, upscaler, out: need("pictures").into() }
    });
    // the song model: its folder, and acestep.cpp's programs
    let song = arg("acestep").map(|d| {
        let need = |k: &str| arg(k).unwrap_or_else(|| stop(format!("songs need the setting {k} too")));
        let c = song::Conf { models: d.into(), long: arg("acelong").map(|l| (num("acefit", 225), l.into())), ace: need("ace").into(), device: arg("acedevice"), out: need("songs").into() };
        c.check().unwrap_or_else(|e| stop(format!("acestep: {e}")));
        c
    });
    let rest = std::env::args().skip(3).filter(|a| !mine.iter().any(|m| a.starts_with(m)));
    let model = vec!["serve".to_string(), model].into_iter().chain(rest).collect();
    let (mut models, mut args) = (vec![serve::entry(&serve::QWEN, num("ctx", 32768), most).text(false)], vec![model]);
    // Mistral 5 Nano, on this computer and a second one
    if let Some(f) = arg("nano") {
        if !cfg!(gpu) { stop("nano: only the version for NVIDIA cards has it".into()) }
        if !std::path::Path::new(&f).is_file() { stop(format!("nano: no model at {f}")) }
        let Some(peer) = arg("peer") else { stop("nano needs the setting peer too: <address>:<port> of the computer that runs a16 nano-help".into()) };
        let ctx = num("nanoctx", 65536);
        let most = if eye_beside(std::path::Path::new(&f)).is_some() { num("most", 1024).max(64) } else { 0 };
        models.push(serve::entry(&serve::NANO, ctx, most).text(false));
        args.push(vec!["serve".into(), f, format!("peer={peer}"), format!("ctx={ctx}"), format!("most={}", most.max(64))]);
    }
    gate::run(gate::Conf {
        host: arg("host").unwrap_or("127.0.0.1".into()),
        port: num("port", 8190) as u16,
        keys,
        page: arg("page").is_none_or(|v| !v.eq_ignore_ascii_case("off")),
        idle: std::time::Duration::from_secs(num("idle", 600) as u64),
        models,
        args,
        second: serve::NANO.name,
        paint,
        song,
    })
}
fn main() {
    #[cfg(target_arch = "aarch64")]
    if matches!(std::env::args().nth(1).as_deref(), Some("draw" | "ideogram")) {
        return draw::cli();
    }
    #[cfg(target_arch = "aarch64")]
    if std::env::args().nth(1).as_deref() == Some("q4") {
        return q4::bench(num("pt", 0));
    }
    #[cfg(target_arch = "aarch64")]
    if std::env::args().nth(1).as_deref() == Some("glimmer") {
        let raw = std::fs::read(arg("tokens").unwrap()).unwrap();
        let mut tk: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        tk.truncate(num("n", tk.len()));
        return glimrun::cli(&std::env::args().nth(2).unwrap(), tk);
    }
    #[cfg(gpu)]
    if std::env::args().nth(1).as_deref() == Some("nano-see") {
        return nano::eye::alone(&std::env::args().nth(2).unwrap(), &arg("image").expect("image=<file>"), arg("out").as_deref(), num("most", 1024));
    }
    #[cfg(gpu)]
    if std::env::args().nth(1).as_deref() == Some("nano-help") {
        return nano::pair::help(&std::env::args().nth(2).unwrap(), &arg("at").expect("at=<address>:<port>"), num("ram", 0) * 1_000_000_000, num("pt", nanochat::threads()), nanochat::drafter(&std::env::args().nth(2).unwrap()).as_deref());
    }
    #[cfg(gpu)]
    if std::env::args().nth(1).as_deref() == Some("nano") {
        let raw = std::fs::read(arg("tokens").unwrap()).unwrap();
        let mut tk: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        tk.truncate(num("n", tk.len()));
        return nano::cli(&std::env::args().nth(2).unwrap(), tk, arg);
    }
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
    if std::env::args().nth(1).as_deref() == Some("card") {
        read_settings();
        #[cfg(gpu)]
        gpu::cuda::look();
        #[cfg(not(gpu))]
        std::process::exit(1);
    }
    let path = std::env::args().nth(2).expect("a16 run <first.gguf> tokens=<file>");
    if std::env::args().nth(1).as_deref() == Some("serve") {
        if num("follow", 0) == 1 {
            sys::follow_parent();
        }
        #[cfg(target_os = "linux")]
        if let Some(p) = arg("launcher").and_then(|p| p.parse().ok()) {
            sys::follow(p);
        }
        read_settings();
        #[cfg(gpu)]
        if nano::is(&gguf::Gguf::open(std::path::Path::new(&path))) {
            return nanochat::serve(&path, num("ctx", 16384), num("port", 8190) as u16);
        }
        #[cfg(target_arch = "aarch64")]
        if glimmer::is(&gguf::Gguf::open(std::path::Path::new(&path))) {
            return glimchat::serve(std::path::Path::new(&path), num("ctx", 32768), num("port", 8190) as u16, num("most", 1024).clamp(64, 4096));
        }
        let p = path.clone();
        // the tokenizer needs no model: read beside it
        let tk = std::thread::spawn(move || tok::Tok::new(&gguf::Gguf::open(std::path::Path::new(&p))));
        let md: &'static Model = Box::leak(Box::new(Model::load(std::path::Path::new(&path))));
        let c = conf();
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
    let c = conf();
    let run::Conf { pt, dt, block, .. } = c;
    let gen_n = num("gen", 64);
    let mut r = run::Runner::new(md, num("ctx", n + gen_n + 64), c);
    if let Some(d) = arg("dump") {
        // the logits of the positions from `from` on, `step` (1 to 4) tokens a pass, after reading the rest in blocks
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(d).unwrap());
        let (from, step) = (num("from", 0), num("step", 1));
        r.st.toks = tk[..n].to_vec();
        while r.st.pos < from {
            let k = block.min(from - r.st.pos);
            r.forward(pt, k, Want::None);
        }
        while r.st.pos < n {
            let k = step.min(n - r.st.pos);
            r.forward(if k <= SMALL { dt } else { pt }, k, if k <= SMALL { Want::All } else { Want::Last });
            for i in 0..if k <= SMALL { k } else { 1 } {
                f.write_all(unsafe { std::slice::from_raw_parts(r.logits(i).as_ptr() as *const u8, VOCAB * 4) }).unwrap();
            }
        }
        return;
    }
    if arg("sizes").is_some() {
        for k in 1..=SMALL {
            r.clear();
            r.read(&tk[..n - 160], |_| true);
            prof(&r.b, 1);
            r.st.toks.extend_from_slice(&tk[n - 160..n]);
            prefetch(md, &r.st.toks, n - 160, n);
            for i in 0..160 / k {
                if i == 8 {
                    prof(&r.b, 1);
                }
                r.st.spec = true;
                r.forward(dt, k, Want::All);
                r.commit(k, k);
            }
            println!("^^ passes of {k}:");
            prof(&r.b, 160 / k - 8);
        }
        return;
    }
    for round in 0..num("rounds", 2) {
        r.clear();
        let t = Instant::now();
        r.read(&tk[..n], |_| true);
        let e = t.elapsed().as_secs_f64();
        println!("round {round}: read {n} tokens in {e:.2} s = {:.1} tok/s", n as f64 / e);
        prof(&r.b, n);
        let h = r.logits(0).iter().fold(0u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3).rotate_left(5));
        println!("  last logits {h:016x}");
        #[cfg(gpu)]
        if let Some(c) = &r.card {
            println!("  {}", c.times());
        }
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
    let pool = pool::Pool::new(pool::all());
    let (t, mut jobs, mut worst) = (Instant::now(), 0u64, 0.0f64);
    while t.elapsed().as_secs() < 60 {
        let (nt, n) = ([1, 12, pool::all(), 2, 12, pool::all(), 7][jobs as usize % 7], jobs as usize % 97);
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
    let pool = pool::Pool::new(pool::all());
    for (what, bits) in [("int8", 8), ("6 bits", 6), ("5 bits", 5), ("4 bits", 4)] {
        for (place, e) in [("cache", 1), ("memory", 64 / pool::all())] {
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
    let pool = pool::Pool::new(pool::all());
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
