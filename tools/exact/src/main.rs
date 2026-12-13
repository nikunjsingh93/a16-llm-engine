#![allow(clippy::missing_safety_doc, clippy::needless_range_loop)]
mod gguf;
mod kern;
mod load;
mod model;
mod pool;
mod sys;
use load::{Model, VOCAB};
use model::*;
use std::time::Instant;

fn arg(k: &str) -> Option<String> {
    std::env::args().find_map(|a| a.strip_prefix(&format!("{k}=")).map(|s| s.to_string()))
}
fn num(k: &str, d: usize) -> usize {
    arg(k).and_then(|v| v.parse().ok()).unwrap_or(d)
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
/// hp=2: products in f32 on the file's own weights, for all parts or those named in the variable GOLD (comma separated:
/// mixup, mixdown, inject, rec, att, expert, shared, head). hp=1: prints each part's rounding error. hp=0: rounded.
/// a16 run <model.gguf> tokens=<int32 file> [n=] [block=] [gen=] [rounds=] [dt=] [pt=] [dump= from= step=]
fn main() {
    let path = std::env::args().nth(2).expect("a16 run <first.gguf> tokens=<file>");
    let t = Instant::now();
    let md = Model::load(std::path::Path::new(&path));
    println!("loaded in {:.1} s", t.elapsed().as_secs_f64());
    let raw = std::fs::read(arg("tokens").unwrap()).unwrap();
    let tk: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = num("n", tk.len()).min(tk.len());
    let (block, dt, pt, gen_n) = (num("block", 512), num("dt", 9), num("pt", 18), num("gen", 64));
    let pool = pool::Pool::new(18);
    kern::HP.store(num("hp", 0) as u32, std::sync::atomic::Ordering::Relaxed);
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
            forward(&pool, pt, &md, &mut st, &b, k, Want::None);
        }
        while st.pos < n {
            let k = step.min(n - st.pos);
            forward(&pool, if k <= SMALL { dt } else { pt }, &md, &mut st, &b, k, if k <= SMALL { Want::All } else { Want::Last });
            for i in 0..if k <= SMALL { k } else { 1 } {
                f.write_all(unsafe { std::slice::from_raw_parts(l(i).as_ptr() as *const u8, VOCAB * 4) }).unwrap();
            }
        }
        for (n, e) in kern::ERR.lock().unwrap().iter() { println!("{n:22} total {:.4}  activations {:.4}  weights {:.4}", (e[1] / e[0]).sqrt(), (e[2] / e[0]).sqrt(), (e[3] / e[0]).sqrt()); }
        return;
    }
    for round in 0..num("rounds", 2) {
        st.clear();
        st.toks = tk[..n].to_vec();
        let t = Instant::now();
        prefetch(&md, &st.toks, 0, n);
        while st.pos < n {
            let k = block.min(n - st.pos);
            let want = if st.pos + k == n { Want::Last } else { Want::None };
            forward(&pool, pt, &md, &mut st, &b, k, want);
        }
        let e = t.elapsed().as_secs_f64();
        println!("round {round}: read {n} tokens in {e:.2} s = {:.1} tok/s", n as f64 / e);
        prof(&b, n);
        let t = Instant::now();
        let mut out = vec![];
        for _ in 0..gen_n {
            let x = top(l(0));
            out.push(x);
            st.toks.push(x);
            forward(&pool, dt, &md, &mut st, &b, 1, Want::Last);
        }
        let e = t.elapsed().as_secs_f64();
        println!("round {round}: wrote {gen_n} tokens in {e:.2} s = {:.1} tok/s", gen_n as f64 / e);
        prof(&b, gen_n.max(1));
        println!("  ids {:?}", &out[..out.len().min(24)]);
    }
}
