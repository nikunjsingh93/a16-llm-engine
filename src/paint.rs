//! Pictures through the launcher: a chat message that asks for a picture ("create an image of ...") or for a change to the last one is
//! answered by stable-diffusion.cpp's `sd-cli`, with FLUX.2 Klein or Z-Image-Turbo, instead of the engine. The reply holds a link
//! to the picture, so a chat stays small and a later message can name the picture to edit.
use crate::chat::{self, NOTE};
use crate::json::J;
use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{RecvTimeoutError::Timeout, channel};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Klein,
    ZImage,
}
/// One image model's files.
pub struct Files {
    model: PathBuf,
    text: PathBuf,
    vae: PathBuf,
}
impl Files {
    /// A folder with the model (.gguf), its text model (qwen....gguf) and its decoder (.safetensors).
    pub fn find(dir: &Path) -> Result<Files, String> {
        let d = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut v: Vec<_> = d.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
        v.sort();
        let low = |p: &PathBuf| p.file_name().unwrap().to_string_lossy().to_ascii_lowercase();
        let one = |what: &str, f: &dyn Fn(&str) -> bool| {
            v.iter().find(|p| f(&low(p))).cloned().ok_or(format!("{}: no {what} there", dir.display()))
        };
        Ok(Files {
            model: one("image model (.gguf)", &|n| n.ends_with(".gguf") && !n.starts_with("qwen"))?,
            text: one("text model (qwen....gguf)", &|n| n.ends_with(".gguf") && n.starts_with("qwen"))?,
            vae: one("decoder (.safetensors)", &|n| n.ends_with(".safetensors"))?,
        })
    }
}
pub struct Conf {
    pub sd: PathBuf,
    /// sd-cli's name for the card (`sd-cli --list-devices`); none: its own choice
    pub device: Option<String>,
    pub klein: Option<Files>,
    pub zimage: Option<Files>,
    /// where the pictures are kept
    pub out: PathBuf,
}

/// What a message asks for.
#[derive(Debug, PartialEq)]
pub struct Want {
    pub edit: bool,
    pub kind: Option<Kind>,
    /// the side of a square with as many pixels
    pub size: Option<usize>,
    pub ratio: Option<(usize, usize)>,
    pub prompt: String,
    /// the pictures to work from: data URLs, or the id of one made here
    pub from: Vec<String>,
}
const RATIOS: [&str; 11] = ["1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "21:9", "9:21", "5:4", "4:5"];
const SIZES: [usize; 9] = [256, 512, 640, 768, 1024, 1280, 1536, 1792, 2048];
/// The largest picture, and the most pixels the picture and those it starts from may have together: what fits in 4 GB (2048 does not).
const MOST: usize = 1792;
const NOUNS: [&str; 10] = ["image", "picture", "photo", "photograph", "pic", "illustration", "painting", "drawing", "wallpaper", "portrait"];
const MAKE: [&str; 7] = ["create", "generate", "make", "draw", "paint", "render", "give"];
const EDIT: [&str; 20] = [
    "edit", "change", "make", "add", "remove", "replace", "turn", "put", "give", "erase", "delete", "swap", "recolor", "recolour", "modify",
    "adjust", "convert", "crop", "zoom", "move",
];
const POLITE: [&str; 18] =
    ["hey", "hi", "hello", "please", "can", "could", "would", "will", "you", "now", "ok", "okay", "then", "and", "so", "also", "qwen", "just"];
/// Words that may stand between "create" and "image".
const STYLE: [&str; 36] = [
    "me", "us", "a", "an", "the", "one", "new", "another", "simple", "realistic", "photorealistic", "square", "wide", "tall", "landscape", "vertical",
    "horizontal", "color", "colour", "colorful", "colourful", "black", "white", "and", "&", "small", "large", "big", "high", "quality", "detailed",
    "beautiful", "nice", "digital", "cartoon", "cinematic",
];
/// What follows "image" when a picture is meant ("create an image viewer" is not one).
const OF: [&str; 8] = ["of", "showing", "depicting", "featuring", "where", "with", "that", "which"];

fn low(w: &str) -> String {
    w.trim_matches(|c: char| ",.;:!?()[]*\u{201c}\u{201d}\"'`".contains(c)).to_lowercase()
}
/// 1024x768
fn sides(w: &str) -> Option<(usize, usize)> {
    let (a, b) = w.trim_end_matches("px").split_once(['x', '\u{d7}'])?;
    let (a, b) = (a.parse().ok()?, b.parse().ok()?);
    ((128..=4096).contains(&a) && (128..=4096).contains(&b)).then_some((a, b))
}
fn model(w: &[String]) -> Option<(Kind, usize)> {
    let next = |i: usize| w.get(i).map_or("", |x| x.as_str());
    let (k, mut n) = match next(0) {
        "klein" => (Kind::Klein, 1),
        "flux" | "flux2" | "flux.2" | "flux-2" if next(1) == "klein" => (Kind::Klein, 2),
        "zimage" | "z-image" | "z-image-turbo" | "zimage-turbo" => (Kind::ZImage, 1),
        "z" if next(1) == "image" => (Kind::ZImage, 2),
        _ => return None,
    };
    while matches!(next(n), "4b" | "turbo" | "model") {
        n += 1;
    }
    Some((k, n))
}
/// Takes the size, the shape and the model's name out of a text; what is in quotes stays as it is.
fn settings(text: &str) -> (Vec<String>, Want) {
    let words: Vec<&str> = text.split_whitespace().collect();
    let lows: Vec<String> = words.iter().map(|w| low(w)).collect();
    let mut o = Want { edit: false, kind: None, size: None, ratio: None, prompt: String::new(), from: vec![] };
    let (mut kept, mut quoted, mut i) = (Vec::<String>::new(), false, 0);
    // a removed setting takes the words that led to it along, and leaves its colon or comma
    let cut = |kept: &mut Vec<String>, lead: &[&str], last: &str| {
        while kept.last().is_some_and(|k| lead.contains(&k.to_lowercase().as_str())) {
            kept.pop();
        }
        if let (Some(k), Some(c)) = (kept.last_mut(), last.chars().last().filter(|c| ":,.".contains(*c))) {
            if !k.ends_with([':', ',', '.']) { k.push(c) }
        }
    };
    while i < words.len() {
        let (w, l) = (words[i], lows[i].as_str());
        let marks = w.chars().filter(|c| "\"\u{201c}\u{201d}".contains(*c)).count();
        if quoted || marks > 0 {
            quoted ^= marks % 2 == 1;
            kept.push(w.into());
            i += 1;
            continue;
        }
        let lead = ["in", "at", "with", "and", "a", "an", "aspect", "ratio", "size", "resolution", "size:", "ratio:"];
        let mut n = 0;
        if RATIOS.contains(&l) {
            let (a, b) = l.split_once(':').unwrap();
            o.ratio = Some((a.parse().unwrap(), b.parse().unwrap()));
            n = 1;
        } else if let Some((a, b)) = sides(l) {
            o.size = Some(((a * b) as f64).sqrt() as usize);
            o.ratio = Some((a, b));
            n = 1;
        } else if let Some(x) = l.trim_end_matches("px").parse().ok().filter(|x| SIZES.contains(x)) {
            o.size = Some(x);
            n = 1;
        }
        if n > 0 {
            while lows.get(i + n).is_some_and(|x| ["aspect", "ratio", "px", "pixels", "size", "resolution"].contains(&x.as_str())) {
                n += 1;
            }
            cut(&mut kept, &lead, words[i + n - 1]);
            i += n;
            continue;
        }
        let use_ = ["use", "using", "with", "via", "in", "by", "on", "through"];
        let led = kept.last().is_none_or(|k| use_.contains(&k.to_lowercase().as_str()));
        if let Some((k, mut n)) = model(&lows[i..]).filter(|_| led) {
            o.kind = Some(k);
            let last = words[i + n - 1];
            // "use klein to create ..."
            if matches!(lows.get(i + n).map(|x| x.as_str()), Some("to" | "and")) && kept.len() < 3 { n += 1 }
            cut(&mut kept, &use_, last);
            i += n;
            continue;
        }
        kept.push(w.into());
        i += 1;
    }
    (kept, o)
}
/// The id in a link to a picture made here, the last one of a text.
fn link(t: &str) -> Option<String> {
    let i = t.rfind("/images/")? + 8;
    t.get(i..).and_then(|x| x.split_once(".png")).map(|x| x.0).filter(|x| is_id(x)).map(String::from)
}
pub fn is_id(x: &str) -> bool {
    x.len() == 32 && x.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
/// What the last message asks for, if it is a picture; None: the engine answers.
pub fn want(msgs: &[J]) -> Option<Want> {
    let m = msgs.last().filter(|m| m.get("role").str() == Some("user"))?;
    let text = chat::body(m);
    let text = text.rfind(NOTE).map_or(text.as_str(), |i| &text[..i]);
    let (kept, mut o) = settings(text);
    let l: Vec<String> = kept.iter().map(|w| low(w)).collect();
    let at = l.iter().position(|w| !POLITE.contains(&w.as_str()))?;
    let said: Vec<_> = msgs.iter().filter(|m| m.get("role").str() == Some("assistant")).map(chat::body).collect();
    let mine: Vec<String> = m.get("content").arr().iter().filter_map(|p| chat::picture(m, p)).map(String::from).collect();
    // "create a wide picture of ..."
    if MAKE.contains(&l[at].as_str()) {
        let noun = (at + 1..l.len()).find(|&i| !STYLE.contains(&l[i].as_str()) || (NOUNS.contains(&l[i].as_str()) && i + 1 == l.len()));
        if let Some(i) = noun.filter(|&i| NOUNS.contains(&l[i].as_str())) {
            if kept[i].ends_with([':', ',']) && i + 1 < l.len() || l.get(i + 1).is_some_and(|x| OF.contains(&x.as_str())) {
                let from = at + 1 + l[at + 1..].iter().take_while(|w| *w == "me" || *w == "us").count();
                o.prompt = kept[from..].join(" ");
                o.from = mine;
                return Some(o);
            }
        }
    }
    // "make it night", after a picture; "edit this photo so that ...", with one attached or further back
    if !EDIT.contains(&l[at].as_str()) {
        return None;
    }
    let near = l[at + 1..].iter().take(5).position(|w| NOUNS.contains(&w.as_str())).map(|i| at + 1 + i);
    let named = near.is_some_and(|i| l[at] == "edit" || ["this", "that", "attached", "last"].contains(&l[i - 1].as_str()));
    let last = said.last().and_then(|t| link(t));
    o.from = match (mine.is_empty(), named, last) {
        (false, true, _) => mine,
        (true, _, Some(x)) => vec![x],
        (true, true, None) => vec![said.iter().rev().find_map(|t| link(t))?],
        _ => return None,
    };
    o.edit = true;
    o.prompt = kept[at..].join(" ");
    Some(o)
}
/// Width and height with about size x size pixels, in steps of 16.
pub fn dims(size: usize, (a, b): (usize, usize)) -> (usize, usize) {
    let r = (a as f64 / b as f64).clamp(1.0 / 3.0, 3.0).sqrt();
    let f = |x: f64| ((x / 16.0).round() as usize * 16).max(64);
    let size = size.clamp(256, MOST) as f64;
    (f(size * r), f(size / r))
}

pub struct Made {
    pub id: String,
    pub about: String,
}
/// A number nobody can guess: the standard library's hash tables are seeded by the system.
fn random() -> u64 {
    use std::hash::{BuildHasher, Hasher, RandomState};
    RandomState::new().build_hasher().finish()
}
/// "3/4" of a progress line
fn step(l: &str) -> Option<(usize, usize)> {
    let x = l.trim_start().strip_prefix('|')?.split_once('|')?.1.split(" - ").next()?;
    let (a, b) = x.trim().split_once('/')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}
/// Files removed again when the job ends, however it ends.
struct Temp(Vec<PathBuf>);
impl Drop for Temp {
    fn drop(&mut self) {
        for p in &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}
/// Makes the picture. `tell` hears of each step, and is asked four times a second whether anyone still waits. Ok(None): nobody did.
pub fn make(c: &Conf, q: &Want, tell: &mut dyn FnMut(Option<(usize, usize)>) -> bool) -> Result<Option<Made>, String> {
    let t = Instant::now();
    // (only Klein can start from a picture)
    let first = if q.from.is_empty() { q.kind.unwrap_or(Kind::Klein) } else { Kind::Klein };
    let (kind, f) = match (first, &c.klein, &c.zimage) {
        (Kind::Klein, Some(f), _) => (Kind::Klein, f),
        (Kind::Klein, None, _) if !q.from.is_empty() => return Err("editing needs FLUX.2 Klein, which is not set up here".into()),
        (Kind::ZImage, _, Some(f)) => (Kind::ZImage, f),
        (_, Some(f), _) if q.kind.is_none() => (Kind::Klein, f),
        (_, _, Some(f)) if q.kind.is_none() => (Kind::ZImage, f),
        _ => return Err("this image model is not set up here".into()),
    };
    std::fs::create_dir_all(&c.out).map_err(|e| format!("{}: {e}", c.out.display()))?;
    let id = format!("{:016x}{:016x}", random(), random());
    let (part, done) = (c.out.join(format!("{id}.part.png")), c.out.join(format!("{id}.png")));
    let mut temp = Temp(vec![part.clone()]);
    let (mut refs, mut shape, mut used) = (vec![], None, 0);
    for (i, u) in q.from.iter().take(4).enumerate() {
        let b = if is_id(u) {
            std::fs::read(c.out.join(format!("{u}.png"))).map_err(|_| "the picture to edit is not here any more")?
        } else {
            let d = u.strip_prefix("data:").and_then(|u| u.split_once(";base64,")).ok_or("a picture is sent as a data URL: data:image/png;base64,...")?;
            crate::image::base64(d.1).ok_or("a picture's base64 is broken")?
        };
        let p = crate::image::decode(&b)?;
        shape = shape.or(Some((p.w, p.h)));
        // (sd-cli takes them at their full size, and a camera's picture would not fit)
        let side = ((p.w * p.h) as f64).sqrt().min(if q.from.len() > 1 { 640.0 } else { 1024.0 }) as usize;
        let (w, h) = dims(side, (p.w, p.h));
        used += w * h;
        let x = c.out.join(format!("{id}.{i}.png"));
        temp.0.push(x.clone());
        std::fs::write(&x, p.resize(w, h).png()).map_err(|e| e.to_string())?;
        refs.push(x);
    }
    // an edit keeps the picture's shape, and its size up to 1024 x 1024
    let own = shape.map_or(1024, |(w, h)| ((w * h) as f64).sqrt().round().clamp(512.0, 1024.0) as usize);
    let (w, h) = dims(q.size.unwrap_or(own).min(((MOST * MOST - used) as f64).sqrt() as usize), q.ratio.or(shape).unwrap_or((3, 2)));
    let seed = random() % 1_000_000_000;
    let mut p = Command::new(&c.sd);
    if let Some(d) = c.sd.parent() {
        p.env("LD_LIBRARY_PATH", d);
    }
    if let Some(d) = &c.device {
        p.arg("--backend").arg(d);
    }
    p.arg("--diffusion-model").arg(&f.model).arg("--llm").arg(&f.text).arg("--vae").arg(&f.vae);
    p.args(["--offload-to-cpu", "--cfg-scale", "1.0", "--sampling-method", "euler", "--steps", if kind == Kind::Klein { "4" } else { "8" }]);
    p.args(["-W", &w.to_string(), "-H", &h.to_string(), "--seed", &seed.to_string()]);
    // (decoding more than this at once does not fit in 4 GB)
    if w * h > 340_000 {
        p.arg("--vae-tiling");
    }
    for r in &refs {
        p.arg("-r").arg(r);
    }
    p.arg("-p").arg(&q.prompt).arg("-o").arg(&part);
    let mut k = p.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("{}: {e}", c.sd.display()))?;
    let (tx, rx) = channel();
    let pipes: [Box<dyn Read + Send>; 2] = [Box::new(k.stdout.take().unwrap()), Box::new(k.stderr.take().unwrap())];
    for mut r in pipes {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let (mut b, mut l) = ([0u8; 4096], vec![]);
            while let Ok(n @ 1..) = r.read(&mut b) {
                for &c in &b[..n] {
                    let end = c == b'\n' || c == b'\r';
                    if !end {
                        l.push(c);
                    }
                    // (a step's line ends with "clear the rest"; its line break comes only with the next step)
                    if (end || l.ends_with(b"\x1b[K")) && !l.is_empty() {
                        let _ = tx.send(String::from_utf8_lossy(&std::mem::take(&mut l)).into_owned());
                    }
                }
            }
        });
    }
    drop(tx);
    let (mut tail, mut heard) = (VecDeque::new(), Instant::now());
    loop {
        let mut now = None;
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(l) => {
                // (decoding in tiles counts too, but not to the model's steps)
                now = step(&l).filter(|x| x.1 == if kind == Kind::Klein { 4 } else { 8 });
                if tail.len() == 12 { tail.pop_front(); }
                tail.push_back(l);
            }
            Err(Timeout) => {}
            Err(_) => break,
        }
        if now.is_some() || heard.elapsed().as_millis() >= 250 {
            heard = Instant::now();
            let late = t.elapsed().as_secs() > 1200;
            if late || !tell(now) {
                let _ = k.kill();
                let _ = k.wait();
                return if late { Err("the picture took over 20 minutes and was stopped".into()) } else { Ok(None) };
            }
        }
    }
    let e = k.wait().map_err(|e| e.to_string())?;
    if !e.success() || !part.is_file() {
        println!("sd-cli ended with {e}:");
        tail.iter().for_each(|l| println!("  {l}"));
        return Err("the picture could not be made: see the launcher's log".into());
    }
    std::fs::rename(&part, &done).map_err(|e| e.to_string())?;
    let name = if kind == Kind::Klein { "FLUX.2 Klein" } else { "Z-Image-Turbo" };
    let why = if q.kind == Some(Kind::ZImage) && kind == Kind::Klein { " (Z-Image cannot edit)" } else { "" };
    let about = format!("{name}{why}, {w} \u{d7} {h}, {:.0} s", t.elapsed().as_secs_f64());
    println!("made a picture: {about}");
    Ok(Some(Made { id, about }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{obj, s};
    const ID: &str = "0123456789abcdef0123456789abcdef";
    fn user(t: &str) -> J {
        obj([("role", s("user")), ("content", s(t))])
    }
    fn ask(t: &str) -> Option<Want> {
        want(&[user(t)])
    }
    fn after(t: &str) -> Option<Want> {
        let a = obj([("role", s("assistant")), ("content", s(&format!("![picture](http://x:1/images/{ID}.png)\n\nKlein")))]);
        want(&[user("create an image of a cat"), a, user(t)])
    }
    #[test]
    fn asks_for_a_picture() {
        let x = ask("Create a picture of a red boat, 512, 3:2").unwrap();
        assert_eq!((x.edit, x.kind, x.size, x.ratio, x.prompt.as_str()), (false, None, Some(512), Some((3, 2)), "a picture of a red boat,"));
        let x = ask("use z image to generate an image of a shop with a sign \"OPEN 512 at 3:2\" in 16:9 aspect ratio at 1024px").unwrap();
        assert_eq!((x.kind, x.size, x.ratio), (Some(Kind::ZImage), Some(1024), Some((16, 9))));
        assert_eq!(x.prompt, "an image of a shop with a sign \"OPEN 512 at 3:2\"");
        let x = ask("can you please make me a photorealistic 1:1 photo with klein: two dogs").unwrap();
        assert_eq!((x.kind, x.ratio, x.prompt.as_str()), (Some(Kind::Klein), Some((1, 1)), "a photorealistic photo: two dogs"));
        let x = ask("Generate an image 1024x768 of a cat using z-image-turbo").unwrap();
        assert_eq!((x.size, x.ratio, x.prompt.as_str()), (Some(886), Some((1024, 768)), "an image of a cat"));
        // (JoltDesk's note is not part of it)
        let x = ask("Create an image of a cat\n<bolt_permission_state>use z-image 512").unwrap();
        assert_eq!((x.kind, x.prompt.as_str()), (None, "an image of a cat"));
    }
    #[test]
    fn leaves_the_rest_to_the_engine() {
        for t in [
            "hello", "", "create an image viewer in React", "make a docker image of my app", "create an image component with a caption",
            "write a prompt to create an image of a cat", "how do I generate an image of a chart in Python?", "make it faster", "add a dark mode",
            "edit the image", "change this photo", "draw conclusions from this", "generate images of cats for my dataset",
        ] {
            assert_eq!(ask(t), None, "{t}");
        }
        assert_eq!(after("what is in this picture?"), None);
        // a tool's result, in an agent's loop
        assert_eq!(want(&[user("create an image of a cat"), obj([("role", s("tool")), ("content", s("ok"))])]), None);
    }
    #[test]
    fn edits() {
        let x = after("make it night and add snow, use klein").unwrap();
        assert_eq!((x.edit, x.kind, x.from, x.prompt.as_str()), (true, Some(Kind::Klein), vec![ID.to_string()], "make it night and add snow,"));
        assert!(!after("create an image of a dog").unwrap().edit);
        assert_eq!(after("create an image of a dog").unwrap().from.len(), 0);
        let pic = obj([("type", s("image_url")), ("image_url", obj([("url", s("data:image/png;base64,AA=="))]))]);
        let with = |t: &str| want(&[obj([("role", s("user")), ("content", J::Arr(vec![obj([("type", s("text")), ("text", s(t))]), pic.clone()]))])]);
        assert_eq!(with("edit this photo: remove the car").unwrap().from, ["data:image/png;base64,AA=="]);
        assert!(!with("create an image of this cat with a hat").unwrap().from.is_empty());
        assert_eq!(with("make the header smaller like in the screenshot"), None);
    }
    #[test]
    fn sizes_and_steps() {
        assert_eq!([dims(1024, (1, 1)), dims(1024, (3, 2)), dims(1024, (16, 9)), dims(512, (2, 3))], [(1024, 1024), (1248, 832), (1360, 768), (416, 624)]);
        assert_eq!(step("  |=====>      | 3/4 -  13.72s/it - ETA 00:12\u{1b}[K"), Some((3, 4)));
        assert_eq!(step("[I] sample completed in 3/4"), None);
        assert_eq!(link(&format!("a http://h/images/{ID}.png b")).as_deref(), Some(ID));
        assert_eq!(link("http://h/images/../../etc.png"), None);
    }
}
